"""Prepare compact UNI bags with recorded provenance and per-slide persistence."""

import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile

import h5py
from huggingface_hub import HfApi, hf_hub_url
import numpy as np
import requests
from sklearn.model_selection import train_test_split
import torch

REFERENCE_URL = "https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/evaluation/reference.csv"
REFERENCE_SHA256 = "12c526868219a5c54931ac052057c6e9ad05df3b67d2b5dadf22ec8aa764601c"
NORMALIZATION = "full_slide_min_xy_divide_longest_extent_min_scale_1"


def preparation_settings(config, budget, seed):
    if budget <= 0:
        raise ValueError("Patch budget must be positive")
    return dict(
        schema_version=1,
        dataset=config["encoder"]["release"],
        revision=config["encoder"]["revision"],
        feature_dim=config["encoder"]["feature_dim"],
        patch_budget=budget,
        sampling_seed=seed,
        sampling="numpy_PCG64_sha256_seed_slide_choice_without_replacement",
        coordinate_normalization=NORMALIZATION,
        reference_sha256=REFERENCE_SHA256,
        split_seed=config["split"]["seed"],
        validation_fraction=config["split"]["validation_fraction"],
    )


def preparation_id(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def sample_indices(slide_id, count, budget, seed):
    digest = hashlib.sha256(f"{seed}/{slide_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    return rng.choice(count, min(budget, count), replace=False)


def build_manifest(settings, token):
    info = HfApi(token=token).dataset_info(
        settings["dataset"], revision=settings["revision"], files_metadata=True
    )
    if info.sha != settings["revision"]:
        raise ValueError("Dataset revision changed")
    files = {f.rfilename: f for f in info.siblings}
    ids = {Path(name).stem for name in files if name.startswith("embeddings/") and name.endswith(".pt")}
    coord_ids = {Path(name).stem for name in files if name.startswith("patches/patches/") and name.endswith(".h5")}
    response = requests.get(REFERENCE_URL, timeout=60)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Official reference checksum changed")
    records = list(csv.DictReader(io.StringIO(response.text)))
    by_id = {Path(row["image"]).stem: row for row in records}
    if len(by_id) != len(records) or ids != set(by_id) or coord_ids != ids:
        raise ValueError("Duplicate IDs or mismatched feature/coordinate/reference inventories")

    rows = []
    for slide_id, reference in sorted(by_id.items()):
        prefix = slide_id.split("_")[0]
        partition = {"normal": "train", "tumor": "train", "test": "test"}[prefix]
        label = {"normal": 0, "tumor": 1}[reference["type"]]
        if prefix != "test" and label != int(prefix == "tumor"):
            raise ValueError(f"{slide_id}: label disagrees with official reference")
        rows.append(dict(slide_id=slide_id, official_partition=partition, split=partition,
                         label=label, centre=reference["center"], patient_id=""))
    counts = {(part, label): sum(r["official_partition"] == part and r["label"] == label for r in rows)
              for part in ("train", "test") for label in (0, 1)}
    if counts != {("train", 0): 159, ("train", 1): 111, ("test", 0): 80, ("test", 1): 49}:
        raise ValueError(f"Unexpected official counts: {counts}")
    development = [r for r in rows if r["official_partition"] == "train"]
    _, validation = train_test_split(
        development, test_size=settings["validation_fraction"],
        random_state=settings["split_seed"], stratify=[(r["label"], r["centre"]) for r in development]
    )
    for row in validation:
        row["split"] = "validation"
    return rows, files


def download_file(settings, remote_path, destination, file_info, token):
    """Stream directly into scratch without populating a Hugging Face cache."""
    url = hf_hub_url(settings["dataset"], remote_path, repo_type="dataset", revision=settings["revision"])
    digest = hashlib.sha256()
    with requests.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=(30, 180)) as response:
        if response.status_code in {401, 403}:
            detail = response.headers.get("X-Error-Message", "Check dataset approval and token read permissions")
            raise RuntimeError(f"Hugging Face access denied for {remote_path}: {detail}")
        response.raise_for_status()
        with destination.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                digest.update(chunk)
                stream.write(chunk)
    if file_info.size is not None and destination.stat().st_size != file_info.size:
        raise ValueError(f"{remote_path}: download size mismatch")
    if file_info.lfs and digest.hexdigest() != file_info.lfs.sha256:
        raise ValueError(f"{remote_path}: SHA-256 mismatch")
    return digest.hexdigest()


def verify_compact(path, settings, slide_id):
    with np.load(path, allow_pickle=False) as bag:
        meta = json.loads(str(bag["metadata"].item()))
        if meta["settings"] != settings or meta["slide_id"] != slide_id:
            raise ValueError(f"{slide_id}: preparation metadata differs")
        x, xy, indices = bag["features"], bag["coords"], bag["indices"]
        count = min(settings["patch_budget"], meta["original_patch_count"])
        if x.shape != (count, settings["feature_dim"]) or x.dtype != np.float32:
            raise ValueError(f"{slide_id}: invalid compact feature shape or dtype")
        if xy.shape != (count, 2) or not np.isfinite(x).all() or not np.isfinite(xy).all():
            raise ValueError(f"{slide_id}: invalid values or coordinates")
        if not np.array_equal(indices, sample_indices(slide_id, meta["original_patch_count"],
                                                     settings["patch_budget"], settings["sampling_seed"])):
            raise ValueError(f"{slide_id}: incorrect selected indices")
        if not np.allclose(bag["normalized_coords"], (xy - bag["origin"]) / bag["scale"]):
            raise ValueError(f"{slide_id}: inconsistent coordinate normalization")
    return meta


def prepare_slide(root, settings, slide_id, files, token, persist):
    destination = root / "slides" / f"{slide_id}.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        verify_compact(destination, settings, slide_id)
        return "reused"
    # Scratch is ephemeral container storage. It is removed only after volume.commit().
    with tempfile.TemporaryDirectory(prefix="camelyon-") as scratch:
        scratch = Path(scratch)
        embedding_path, coords_path = scratch / "features.pt", scratch / "coords.h5"
        hashes = {}
        for name, local in [(f"embeddings/{slide_id}.pt", embedding_path),
                            (f"patches/patches/{slide_id}.h5", coords_path)]:
            hashes[name] = download_file(settings, name, local, files[name], token)
        tensor = torch.load(embedding_path, map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
            raise ValueError(f"{slide_id}: expected a feature tensor")
        x = tensor.float().numpy()
        with h5py.File(coords_path, "r") as file:
            coords = file["coords"][:]
            patch_size = int(file["coords"].attrs["patch_size"])
        if x.shape != (len(coords), settings["feature_dim"]) or coords.shape != (len(x), 2) or len(x) == 0:
            raise ValueError(f"{slide_id}: unaligned or empty feature/coordinate arrays")
        if not np.isfinite(x).all() or not np.isfinite(coords).all():
            raise ValueError(f"{slide_id}: nonfinite source values")
        indices = sample_indices(slide_id, len(x), settings["patch_budget"], settings["sampling_seed"])
        origin = coords.min(axis=0)
        scale = max(1, (coords.max(axis=0) - origin).max())
        meta = dict(slide_id=slide_id, settings=settings, original_patch_count=len(x),
                    patch_size_pixels=patch_size, source_sha256=hashes)
        temporary = destination.with_suffix(".partial.npz")
        np.savez(temporary, features=x[indices], coords=coords[indices], indices=indices,
                 origin=origin, scale=scale,
                 normalized_coords=((coords[indices] - origin) / scale).astype(np.float32),
                 metadata=json.dumps(meta, sort_keys=True))
        verify_compact(temporary, settings, slide_id)
        temporary.replace(destination)
        persist()
        verify_compact(destination, settings, slide_id)
    return "prepared"
