"""Modal entrypoints for CPU preparation and GPU training of compact UNI bags."""

import csv
import io
import json
import os
from pathlib import Path
import sys
import tomllib

import modal

LOCAL_ROOT = Path(__file__).resolve().parents[1]
app = modal.App("csc413-camelyon16")
volume = modal.Volume.from_name("csc413-camelyon16", create_if_missing=True)
secret = modal.Secret.from_name(os.environ.get("CAMELYON_HF_SECRET", "huggingface-secret"))
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(LOCAL_ROOT / "requirements.txt"))
    .env({"PYTHONPATH": "/app/src"})
    .add_local_dir(LOCAL_ROOT / "src", "/app/src")
    .add_local_dir(LOCAL_ROOT / "scripts", "/app/scripts")
    .add_local_dir(LOCAL_ROOT / "configs", "/app/configs")
)
MOUNT = Path("/storage")


def settings_for(budget, seed):
    from metastasis.preparation import preparation_id, preparation_settings
    with Path("/app/configs/project.toml").open("rb") as stream:
        config = tomllib.load(stream)
    settings = preparation_settings(config, budget, seed)
    return settings, MOUNT / "prepared" / preparation_id(settings)


def atomic_text(path, text):
    temporary = path.with_suffix(".partial")
    temporary.write_text(text)
    temporary.replace(path)


@app.function(image=image, secrets=[secret], volumes={str(MOUNT): volume},
              cpu=2, memory=8192, timeout=24 * 60 * 60, max_containers=1)
def prepare(patch_budget: int = 1024, seed: int = 413, limit: int = 3):
    """Default pilot covers one normal, one tumour and one official test slide."""
    from metastasis.preparation import build_manifest, prepare_slide, verify_compact
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("Selected Modal Secret must contain HF_TOKEN")
    if limit < 0:
        raise ValueError("Use limit=0 for all slides, or a positive pilot size")
    settings, root = settings_for(patch_budget, seed)
    rows, files = build_manifest(settings, token)
    root.mkdir(parents=True, exist_ok=True)
    settings_path = root / "preparation.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("Conflicting preparation settings")
    atomic_text(settings_path, json.dumps(settings, indent=2))
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(root / "manifest.csv", text.getvalue())
    volume.commit()

    pilot_ids = ["normal_001", "tumor_001", "test_001"]
    if limit == 0:
        marker = root / "pilot.json"
        if not marker.exists():
            raise RuntimeError("Run the three-slide pilot before bulk preparation")
        for slide_id in pilot_ids:
            verify_compact(root / "slides" / f"{slide_id}.npz", settings, slide_id)
        selection = [r["slide_id"] for r in rows]
    else:
        ids = pilot_ids + [r["slide_id"] for r in rows if r["slide_id"] not in pilot_ids]
        selection = ids[:limit]
    for index, slide_id in enumerate(selection, 1):
        status = prepare_slide(root, settings, slide_id, files, token, volume.commit)
        print(f"{index}/{len(selection)} {slide_id}: {status}", flush=True)
    if all((root / "slides" / f"{slide_id}.npz").exists() for slide_id in pilot_ids):
        pilot_details = {}
        for slide_id in pilot_ids:
            metadata = verify_compact(root / "slides" / f"{slide_id}.npz", settings, slide_id)
            pilot_details[slide_id] = {
                "original_patches": metadata["original_patch_count"],
                "selected_patches": min(patch_budget, metadata["original_patch_count"]),
                "feature_dim": settings["feature_dim"],
            }
        atomic_text(root / "pilot.json", json.dumps({
            "verified_slides": pilot_ids, "settings": settings, "slides": pilot_details
        }, indent=2))
    completed = sorted(p.stem for p in (root / "slides").glob("*.npz"))
    atomic_text(root / "progress.json", json.dumps({"completed": completed, "total": len(rows)}, indent=2))
    volume.commit()
    result = {"root": str(root), "completed": len(completed), "total": len(rows)}
    print(json.dumps(result), flush=True)
    return result


@app.function(image=image, volumes={str(MOUNT): volume}, gpu="T4", cpu=2,
              memory=8192, timeout=24 * 60 * 60, max_containers=1)
def train(run_name: str, patch_budget: int = 1024, seed: int = 413, epochs: int = 10,
          learning_rate: float = 0.0001):
    from argparse import Namespace
    from metastasis.preparation import verify_compact
    sys.path.insert(0, "/app/scripts")
    from train import train as train_models
    if not run_name or Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("run_name must be a single directory name")
    settings, root = settings_for(patch_budget, seed)
    if json.loads((root / "preparation.json").read_text()) != settings:
        raise ValueError("Preparation settings mismatch")
    with (root / "manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    # Catch incomplete ingestion before starting an expensive training loop.
    for row in rows:
        if row["split"] in {"train", "validation"}:
            verify_compact(root / "slides" / f"{row['slide_id']}.npz", settings, row["slide_id"])
    with Path("/app/configs/project.toml").open("rb") as stream:
        config = tomllib.load(stream)
    output = MOUNT / "runs" / run_name
    args = Namespace(root=root, output=output, epochs=epochs, patches=patch_budget,
                     lr=learning_rate, device="cuda")
    try:
        train_models(args, config, persist=volume.commit)
    finally:
        volume.commit()
    return str(output)
