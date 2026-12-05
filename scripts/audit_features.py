"""Validate release identity, labels and aligned arrays and write a reproducible split."""

import argparse
import csv
from collections import Counter
import hashlib
from pathlib import Path
import tempfile
import tomllib

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def indexed(path, key):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {Path(row[key]).stem: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate slide ID in {path}")
    return by_id


def prepare(root, config, metadata_only):
    ref = indexed(root / "reference.csv", "image")
    split = indexed(root / "splits.csv", "bag_name")
    folders = ["labels", "coords"] if metadata_only else ["labels", "coords", "features"]
    for source, ids in [("splits", set(split))] + [
        (folder, {p.stem for p in (root / folder).glob("*.npy")}) for folder in folders
    ]:
        if set(ref) != ids:
            raise ValueError(f"{source} inventory differs from reference by {len(set(ref) ^ ids)} slides")
    rows = []
    seen = {}
    for slide_id, row in sorted(ref.items()):
        part = split[slide_id]["split"]
        prefix = slide_id.split("_")[0]
        expected = {"test": "test", "normal": "train", "tumor": "train"}[prefix]
        target = {"normal": 0, "tumor": 1}[row["type"]]
        label = np.load(root / "labels" / f"{slide_id}.npy")
        if part != expected or label.size != 1 or label.item() != target:
            raise ValueError(f"{slide_id}: partition or label mismatch")
        xy = np.load(root / "coords" / f"{slide_id}.npy")
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0 or not np.isfinite(xy).all():
            raise ValueError(f"{slide_id}: invalid coordinates")
        if not metadata_only:
            path = root / "features" / f"{slide_id}.npy"
            x = np.load(path, mmap_mode="r")
            if x.shape != (len(xy), config["encoder"]["feature_dim"]) or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError(f"{slide_id}: invalid features")
            digest = hashlib.sha256(memoryview(np.ascontiguousarray(x))).hexdigest()
            if digest in seen:
                raise ValueError(f"Identical features: {slide_id}, {seen[digest]}")
            seen[digest] = slide_id
        rows.append(dict(slide_id=slide_id, official_partition=part, split=part, label=target,
                         centre=row["center"], patch_count=len(xy)))
    settings = config["split"]
    counts = Counter(r["official_partition"] for r in rows)
    if counts != {p: settings[f"expected_official_{p}"] for p in ("train", "test")}:
        raise ValueError(f"Unexpected pinned-release counts {counts}")
    dev = [r for r in rows if r["split"] == "train"]
    _, val = train_test_split(dev, test_size=settings["validation_fraction"],
                              random_state=settings["seed"], stratify=[(r["label"], r["centre"]) for r in dev])
    for row in val:
        row["split"] = "validation"
    print("Slides by partition and label:", sorted(Counter((r["split"], r["label"]) for r in rows).items()))
    patches = [r["patch_count"] for r in rows]
    print(f"Patch counts: total {sum(patches)}, min {min(patches)}, median {np.median(patches):g}, max {max(patches)}")
    if not metadata_only:
        with tempfile.NamedTemporaryFile(mode="w", newline="", dir=root, delete=False) as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        Path(stream.name).replace(root / "manifest.csv")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    with (ROOT / "configs/project.toml").open("rb") as f:
        config = tomllib.load(f)
    prepare(args.root or ROOT / config["data"]["root"], config, args.metadata_only)
