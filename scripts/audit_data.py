"""Audit local slides against a separately sourced reference CSV, without assigning splits."""

import argparse
import csv
import hashlib
import json
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {".tif", ".tiff", ".svs", ".ndpi"}


def audit(slides, metadata, expected):
    errors = []
    files = defaultdict(list)
    for path in sorted(slides.rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            files[path.stem.casefold()].append(path)
    if not files:
        errors.append(f"No slide files found under {slides}")

    digests = {}
    for slide_id, paths in files.items():
        if len(paths) > 1:
            errors.append(f"Duplicate file ID: {slide_id}")
        for path in paths:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if path.stat().st_size == 0:
                errors.append(f"Empty slide file: {path}")
            if digest in digests:
                errors.append(f"Identical slide bytes: {digests[digest]} and {path}")
            digests[digest] = str(path)

    rows = []
    if metadata.is_file():
        with metadata.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"slide_id", "official_partition", "label"}
            if required <= set(reader.fieldnames or []):
                rows = list(reader)
                if not rows:
                    errors.append("Metadata CSV has no slide rows")
            else:
                errors.append(f"CSV requires columns {sorted(required)}")
    else:
        errors.append(f"Missing official metadata CSV: {metadata}")

    ids = set()
    partitions = Counter()
    classes = Counter()
    patients = defaultdict(set)
    missing_patients = 0
    missing_centres = 0
    for row in rows:
        def field(key):
            return (row.get(key) or "").strip()

        slide_id = field("slide_id").casefold()
        partition = field("official_partition")
        label = field("label")
        if not slide_id or slide_id in ids:
            errors.append(f"Blank or duplicate metadata ID: {slide_id!r}")
        ids.add(slide_id)
        if partition not in expected or label not in {"0", "1"}:
            errors.append(f"Invalid partition/label for {slide_id}: {partition}/{label}")
        partitions[partition] += 1
        classes[f"{partition}/{label}"] += 1
        if field("patient_id"):
            patients[field("patient_id")].add(partition)
        else:
            missing_patients += 1
        missing_centres += not bool(field("centre"))

    if rows:
        for slide_id in sorted(ids.symmetric_difference(files)):
            errors.append(f"{slide_id}: missing {'slide file' if slide_id in ids else 'metadata'}")
        if any(len(parts) > 1 for parts in patients.values()):
            errors.append("Patient identifiers overlap official partitions; investigate before training")
    return {
        "slide_files": sum(map(len, files.values())),
        "reference_rows": len(rows),
        "partition_counts": dict(partitions),
        "expected_counts_for_comparison": expected,
        "label_counts": dict(classes),
        "known_patients": len(patients),
        "rows_without_patient_id": missing_patients,
        "rows_without_centre": missing_centres,
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/project.toml")
    parser.add_argument("--slides", type=Path)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    report = audit(
        args.slides or ROOT / config["data"].get("slides", "data/raw"),
        args.metadata or ROOT / config["data"].get("metadata", "data/metadata/slides.csv"),
        {part: config["split"][f"expected_official_{part}"] for part in ("train", "test")},
    )
    print(json.dumps(report, indent=2))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
