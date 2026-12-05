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
          learning_rate: float = 0.0001, training_seed: int = 413):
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
                     lr=learning_rate, device="cuda", training_seed=training_seed)
    try:
        train_models(args, config, persist=volume.commit)
    finally:
        volume.commit()
    return str(output)


@app.function(image=image, volumes={str(MOUNT): volume}, gpu="T4", cpu=2,
              memory=8192, timeout=24 * 60 * 60, max_containers=1)
def study():
    """Run the predeclared validation grid sequentially on one GPU."""
    from argparse import Namespace
    import hashlib
    import numpy as np
    sys.path.insert(0, "/app/scripts")
    from train import train as train_models
    with Path("/app/configs/project.toml").open("rb") as stream:
        config = tomllib.load(stream)
    with Path("/app/configs/validation_study.toml").open("rb") as stream:
        plan = tomllib.load(stream)
    settings, root = settings_for(plan["patch_budget"], plan["sampling_seed"])
    study_root = MOUNT / "studies" / plan["name"]
    study_root.mkdir(parents=True, exist_ok=True)
    plan_text = json.dumps(plan, sort_keys=True, indent=2)
    plan_path = study_root / "plan.json"
    if plan_path.exists() and plan_path.read_text() != plan_text:
        raise ValueError("Existing study has a different plan")
    atomic_text(plan_path, plan_text)
    volume.commit()
    results = []
    manifest_hash = hashlib.sha256((root / "manifest.csv").read_bytes()).hexdigest()
    for rate in plan["learning_rates"]:
        for seed in plan["training_seeds"]:
            run_name = f"{plan['name']}_lr{rate}_seed{seed}"
            output = MOUNT / "runs" / run_name
            marker = output / "complete.json"
            if not marker.exists():
                if output.exists():
                    raise RuntimeError(f"Incomplete run requires inspection: {output}")
                args = Namespace(root=root, output=output, epochs=plan["epochs"],
                                 patches=plan["patch_budget"], lr=rate, device="cuda",
                                 training_seed=seed, baseline_cs=plan["baseline_cs"])
                try:
                    train_models(args, config, persist=volume.commit)
                    atomic_text(marker, json.dumps({"finished": True}))
                finally:
                    volume.commit()
            with (output / "history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            run_settings = json.loads((output / "settings.json").read_text())
            if run_settings["manifest_sha256"] != manifest_hash:
                raise ValueError("Run used a different slide manifest")
            best = max(history, key=lambda row: float(row["validation_auroc"]))
            result = dict(run=run_name, learning_rate=rate, training_seed=seed,
                          best_epoch=int(best["epoch"]), validation_auroc=float(best["validation_auroc"]),
                          validation_bce=float(best["validation_bce"]),
                          baseline_trials=run_settings["baseline_trials"])
            results.append(result)
            atomic_text(study_root / "runs.json", json.dumps(results, indent=2))
            volume.commit()
            print(json.dumps(result), flush=True)
    rates = []
    for rate in plan["learning_rates"]:
        scores = [r["validation_auroc"] for r in results if r["learning_rate"] == rate]
        rates.append(dict(learning_rate=rate, mean_auroc=float(np.mean(scores)),
                          std_auroc=float(np.std(scores, ddof=1))))
    winner = max(rates, key=lambda row: row["mean_auroc"])
    nominated = next(r["run"] for r in results if r["learning_rate"] == winner["learning_rate"]
                     and r["training_seed"] == plan["representative_seed"])
    summary = dict(plan=plan, rates=rates, representative_run=nominated,
                   manifest_sha256=manifest_hash, runs=results)
    atomic_text(study_root / "summary.json", json.dumps(summary, indent=2))
    volume.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(image=image, volumes={str(MOUNT): volume}, gpu="T4", cpu=2,
              memory=8192, timeout=60 * 60, max_containers=1)
def evaluate():
    """Evaluate the validation-study representative using frozen validation thresholds."""
    sys.path.insert(0, "/app/scripts")
    from evaluate import evaluate as evaluate_models
    study_root = MOUNT / "studies" / "uni_validation_v1"
    study_summary = json.loads((study_root / "summary.json").read_text())
    plan = study_summary["plan"]
    settings, root = settings_for(plan["patch_budget"], plan["sampling_seed"])
    run = MOUNT / "runs" / study_summary["representative_run"]
    output = MOUNT / "evaluations" / plan["name"]
    if (output / "summary.json").exists():
        return json.loads((output / "summary.json").read_text())
    try:
        return evaluate_models(root, run, output, study_summary, "cuda", volume.commit)
    finally:
        volume.commit()
