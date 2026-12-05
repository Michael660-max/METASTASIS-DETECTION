"""Freeze validation-selected thresholds, then evaluate saved models on official test slides."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metastasis.features import load_bag
from metastasis.model import SlideTransformer


def select_threshold(labels, probabilities):
    """Maximize validation F1, then sensitivity, then threshold to resolve ties."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    if set(labels) != {0, 1} or not np.isfinite(probabilities).all():
        raise ValueError("Threshold selection requires both classes and finite scores")
    candidates = np.unique(np.r_[0.0, probabilities, 1.0])
    def score(threshold):
        predictions = probabilities >= threshold
        sensitivity = predictions[labels == 1].mean()
        return f1_score(labels, predictions), sensitivity, threshold
    return float(max(candidates, key=score))


def metrics(labels, probabilities, threshold):
    labels = np.asarray(labels)
    predictions = np.asarray(probabilities) >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    return dict(auroc=float(roc_auc_score(labels, probabilities)), threshold=threshold,
                accuracy=float((tn + tp) / len(labels)), sensitivity=tp / (tp + fn),
                specificity=tn / (tn + fp), false_positive_rate=fp / (tn + fp),
                precision=tp / (tp + fp) if tp + fp else 0.0,
                f1=float(f1_score(labels, predictions)),
                true_negative=tn, false_positive=fp, false_negative=fn, true_positive=tp)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, contents):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(contents, indent=2, allow_nan=False))
    temporary.replace(path)


def evaluate(data, run, output, study, device, persist):
    settings = json.loads((run / "settings.json").read_text())
    preparation = json.loads((data / "preparation.json").read_text())
    if file_hash(data / "manifest.csv") != settings["manifest_sha256"] or settings["manifest_sha256"] != study["manifest_sha256"]:
        raise ValueError("Study and model manifest hashes differ")
    if settings["config"]["preparation"] != preparation:
        raise ValueError("Model and data preparation differ")
    with (data / "manifest.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    validation = [r for r in rows if r["split"] == "validation"]
    test = [r for r in rows if r["official_partition"] == "test"]
    if len(validation) != 54 or len(test) != 129 or any(r["split"] != "test" for r in test):
        raise ValueError("Unexpected validation or official test assignment")
    model = SlideTransformer(settings["config"]).to(device)
    model.load_state_dict(torch.load(run / "transformer.pt", map_location=device, weights_only=True))
    model.eval()
    with np.load(run / "baseline.npz", allow_pickle=False) as saved:
        baseline = {name: saved[name] for name in saved.files}
    if baseline["classes"].tolist() != [0, 1]:
        raise ValueError("Unexpected baseline class order")

    def predict(group):
        result = []
        with torch.inference_mode():
            for row in group:
                features, coords = load_bag(data, row["slide_id"],
                                            preparation["patch_budget"], preparation["sampling_seed"])
                mean = features.mean(0).numpy()
                z = ((mean - baseline["mean"]) / baseline["scale"]) @ baseline["coef"][0] + baseline["intercept"][0]
                probability = model(features[None].to(device), coords[None].to(device)).sigmoid().item()
                result.append(dict(slide_id=row["slide_id"], baseline_probability=float(expit(z)),
                                   transformer_probability=float(probability)))
        if not all(np.isfinite(r[k]) for r in result for k in ["baseline_probability", "transformer_probability"]):
            raise ValueError("Non-finite inference probability")
        return result

    # Reproduce the selected checkpoint's validation probabilities before freezing.
    val_predictions = predict(validation)
    with (run / "validation_predictions.csv").open() as stream:
        saved_validation = {r["slide_id"]: r for r in csv.DictReader(stream)}
    for row in val_predictions:
        for key in ["baseline_probability", "transformer_probability"]:
            if not np.isclose(row[key], float(saved_validation[row["slide_id"]][key]), atol=1e-5, rtol=1e-5):
                raise ValueError("Selected model does not reproduce saved validation predictions")
    labels = [int(r["label"]) for r in validation]
    thresholds = {name: select_threshold(labels, [r[f"{name}_probability"] for r in val_predictions])
                  for name in ["baseline", "transformer"]}
    lock = dict(run=run.name, checkpoint_sha256=file_hash(run / "transformer.pt"),
                baseline_sha256=file_hash(run / "baseline.npz"),
                settings_sha256=file_hash(run / "settings.json"),
                manifest_sha256=file_hash(data / "manifest.csv"),
                rule="maximize validation F1; ties maximize sensitivity, then threshold; prediction is probability >= threshold",
                thresholds=thresholds,
                validation={name: metrics(labels, [r[f"{name}_probability"] for r in val_predictions], threshold)
                            for name, threshold in thresholds.items()})
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / "selection.json"
    if lock_path.exists():
        if json.loads(lock_path.read_text()) != lock:
            raise ValueError("Existing frozen selection differs")
    else:
        atomic_json(lock_path, lock)
    persist()
    print("Validation thresholds frozen and persisted: " + json.dumps(thresholds), flush=True)

    test_predictions = predict(test)
    labels = [int(r["label"]) for r in test]
    results = {name: metrics(labels, [r[f"{name}_probability"] for r in test_predictions], threshold)
               for name, threshold in thresholds.items()}
    # Paired class-stratified bootstrap uses identical resampled slides for both models.
    rng = np.random.default_rng(413)
    labels = np.asarray(labels)
    positive, negative = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    scores = {name: np.array([r[f"{name}_probability"] for r in test_predictions]) for name in thresholds}
    samples = {name: [] for name in thresholds}
    differences = []
    for _ in range(2000):
        indices = np.r_[rng.choice(positive, len(positive)), rng.choice(negative, len(negative))]
        aucs = {name: roc_auc_score(labels[indices], score[indices]) for name, score in scores.items()}
        for name, auc in aucs.items():
            samples[name].append(auc)
        differences.append(aucs["transformer"] - aucs["baseline"])
    for name in results:
        results[name]["auroc_ci95"] = np.quantile(samples[name], [.025, .975]).tolist()
    summary = dict(selection=lock, test_count=len(test), positive=int(labels.sum()),
                   negative=int((labels == 0).sum()), metrics=results,
                   auroc_difference=results["transformer"]["auroc"] - results["baseline"]["auroc"],
                   auroc_difference_ci95=np.quantile(differences, [.025, .975]).tolist(),
                   bootstrap=dict(replicates=2000, seed=413, method="paired class-stratified percentile"))
    for row, label in zip(test_predictions, labels):
        row["label"] = int(label)
        for name, threshold in thresholds.items():
            row[f"{name}_threshold"] = threshold
            row[f"{name}_prediction"] = int(row[f"{name}_probability"] >= threshold)
    temporary = output / "test_predictions.partial"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=test_predictions[0].keys())
        writer.writeheader()
        writer.writerows(test_predictions)
    temporary.replace(output / "test_predictions.csv")
    atomic_json(output / "summary.json", summary)
    persist()
    print(json.dumps(summary, indent=2), flush=True)
    return summary
