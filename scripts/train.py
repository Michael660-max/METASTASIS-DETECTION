"""Fit mean-pooling logistic regression and a Transformer on matched UNI bags."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import tomllib

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metastasis.features import load_bag
from metastasis.model import SlideTransformer


def train(args, config, persist=lambda: None):
    data = args.root or ROOT / config["data"]["root"]
    with (data / "manifest.csv").open() as file:
        rows = list(csv.DictReader(file))
    groups = [[r for r in rows if r["split"] == name] for name in ("train", "validation")]
    seed = config["split"]["seed"]
    preparation_path = data / "preparation.json"
    if preparation_path.exists():
        preparation = json.loads(preparation_path.read_text())
        seed = preparation["sampling_seed"]
        config = dict(config, preparation=preparation)
    sampling_seed = seed
    training_seed = getattr(args, "training_seed", None)
    if training_seed is None:
        training_seed = seed
    rng = np.random.default_rng(training_seed)
    torch.manual_seed(training_seed)
    budget = config["evaluation"]["initial_patch_budget"] if args.patches is None else args.patches
    if budget < 1 or args.epochs < 1:
        raise ValueError("Epochs and patch budget must be positive")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    settings = dict(epochs=args.epochs, patches=budget, device=args.device, seed=seed,
                    learning_rate=args.lr, batch_size=1, training_seed=training_seed,
                    sampling_seed=sampling_seed, config=config)
    settings["manifest_sha256"] = hashlib.sha256((data / "manifest.csv").read_bytes()).hexdigest()
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        settings["git_revision"] = revision.stdout.strip() or None
    except FileNotFoundError:
        settings["git_revision"] = None
    settings["torch_version"] = str(torch.__version__)
    settings["source_sha256"] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [ROOT / "scripts/train.py", ROOT / "src/metastasis/model.py",
                     ROOT / "src/metastasis/features.py", ROOT / "configs/project.toml"]
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=2))

    def log(message):
        print(message, flush=True)
        with (out / "training.log").open("a") as stream:
            stream.write(message + "\n")

    bags = {row["slide_id"]: load_bag(data, row["slide_id"], budget, sampling_seed)
            for group in groups for row in group}

    def bag(row):
        return bags[row["slide_id"]]

    mean_features = [np.stack([bag(r)[0].mean(0).numpy() for r in group]) for group in groups]
    persist()
    y_train, y_val = [[int(r["label"]) for r in group] for group in groups]
    candidates = getattr(args, "baseline_cs", [1.0])
    baseline_trials = []
    best_baseline_auc = -1
    for regularization in candidates:
        baseline = make_pipeline(StandardScaler(), LogisticRegression(C=regularization, max_iter=2000))
        baseline.fit(mean_features[0], y_train)
        scores = baseline.predict_proba(mean_features[1])[:, 1]
        auc = roc_auc_score(y_val, scores)
        baseline_trials.append(dict(C=regularization, validation_auroc=auc))
        if auc > best_baseline_auc:
            best_baseline_auc = auc
            baseline_scores = scores
            scaler, classifier = baseline.steps[0][1], baseline.steps[1][1]
            np.savez(out / "baseline.npz", mean=scaler.mean_, scale=scaler.scale_,
                     coef=classifier.coef_, intercept=classifier.intercept_, classes=classifier.classes_)
            settings["logistic_C"] = regularization
    settings["baseline_trials"] = baseline_trials
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    log(f"Validation baseline AUROC {best_baseline_auc:.4f} (C={settings['logistic_C']})")

    model = SlideTransformer(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.BCEWithLogitsLoss()
    best_auc = -1
    best_scores = None

    def logit(row):
        x, xy = bag(row)
        return model(x.unsqueeze(0).to(args.device), xy.unsqueeze(0).to(args.device))

    with (out / "history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_bce", "validation_bce", "validation_auroc"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            for i in rng.permutation(len(y_train)):
                optimizer.zero_grad()
                pred = logit(groups[0][i])
                loss = criterion(pred, pred.new_tensor([y_train[i]]))
                if not torch.isfinite(loss):
                    log(f"Stopping at epoch {epoch}: non-finite training loss on {groups[0][i]['slide_id']}")
                    raise RuntimeError("Non-finite training loss")
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            model.eval()
            with torch.inference_mode():
                logits = torch.cat([logit(r) for r in groups[1]])
                val_loss = criterion(logits, logits.new_tensor(y_val)).item()
                scores = logits.sigmoid().cpu().numpy()
            if not np.isfinite(val_loss) or not np.isfinite(scores).all():
                log(f"Stopping at epoch {epoch}: non-finite validation loss or predictions")
                raise RuntimeError("Non-finite validation output")
            auc = roc_auc_score(y_val, scores)
            writer.writerow([epoch, np.mean(losses), val_loss, auc])
            file.flush()
            if auc > best_auc:
                torch.save(model.state_dict(), out / "transformer.pt")
                best_auc, best_scores = auc, scores
            with (out / "validation_predictions.csv").open("w", newline="") as predictions:
                prediction_writer = csv.writer(predictions)
                prediction_writer.writerow(["slide_id", "label", "baseline_probability", "transformer_probability"])
                prediction_writer.writerows(zip([r["slide_id"] for r in groups[1]], y_val, baseline_scores, best_scores))
            log(f"Epoch {epoch} validation AUROC {auc:.4f}")
            persist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patches", type=int)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--training-seed", type=int)
    parser.add_argument("--baseline-cs", type=float, nargs="+", default=[1.0])
    args = parser.parse_args()
    with (ROOT / "configs/project.toml").open("rb") as stream:
        train(args, tomllib.load(stream))
