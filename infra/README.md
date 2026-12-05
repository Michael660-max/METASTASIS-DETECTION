# Modal workflow

## Authentication and installation

Use Python 3.11. Run these commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
modal setup
modal profile current
```

Accept the dataset conditions while signed into the Hugging Face account that owns the token. The published release is gated and requires non-commercial academic use and attribution. Create a read token with access to the dataset. Store it as the environment variable HF_TOKEN in the Modal Secret named `huggingface-secret`. The configured workspace already has a Secret with that name. The token is read only inside the preparation container. [Dataset and conditions](https://huggingface.co/datasets/kaczmarj/camelyon16-uni) · [Modal Secrets](https://modal.com/docs/guide/secrets)

To create the Secret in another workspace, use the Modal dashboard Secrets editor and enter HF_TOKEN there, or create an untracked temporary dotenv file containing HF_TOKEN and run `modal secret create huggingface-secret --from-dotenv /path/to/token.env`. Keep the file outside the repository and delete it after setup.

## Preparation

The pinned dataset revision and encoder dimension live in `configs/project.toml`. CPU preparation defaults to three slides, covering a normal development slide, a positive development slide, and an official test slide.

```bash
modal run infra/modal_app.py::prepare --limit 3
```

Each slide downloads directly from Hugging Face into ephemeral Modal container storage. The code verifies source sizes and any available LFS SHA-256, checks embedding/coordinate row alignment, selects up to 1,024 rows without replacement, and atomically saves the compact bag to the named Volume `csc413-camelyon16`. Sampling uses the slide ID and seed, with zero tumour annotation inputs. Coordinates are normalized using the full slide's bounds before selection. Raw coordinates and selected source indices are also retained.

The compact output is re-opened and checked, committed to the Volume, and checked again before the temporary originals are cleaned up. HTTP streaming writes directly to scratch, so the Hugging Face file cache holds no duplicate copy of the original files. A checksum failure or interrupted slide can be retried. Completed slides are verified and reused. An interrupted slide restarts its own two downloads. A single preparation container serializes writes.

After the Secret update, the three-slide pilot completed successfully on December 5, 2026. A second run reused all three verified outputs. The settings and 399-row manifest are stored under /prepared/88392292cf2a0125/.

Repeat the pilot command to verify reuse. Once the pilot has succeeded, ingest the full inventory:

```bash
modal run --detach infra/modal_app.py::prepare --limit 0
```

Re-run the same bulk command after an interruption. All 399 official slide labels are checked against the pinned reference, including training filename labels. The feature/coordinate ID sets must match the official reference. The 270 original training slides are stratified by label and centre with split seed 413, producing 216 training and 54 validation slides. All 129 official test slides retain their partition. Patient IDs are absent from these metadata sources, which limits claims about patient independence.

A different patch budget or sampling seed creates a different preparation directory.

```bash
modal run infra/modal_app.py::prepare --limit 3 --patch-budget 2048 --seed 413
modal run --detach infra/modal_app.py::prepare --limit 0 --patch-budget 2048 --seed 413
```

The bulk job verifies the three pilot outputs before proceeding. `progress.json` is a summary at successful job completion. The individual verified bags determine resume progress after interruptions.

## Training

After development and validation bags are prepared, run both models on the same saved selections. The wrapper requests one T4 GPU. Each run name creates a fresh output directory.

```bash
modal run --detach infra/modal_app.py::train --run-name uni_seed413_trial01 --epochs 10
```

For a nondefault preparation, pass matching values:

```bash
modal run --detach infra/modal_app.py::train --run-name uni_2048_trial01 --patch-budget 2048 --seed 413 --epochs 10 --learning-rate 0.0001
```

The shared loader checks preparation settings and returns the saved features and normalized coordinates. The Transformer uses these rows directly. Logistic regression uses their mean, with training-only standardization. Fixed patch selections are used across epochs. The trainer reads only train and validation bags.

The Volume stores settings and source hashes, the manifest checksum, baseline scaler and coefficients, the best Transformer checkpoint, epoch history, training.log, and paired validation predictions. Files are committed after each epoch and in the wrapper's final cleanup. Training reruns use a new run name. Optimizer resumption remains pending. The held-out evaluation workflow is documented below.

## Files and results

| Location | Contents |
|---|---|
| Local repository | Source, config, requirements, documentation and tests |
| Local .venv | CLI and development dependencies |
| Modal ephemeral scratch | One slide's original .pt and .h5 during CPU preparation |
| Volume /prepared/<settings-id>/ | preparation.json, manifest.csv, slides/<id>.npz, pilot.json, progress.json |
| Volume /runs/<run-name>/ | Checkpoints, logs, settings and validation predictions |

The default preparation has been completed and verified for all 399 slides under /prepared/88392292cf2a0125/. Its compact files occupy about 1.56 GiB. Initial run uni_seed413_trial01 completed ten epochs and saved all listed training outputs. Validation AUROC was 0.7912 for logistic regression and 0.9062 for the best Transformer (epoch 9). Use a fresh run name for subsequent experiments.

The settings ID is printed by preparation. It hashes the dataset revision, patch budget, seed, coordinate rule and split settings. Each bag contains features, raw and normalized coordinates, source row indices, original slide bounds and provenance metadata. Source WSIs and tumour masks are unnecessary for these jobs.

Use the CLI to inspect or retrieve small results after a run:

```bash
modal volume ls csc413-camelyon16 /prepared
modal volume ls csc413-camelyon16 /runs
modal volume get csc413-camelyon16 /runs/uni_seed413_trial01/history.csv ./history.csv
```

Existing local downloads from earlier experiments remain ignored by Git. This workflow transfers the requested Kaczmarzyk features directly to Modal.

Run local regression checks with:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Small validation study

The predeclared plan in configs/validation_study.toml compares learning rates 0.0001 and 0.00003 across training seeds 413, 414 and 415, with ten epochs per run. Patch sampling remains seed 413 with a budget of 1,024 and the existing 216/54 development split. Logistic regression tests C values 0.01, 0.1, 1 and 10 on the same selected rows. The shared trainer caches development bags in container RAM during each trial.

```bash
modal run --detach infra/modal_app.py::study
```

One T4 runs the six trials sequentially. Each trial saves its best validation-AUROC checkpoint and paired validation predictions. The study selects a learning rate by the mean of best-checkpoint AUROC across the three seeds. It nominates that rate's seed-413 checkpoint as the representative model. The baseline uses the highest-validation-AUROC C, with grid order breaking ties. All runs check for non-finite losses and predictions.

Results live under /studies/uni_validation_v1/ and individual trial outputs under /runs/uni_validation_v1_lr<rate>_seed<seed>/. summary.json records per-run metrics, mean and sample standard deviation across seeds, and the nominated run. Existing complete trials are reused after an interrupted study. An incomplete trial is flagged for inspection.

Training seeds can also be set independently for a standalone run using --training-seed. The --seed argument selects the saved preparation.

The study uses only training and validation feature bags. Final test evaluation follows model selection.

## Held-out evaluation

The evaluation entrypoint loads the validation study's representative run and reproduces its saved validation predictions. For each model, it maximizes validation F1, breaking ties by sensitivity and then the highest threshold. The decision rule is probability greater than or equal to the threshold. It persists selection.json with model hashes, manifest hash, thresholds and validation metrics before reading test feature bags.

```bash
modal run --detach infra/modal_app.py::evaluate
```

The fixed models then predict all 129 official test slides using the same saved patch rows. Outputs live under /evaluations/uni_validation_v1/: selection.json, test_predictions.csv and summary.json. Metrics include AUROC, sensitivity, specificity, false-positive rate, precision, accuracy, F1 and confusion counts. AUROC intervals and the Transformer-minus-baseline difference interval use a paired class-stratified percentile bootstrap with 2,000 resamples and seed 413. The intervals describe test-slide sampling uncertainty.

Completed evaluations return the saved summary. Subsequent model changes require disclosure that the official test results have already been examined.
