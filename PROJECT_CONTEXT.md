# CSC413 final project context

## Repository audit and active workflow · December 5, 2026

The initial main commit supplied the Transformer and raw-slide setup. Local work subsequently added a torchmil UNI downloader and training script. This update integrates the existing Transformer and trainer with **kaczmarj/camelyon16-uni** on Modal, as requested. Earlier inventory and download scripts remain available for their original experiments. The active commands below use the Kaczmarzyk release.

The proposal describes precomputed UNI patch embeddings plus spatial coordinates, a small Transformer, and mean pooling followed by logistic regression. Both models now share a loader for one saved patch subset per slide. The final project requirements remain recorded below. TA proposal feedback has not been supplied. Add the actual feedback and revision record when available.

## Release and labels

The configuration pins dataset **kaczmarj/camelyon16-uni** at revision **4f795b7392aef72bd1098a659cc30d27ab823061**. The publisher provides one N × 1,024 UNI tensor under embeddings/<slide>.pt and one aligned coordinate dataset under patches/patches/<slide>.h5. The dataset card states that patches are 128 × 128 µm, extracted using a modified CLAM pipeline, and rows have the same order in both files. The HDF5 coordinate dataset records patch size in pixels. Its licence is CC BY-NC-SA 4.0 for non-commercial academic research with attribution. Access requires acceptance of the Hugging Face conditions. [Feature release](https://huggingface.co/datasets/kaczmarj/camelyon16-uni) · [Pinned files](https://huggingface.co/datasets/kaczmarj/camelyon16-uni/tree/4f795b7392aef72bd1098a659cc30d27ab823061)

Preparation reads the official CAMELYON16 reference CSV and verifies its SHA-256, 12c526868219a5c54931ac052057c6e9ad05df3b67d2b5dadf22ec8aa764601c. It requires exact agreement among official reference IDs, embedding IDs and coordinate IDs. It verifies filename-derived development labels against the official type, and uses the official type for test labels. It requires 159 normal and 111 positive development slides plus 80 normal and 49 positive test slides. The official release corrected normal_086 to tumor_111 and removed duplicate test_049. [Official reference](https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/evaluation/reference.csv) · [Release corrections](https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/README.md)

Development slides are stratified by label and official centre with seed 413. They produce 216 training slides (127 normal, 89 positive) and 54 validation slides (32 normal, 22 positive). All 129 official test slides retain their partition. Each slide's patches stay together. Patient IDs are absent from these metadata files, limiting verification of patient independence.

## Modal setup and execution

The complete authentication, commands and storage layout are in [infra/README.md](infra/README.md). The Modal app is csc413-camelyon16, and its persistent Volume is csc413-camelyon16. Install the pinned requirements locally for the CLI. Modal builds the same Python 3.11 dependencies remotely and uploads only the source, scripts and configuration.

The CPU job reads HF_TOKEN from the Modal Secret huggingface-secret. For another Secret name, set CAMELYON_HF_SECRET in the local shell invoking Modal. Approve the dataset conditions and ensure the token can read this gated dataset. Credentials stay in the Secret and are read inside the preparation container.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
modal profile current
modal run infra/modal_app.py::prepare --limit 3
modal run --detach infra/modal_app.py::prepare --limit 0
modal run --detach infra/modal_app.py::train --run-name uni_seed413_trial01 --epochs 10
```

Run the three-slide pilot first and repeat it to check reuse. Bulk preparation requires its verified pilot marker. Default pilot slides are normal_001, tumor_001 and test_001. Metadata for the entire cohort is prepared before the pilot starts.

## Preparation and persistence

For each slide, direct authenticated HTTP streaming downloads its two original files into temporary Modal container storage. It checks file sizes and LFS checksums where present, tensor dimension, finite values and alignment with coordinates. Sampling takes up to 1,024 rows without replacement using a NumPy PCG64 generator seeded from SHA-256 of the seed and slide ID. The sampler uses no tumour annotations.

Each saved NPZ includes float32 features, raw coordinates, normalized coordinates, selected source indices, the full-slide coordinate origin and scale, original patch count, physical-patch pixel size and source checksums. The settings record the dataset revision, 1,024 feature dimensions, budget, seed, sampling algorithm, reference checksum and coordinate normalization rule. Subtract the full-slide coordinate minima and divide by the larger axis extent, with scale at least one.

The job reopens and verifies the staged compact output, atomically renames it, commits the Volume and verifies the final file before cleaning up temporary originals. HTTP streaming bypasses the Hugging Face download cache. Successfully prepared slides are verified and reused after interruption. A failed slide restarts its own two-file preparation. One CPU container serializes preparation writes.

A different budget or seed creates a new settings-derived directory. Supply matching --patch-budget and --seed arguments to preparation and training. The shared loader checks these settings and returns the saved rows unchanged for both classifiers.

## Training and outputs

The existing classifier projects 1,024→128 and adds a 2→128→128 ReLU spatial MLP. A learned CLS token passes through two encoder blocks with four heads, feed-forward width 512 and dropout 0.1. A 128→64→1 ReLU head predicts one slide logit. It has 553,089 trainable parameters. Frozen UNI computation is represented by the released features.

The starting trainer uses slide batch size one, AdamW with learning rate 0.0001 and weight decay 0.01, BCEWithLogitsLoss and ten epochs. It selects the earliest highest-validation-AUROC checkpoint. The baseline standardizes training means and fits L2 logistic regression with C=1. These settings need validation-based tuning for the final experiment.

The Modal GPU wrapper requests one T4. It verifies all development and validation compact bags before fitting the models. The baseline averages exactly the saved feature rows used by the Transformer. Fixed subsets are shared across epochs. This differs from the proposal's proposed epoch resampling and must be described in the report. The primary comparison assesses the full spatial aggregation model against mean pooling. It cannot isolate attention independently of capacity.

| Location | Contents |
|---|---|
| Local repository | Source code, requirements, configuration, documents and regression checks |
| Modal ephemeral scratch | One slide's original feature tensor and coordinate file during preparation |
| Volume /prepared/<settings-id>/ | Cohort manifest, settings, compact per-slide NPZ files, pilot verification and progress summary |
| Volume /runs/<run-name>/ | Model checkpoint, baseline scaler and coefficients, epoch history, training.log, source and manifest hashes, paired validation predictions |
| report/ | Curated small submission figures, tables and manuscript once produced |

Each epoch commits history, logs, the best Transformer checkpoint and paired validation predictions. Run names are unique output directories. Optimizer resumption remains pending. The training command reads train and validation bags. Held-out evaluation is recorded below. Training figures and successful/unsuccessful test examples remain to be produced.

Existing local torchmil files are ignored by Git. The active Modal pipeline sends the requested Kaczmarzyk feature originals directly from Hugging Face into remote scratch.

## Validation status

Local regression checks cover aligned sampling, deterministic reuse without redownload, cleanup after persistence, budget mismatch and missing compact files. A synthetic end-to-end run checked both classifiers, checkpoint and baseline saves, persistent history, logs and validation predictions. After the Secret update on December 5, 2026, the real three-slide Modal pilot completed successfully and a second run reused all outputs. The saved bags each contain 1,024 selected patches with 1,024-dimensional features. Original patch counts were 2,126 for normal_001, 9,496 for tumor_001 and 14,198 for test_001. The verified 399-row manifest and settings are at Volume /prepared/88392292cf2a0125/. Bulk preparation completed with 399 unique compact outputs, confirmed from the persisted progress record and Volume listing. The compact files total 1,671,583,556 bytes (1.557 GiB).

The initial T4 run uni_seed413_trial01 completed ten epochs. Baseline validation AUROC was 0.791193. The best Transformer validation AUROC was 0.906250 at epoch 9, with training BCE 0.098243 and validation BCE 0.407155. The saved 54-slide prediction CSV reproduces both AUROC values. The final epoch had validation AUROC 0.894886. Checkpoints, settings, baseline coefficients, history, logs and validation predictions were verified in Volume /runs/uni_seed413_trial01/.

Validation loss increased over epochs 6–8 while training loss decreased, indicating possible overfitting. A manual stop was requested after that trend was observed, but the short run had already completed all ten epochs. Epoch 9 subsequently recovered the highest validation AUROC, so the saved best checkpoint corresponds to epoch 9. Numerical loss and prediction checks remained finite throughout. The trainer now stops explicitly on non-finite training loss, validation loss or predictions. The subsequent validation study is recorded below. The subsequent held-out evaluation is recorded below.

## Small validation study · December 5, 2026

The predeclared configs/validation_study.toml study completed six ten-epoch runs. It varied training seeds 413, 414 and 415 independently of the fixed sampling seed 413, with learning rates 0.0001 and 0.00003. All runs used the same 216 training and 54 validation slides and identical saved patch selections. The trainer caches development bags in container RAM. The source and settings hashes are recorded per run.

| Learning rate | Seed 413 best AUROC | Seed 414 best AUROC | Seed 415 best AUROC | Mean ± sample SD |
|---|---:|---:|---:|---:|
| 0.0001 | 0.9247 | 0.9162 | 0.9219 | 0.9209 ± 0.0043 |
| 0.00003 | 0.8494 | 0.8949 | 0.7699 | 0.8381 ± 0.0633 |

Logistic regression validation AUROC for C values 0.01, 0.1, 1 and 10 was respectively 0.7841, 0.7855, 0.7912 and 0.7798. The selected baseline therefore retains C=1.

The prespecified selection rule chooses the learning rate with highest mean best-checkpoint validation AUROC and nominates training seed 413 for that rate. It selects uni_validation_v1_lr0.0001_seed413, whose best checkpoint is epoch 5 with validation AUROC 0.924716 and BCE 0.347367. Individual run histories, checkpoints and predictions remain on the Modal Volume under /runs/. The aggregate study summary is under /studies/uni_validation_v1/summary.json and exported to report/validation_study.json.

All six saved 54-slide prediction tables reproduced the reported AUROC. Their slide identities and reference labels matched, their manifest hashes agreed, and their recorded sampling seed was 413. All losses and predictions passed numerical checks. Three seeds quantify training variability on this fixed small validation set. The lower-rate runs may benefit from a longer training budget. GPU kernels can introduce variation between repeated runs with the same seed. These results support 0.0001 within the tested ten-epoch budget.

The study read feature bags only for training and validation. Threshold selection and held-out results are recorded below.

## Held-out evaluation · December 5, 2026

The frozen representative Transformer is uni_validation_v1_lr0.0001_seed413, epoch 5. Both models first reproduced their saved validation probabilities. Each model's threshold maximizes validation F1, with ties resolved by sensitivity and then highest threshold. Prediction uses probability >= threshold. The selected thresholds are 0.9292929769 for the Transformer and 0.02965907524 for logistic regression. The thresholds, source checkpoint and baseline hashes, settings hash and manifest hash were persisted before test inference.

| Metric | Transformer | Mean pooling + logistic regression |
|---|---:|---:|
| Test AUROC | 0.873469 | 0.722194 |
| AUROC bootstrap 95% interval | 0.7982–0.9395 | 0.6237–0.8082 |
| Accuracy | 0.875969 | 0.651163 |
| Sensitivity | 0.714286 | 0.714286 |
| Specificity | 0.975000 | 0.612500 |
| False-positive rate | 0.025000 | 0.387500 |
| Precision | 0.945946 | 0.530303 |
| F1 | 0.813953 | 0.608696 |
| TP / FN / TN / FP | 35 / 14 / 78 / 2 | 35 / 14 / 49 / 31 |

All 129 unique official test slide IDs and all metric tables were verified against the saved prediction CSV. The cohort contains 49 positives and 80 negatives. The paired AUROC difference is 0.151276 with a class-stratified percentile bootstrap 95% interval of 0.0699–0.2424 (2,000 resamples, seed 413). These intervals describe sampling uncertainty for the fixed models on these test slides.

The Transformer improves ranking and reduces false alarms at the validation-selected thresholds, while both classifiers miss 14 positive slides. Test AUROC is below validation AUROC for both models, consistent with the need to assess generalization independently. This evaluation uses thresholds optimized for validation F1. The missed positive slides need examination in the report.

Outputs are in the Modal Volume under /evaluations/uni_validation_v1/: selection.json, test_predictions.csv and summary.json. Aggregate results are exported to report/test_evaluation.json. The official test results have now been examined; future model development must disclose this exposure.

## Submission and evidence

The report is due December 8, 2026. Submit the GitHub repository link on Crowdmark. For private repositories the stated instructor-contact deadline was December 1. Team confirmation of grading access is pending.

| Final deliverable | Evidence to supply |
|---|---|
| Code and README | Commit actual preprocessing and training entry points and commands. Describe the final forward pass with an updated figure and parameter breakdown, distinguishing frozen and trainable components. |
| Data | Cite sources, give actual class and split counts, patch distributions, transforms, sampling, augmentation and split rationale. |
| Training and results | Show final training curve, validation-based tuning and baseline comparison. Justify metrics and interpret results. Include one correct and one incorrect actual test example with ID, label, score, threshold and discussion. |
| Limitations and ethics | Discuss small lesions, missing spatial evidence, centre/scanner shift and the consequences of false negatives or over-reliance on an unvalidated research model. |
| Authors | Confirm actual contributions with Michael Chang, Jie Shen and Anas Almasri. The proposal assigns future responsibilities and does not establish completed implementation work. |
| Paper | Use NeurIPS LaTeX. Verify exactly eight pages of main text, followed only by references. Caption figures and tables and refer to them in the text. Apply TA feedback throughout. |

Suggested page budget: abstract and introduction about 1.5 pages, background at most 1, data 1–1.5, architecture including figure about 1, results and discussion 2–3, limitations and ethics about 0.5, and conclusion at most 0.5. The rubric awards 4 points each for abstract, introduction, background, data, architecture, results, discussion and writing revision, and 2 each for the architecture figure, limitations, ethics and conclusion (40 total).
