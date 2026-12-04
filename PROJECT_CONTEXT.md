# CSC413 final project context

## Scope and starting point · December 3, 2026

The local repository contained only Git metadata. The configured GitHub remote advertised no refs. The supplied proposal, *Learning Across Tissue Patches: Transformer-Based Metastasis Detection*, describes 1,024-dimensional precomputed UNI features. The team’s current design starts with raw CAMELYON16 slides and computes 512-dimensional frozen ResNet18 features. UNI feature counts, patch statistics and licensing statements from the proposal describe a different feature release. Recompute statistics and document the sources and terms of the raw slides and weights used here.

This setup includes a data inventory script, a configuration, a PyTorch slide classifier, dependencies and experiment conventions. The data, extracted features, trained checkpoints, metrics and final report have yet to be supplied or produced. TA proposal feedback was not supplied. Record the actual feedback and the revisions addressing it when available.

## Reproduce the setup

Run from the repository root with Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
mkdir -p data/raw data/metadata
python scripts/audit_data.py
```

Place only whole-slide images in the slide tree (keep masks separately). For another storage volume, use `python scripts/audit_data.py --slides /path/to/slides --metadata /path/to/slides.csv`. Build the CSV from the release inventory and reference labels using the header in `configs/slides.example.csv`. Use the filename stem as slide_id, train or test as official_partition, and 0 (normal) or 1 (metastasis) as label. Use documented patient and centre identifiers when available and leave unknown values blank. Preserve the source and version of each metadata mapping locally.

The audit reads the slide tree recursively, matches IDs case-insensitively, hashes complete files for identical content, checks label encoding, and reports partition counts and patient-ID coverage. Hashing a full WSI collection can take time. Missing inputs, file/metadata mismatches, duplicate IDs or content, and known cross-partition patient overlap produce a nonzero exit. Inspect official checksums and verify WSI readability before extraction. Byte hashes detect exact copies only. A successful audit of a subset does not establish cohort completeness.

## Cohort and split decisions

Plan for approximately 216 training, 54 validation and 129 official test slides. The challenge data page lists 130 test slides. The published evaluation used 129. The proposal also gives 111 positive training slides from release filenames, versus 110 in the original evaluation. Reconcile actual IDs, labels and exclusions against the official release before assigning splits. [Challenge data](https://camelyon16.grand-challenge.org/Data/) · [Published evaluation](https://jamanetwork.com/journals/jama/fullarticle/2665774)

Keep every official test slide in its original partition. Within official training, target an 80/20 division with seed 413, grouping known patients and balancing label and centre where feasible. Investigate any known cross-partition overlap. If patient IDs are unavailable, split by slide, keep every patch from each slide together, and disclose the limits of patient-level leakage checks. Save the exact manifest and per-partition counts, including exclusions and reasons. Fit scalers, choose hyperparameters and set the decision threshold using development data. Open test predictions only after selection.

## Pipeline and open implementation decisions

1. Extract tissue patches using OpenSlide. Select physical patch size, resolution, stride, tissue-mask rule and minimum tissue fraction on development slides. Record scanner resolution, number of accepted patches and slides with no usable tissue. Decide whether any augmentation is compatible with the frozen cache.
2. Run torchvision ResNet18 with IMAGENET1K_V1 weights in evaluation mode, with the matching image transform and gradient tracking disabled. Use global average pooled features before the classifier. Cache one matrix of shape N × 512 and one aligned N × 2 matrix of level-zero top-left coordinates per slide. Record extraction settings, weights and code revision alongside the cache.
3. Normalize coordinates relative to the tissue extent of the entire slide, using a shared longest-axis scale and handling zero extent. Select aligned rows of features and coordinates. Start with up to 1,024 patches per slide, resampling during training and using identical seeded subsets across models for evaluation. Record subset IDs or sampling seeds.
4. The implemented classifier projects 512→128 and adds a 2→128→128 coordinate MLP with ReLU. A learned CLS token passes through two Transformer encoder blocks with four heads, feed-forward width 512, ReLU and dropout 0.1. A 128→64→1 ReLU head reads CLS. Use binary cross-entropy with logits for training and sigmoid for inference. The cache excludes the frozen backbone from optimizer state.
5. Fit logistic regression on mean-pooled identical patch features after training-only standardization. Choose its regularization on validation. For the Transformer, record optimizer, learning rate, weight decay, batch size, epoch budget, checkpoint criterion, stopping rule and seed. Compare coordinate ablation and patch budget if feasible. Separate the effects of changing model capacity from claims about attention.
6. Report slide AUROC, confusion counts, sensitivity, specificity or false-positive rate, precision, accuracy and F1 at a validation-selected threshold. Compare both models on the same slides. Examine whether sparse tumour coverage or scanner differences plausibly explain errors and distinguish hypotheses from verified slide findings.

## Repository and experiment outputs

| Location | Purpose |
|---|---|
| configs/ | Shared defaults and input schema |
| scripts/ | Runnable inventory audit and future pipeline entry points |
| src/metastasis/ | Slide classifier and future reusable pipeline components |
| data/, cache/ | Local inputs, manifests and derived features, ignored by Git |
| runs/ | Local experimental outputs, ignored by Git |
| report/ | Final manuscript, references and curated evidence |

Use a new run directory such as `runs/2026-12-03_transformer_seed413_trial01/` per experiment. Save the resolved config, Git revision, environment versions, device, split and cache identifiers, training history by epoch, best checkpoint and validation metrics. For final evaluation, save one prediction row per slide with slide ID, reference label, model, probability, threshold and predicted label. Generate curves and examples from these records. Commit small, reviewed figures and aggregate tables under `report/figures/` and link them in the README. Keep raw WSIs, patient mappings and caches outside Git. Sharing weights is optional.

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
