# CSC413 · Detecting metastases in lymph-node slides

Can a small Transformer recognize metastatic tissue in CAMELYON16 slides more reliably than averaging the same patch features? Both classifiers will receive identical precomputed UNI features from kaczmarj/camelyon16-uni. Each slide has one binary label.

```mermaid
flowchart TD
    A[Released per-slide arrays] --> B[Shared patch selection and aligned coordinates]
    B --> C[Frozen UNI → N × 1024 selected features]
    C --> D[Linear projection → N × 128]
    B --> E[Normalized x,y → spatial MLP → N × 128]
    D --> F[Add vectors per patch and prepend learned CLS]
    E --> F
    F --> G[Two masked encoder blocks · four heads · FFN 512]
    G --> H[CLS → linear 128 to 64 → ReLU → linear to 1 → sigmoid]
    C --> I[Mean over selected patches → standardize → logistic regression]
```

The slide classifier has **553,089 trainable parameters**. The feature projection accounts for 131,200, the spatial MLP for 16,896, the learned CLS token for 128, the two encoder blocks for 396,544 and the classification head for 8,321. Frozen UNI parameters are excluded from this count.

The cohort uses 216 training, 54 validation and 129 official test slides. A CPU Modal job downloads one slide at a time, saves a reproducible compact selection to a persistent Volume, and supplies identical selected features to both classifiers. A T4 wrapper stores checkpoints, logs and validation predictions in the same Volume.

Follow [the Modal setup guide](infra/README.md) for authentication and storage details. Run from the repository root after installing requirements and configuring Modal:

```bash
modal run infra/modal_app.py::prepare --limit 3
modal run --detach infra/modal_app.py::prepare --limit 0
modal run --detach infra/modal_app.py::train --run-name uni_seed413_trial01 --epochs 10
```

The dataset requires a Hugging Face token with accepted dataset conditions in the Modal Secret huggingface-secret. Bulk preparation verifies the pilot first. [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) records the current implementation and submission evidence still required.

The initial run uni_seed413_trial01 completed ten epochs on a T4. On 54 validation slides, mean pooling plus logistic regression achieved AUROC 0.7912 and the best Transformer achieved 0.9062 at epoch 9. Both used the same selected patches. The 399 compact slide outputs occupy about 1.56 GiB on Modal. Training outputs are saved under /runs/uni_seed413_trial01/ in the Volume.

A subsequent six-run validation study compared two learning rates across three training seeds, with fixed patches and splits. Best-checkpoint validation AUROC averaged **0.9209 ± 0.0043** (sample SD) at learning rate 0.0001 and **0.8381 ± 0.0633** at 0.00003. A four-value logistic regression sweep selected C=1, with AUROC 0.7912.

The study's prespecified rule selects the 0.0001 learning rate and seed-413 checkpoint from epoch 5, which achieved validation AUROC 0.9247. [Aggregate study results](report/validation_study.json) and [project context](PROJECT_CONTEXT.md) contain the tuning evidence and limitations. Held-out evaluation is complete on 129 official test slides. Thresholds were chosen by maximizing validation F1 before test inference.

| Test metric | Transformer | Logistic regression |
|---|---:|---:|
| AUROC | 0.8735 | 0.7222 |
| Sensitivity | 0.7143 | 0.7143 |
| Specificity | 0.9750 | 0.6125 |
| Precision | 0.9459 | 0.5303 |
| F1 | 0.8140 | 0.6087 |
| True positives / false negatives | 35 / 14 | 35 / 14 |
| True negatives / false positives | 78 / 2 | 49 / 31 |

The Transformer reduces false positives substantially while both models miss 14 positive slides at their selected thresholds. The paired AUROC difference is 0.1513 with bootstrap 95% interval 0.0699–0.2424. [Aggregate test results](report/test_evaluation.json) include thresholds, confidence intervals and provenance. Final training figures and qualitative test-example analysis remain pending. [Feature release](https://huggingface.co/datasets/kaczmarj/camelyon16-uni)
