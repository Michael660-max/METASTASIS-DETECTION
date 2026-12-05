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

Final training curves, tuning records and held-out results are pending. [Feature release](https://huggingface.co/datasets/kaczmarj/camelyon16-uni)
