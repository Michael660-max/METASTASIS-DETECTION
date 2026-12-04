# CSC413 · Detecting metastases in lymph-node slides

Can a small Transformer recognize metastatic tissue in CAMELYON16 slides more reliably than averaging the same patch features? Both classifiers will receive identical tissue patches encoded by a frozen ImageNet-pretrained ResNet18. Each slide has one binary label.

```mermaid
flowchart TD
    A[Raw slide] --> B[Tissue patches and aligned coordinates]
    B --> C[Frozen ResNet18 → N × 512 cached features]
    C --> D[Linear projection → N × 128]
    B --> E[Normalized x,y → spatial MLP → N × 128]
    D --> F[Add vectors per patch and prepend learned CLS]
    E --> F
    F --> G[Two masked encoder blocks · four heads · FFN 512]
    G --> H[CLS → linear 128 to 64 → ReLU → linear to 1 → sigmoid]
    C --> I[Mean over selected patches → standardize → logistic regression]
```

The slide classifier has **487,553 trainable parameters**. The feature projection accounts for 65,664, the spatial MLP for 16,896, the learned CLS token for 128, the two encoder blocks for 396,544 and the classification head for 8,321. Frozen ResNet18 parameters are excluded from this count.

The slide classifier and inventory audit are available. Raw-slide preprocessing, real-data training and evaluation are pending. The inventory check requires only Python 3.11 or later:

```bash
python3.11 scripts/audit_data.py
```

An empty checkout reports the missing slides and metadata and exits with status 1. See [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for installation, the manifest format, the proposed split, experiment outputs and the evidence required for submission. [CAMELYON16 data](https://camelyon16.grand-challenge.org/Data/)
