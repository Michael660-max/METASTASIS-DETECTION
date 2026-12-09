# CSC413 · Detecting Metastases in Lymph-Node Slides

**Final report:** [CSC413_Final_Report_Metastasis_Detection.pdf](report/CSC413_Final_Report_Metastasis_Detection.pdf)

## Introduction

Can a small Transformer recognize metastatic tissue in CAMELYON16 slides more reliably than averaging the same patch features?

Both classifiers receive identical precomputed UNI features from [kaczmarj/camelyon16-uni](https://huggingface.co/datasets/kaczmarj/camelyon16-uni). Each slide has one binary label indicating whether metastatic tissue is present.

We compare a lightweight spatial Transformer against mean pooling followed by logistic regression to investigate whether learned patch aggregation improves slide-level metastasis classification.

## Model Architecture

Figure 1 shows the forward pass of both classifiers.

```mermaid
flowchart TD
    A["Released UNI features N × 1024 and coordinates N × 2"] --> B["Fixed annotation-independent selection M ≤ 1024"]
    B --> C["Linear feature projection M × 128"]
    B --> D["Full-slide coordinate normalization then MLP 2 → 128 → 128"]
    B --> E["Mean of selected UNI features"]
    C --> F["Add appearance and spatial vectors"]
    D --> F
    F --> G["Prepend learned CLS token"]
    G --> H["Two encoder blocks · 4 heads · FFN 512 · dropout 0.1"]
    H --> I["Final CLS representation"]
    I --> J["MLP 128 → 64 → 1"]
    J --> K["Sigmoid · slide metastasis probability"]
    E --> L["Training-fitted standardizer"]
    L --> M["Logistic regression · slide probability"]
```

**Figure 1. Forward computation of the slide classifier and the baseline.** For each slide, M = min(N, 1024) of its N patches are selected. Each selected UNI feature is projected to 128 dimensions and added to an embedding of the patch's normalized (x, y) coordinate, produced by a small multilayer perceptron (MLP). A learned classification (CLS) token is prepended, two Transformer encoder blocks with a feed-forward network (FFN) of width 512 mix information across patches, and the final CLS vector is mapped to one metastasis probability. The baseline averages the same selected features and applies standardization and logistic regression.

The slide classifier has **553,089 trainable parameters**. Frozen UNI parameters are excluded from this count.

| Component | Trainable Parameters |
|---|---:|
| Feature projection | 131,200 |
| Spatial coordinate MLP | 16,896 |
| Learned CLS token | 128 |
| Two Transformer encoder blocks | 396,544 |
| Classification head | 8,321 |
| **Total** | **553,089** |

### Model Configuration

| Hyperparameter | Value |
|---|---:|
| Input feature dimension | 1024 |
| Hidden dimension | 128 |
| Transformer encoder blocks | 2 |
| Attention heads | 4 |
| Feed-forward dimension | 512 |
| Classification hidden dimension | 64 |
| Dropout | 0.1 |
| Maximum patches per slide | 1024 |

### Baseline

The baseline averages the selected patch embeddings into one 1024-dimensional feature vector per slide. The pooled features are standardized using statistics fitted on the training set, followed by L2-regularized logistic regression.

Both classifiers use identical selected patches and dataset partitions.

## Data

### Dataset Source

We use the CAMELYON16 dataset, which contains whole-slide images of lymph-node tissue collected for breast cancer metastasis detection.

Rather than processing the original whole-slide images, we use released patch embeddings extracted with UNI, a pretrained computational pathology foundation model.

The provider cut 128 × 128 µm patches with a modified version of CLAM (Clustering-constrained Attention Multiple-instance Learning; Lu et al., 2021), an open-source whole-slide image toolkit that segments tissue, tiles it into patches and extracts patch features. UNI (Chen et al., 2024) is a ViT-L/16 model, meaning a large Vision Transformer that splits each input image into 16 × 16-pixel pieces. It was pretrained with self-supervision on more than 100 million tissue patches, none from CAMELYON16, and outputs one 1,024-dimensional vector per patch.

- [CAMELYON16 dataset](https://camelyon16.grand-challenge.org/)
- [Pre-extracted UNI embeddings](https://huggingface.co/datasets/kaczmarj/camelyon16-uni)

### Dataset Summary

| Statistic | Value |
|---|---:|
| Total slides | 399 |
| Normal slides | 239 |
| Metastatic slides | 160 |
| Original tissue patches | 4,089,581 |
| Median patches per slide | 9,370 |
| Minimum patches per slide | 144 |
| Maximum patches per slide | 46,492 |
| Total selected patches | 404,464 |
| Maximum selected patches per slide | 1,024 |
| UNI feature dimensions | 1,024 |
| Average patch retention per slide | 18.04% |

### Dataset Splits

| Split | Normal | Metastatic | Total |
|---|---:|---:|---:|
| Training | 127 | 89 | 216 |
| Validation | 32 | 22 | 54 |
| Official test | 80 | 49 | 129 |
| **Total** | **239** | **160** | **399** |

The original development cohort of 270 slides is divided 80/20 into training and validation partitions, stratified jointly by label and hospital (centre) code with seed 413. All patches stay with their parent slide. The 129 official test slides are unchanged and reserved for held-out evaluation.

Both classifiers use the same slide partitions. Model selection and classification threshold selection are performed using validation data rather than the official test set.

### Data Preprocessing

A CPU job on Modal (a cloud compute platform) downloads one slide at a time, saves a reproducible compact selection to a persistent Volume, and supplies identical selected features to both classifiers.

The preprocessing pipeline includes:

- Loading released UNI patch embeddings and corresponding spatial coordinates.
- Selecting up to 1,024 patches per slide using annotation-independent deterministic sampling.
- Maintaining alignment between selected features and coordinates.
- Normalizing spatial coordinates.
- Saving compact per-slide feature files.
- Verifying dataset partitions and feature integrity.

No image or stain augmentation is used, because the model operates on frozen precomputed features. Patch selections remain fixed across training runs to support controlled comparisons. The 399 compact slide outputs occupy approximately 1.56 GiB on Modal.

Original slides and feature caches are not committed to this repository.

## Setup and Reproduction

Follow [the Modal setup guide](infra/README.md) for authentication and storage details.

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the following commands from the repository root after configuring Modal:

```bash
modal run infra/modal_app.py::prepare --limit 3
modal run --detach infra/modal_app.py::prepare --limit 0
modal run --detach infra/modal_app.py::study      # validation study; produces the final model
modal run infra/modal_app.py::evaluate            # frozen thresholds, then one official test evaluation
```

The exploratory single run below can be repeated with `modal run --detach infra/modal_app.py::train --run-name uni_seed413_trial01 --epochs 10`.

The dataset requires a Hugging Face token with accepted dataset conditions in the Modal Secret `huggingface-secret`.

Bulk preparation verifies the pilot first. A T4 wrapper stores checkpoints, logs and validation predictions in the persistent Volume.


## Training

### Optimization

The Transformer is trained using binary cross-entropy with logits and the AdamW optimizer. Validation AUROC (area under the receiver operating characteristic curve, which measures how well metastatic slides are ranked above normal ones) is used to select the best checkpoint.

| Training Setting | Value |
|---|---|
| Optimizer | AdamW |
| Loss | Binary cross-entropy with logits |
| Selected learning rate | 0.0001 |
| Batch size | 1 slide |
| Training budget | 10 epochs |
| Selected training seed | 413 |
| Selected checkpoint | Epoch 5 |
| Hardware | NVIDIA T4 GPU on Modal |

### Initial Experiment

The initial run `uni_seed413_trial01` completed ten epochs on a T4.

On 54 validation slides, mean pooling plus logistic regression achieved AUROC 0.7912, and the best Transformer achieved 0.9062 at epoch 9.

Both classifiers used the same selected patches. Training outputs are saved under `/runs/uni_seed413_trial01/` in the Volume.

### Hyperparameter Tuning

A subsequent six-run validation study compared two learning rates across three training seeds, with fixed patches and splits.

| Learning Rate | Seed 413 | Seed 414 | Seed 415 | Mean ± Sample Standard Deviation |
|---|---:|---:|---:|---:|
| 0.0001 | 0.9247 | 0.9162 | 0.9219 | 0.9209 ± 0.0043 |
| 0.00003 | 0.8494 | 0.8949 | 0.7699 | 0.8381 ± 0.0633 |

A four-value logistic regression regularization sweep was also conducted.

| Regularization Parameter C | Validation AUROC |
|---|---:|
| 0.01 | 0.7841 |
| 0.1 | 0.7855 |
| 1 | 0.7912 |
| 10 | 0.7798 |

The study's prespecified rule selects the 0.0001 learning rate and seed-413 checkpoint from epoch 5, which achieved validation AUROC 0.9247.

The baseline uses C = 1.

[Aggregate study results](report/validation_study.json) contain the tuning evidence.

### Training Curve

Figure 2 shows the training curve of the selected run.

![Two line plots over 10 epochs. Left: training binary cross-entropy falls from 0.68 to 0.09, while validation binary cross-entropy reaches 0.35 at epoch 5, its minimum of 0.31 at epoch 7, then rises to 0.46 at epoch 10. Right: validation AUROC rises from 0.60 to a peak of 0.925 at epoch 5. A dashed line marks epoch 5.](report/figures/training_curve.png)

**Figure 2. Training behavior of the selected Transformer run.** Left: training and validation binary cross-entropy (BCE). Right: validation AUROC. The dashed line marks epoch 5, the selected checkpoint. Validation loss rising while training loss falls after epoch 5 is consistent with overfitting.

## Results

### Evaluation Metrics

AUROC is the primary evaluation metric because it measures how well the model ranks metastatic slides above normal slides independently of a particular classification threshold.

We additionally report accuracy, sensitivity, specificity, precision, F1-score (the harmonic mean of precision and sensitivity) and confusion matrix counts.

Classification thresholds were chosen by maximizing validation F1 before official test inference: 0.9293 for the Transformer and 0.0297 for the baseline.

### Held-out Test Performance

Held-out evaluation is complete on 129 official CAMELYON16 test slides, consisting of 80 normal and 49 metastatic slides.

| Test Metric | Transformer | Logistic Regression |
|---|---:|---:|
| AUROC | **0.8735** | 0.7222 |
| Accuracy | **0.8760** | 0.6512 |
| Sensitivity | 0.7143 | 0.7143 |
| Specificity | **0.9750** | 0.6125 |
| Precision | **0.9459** | 0.5303 |
| F1 | **0.8140** | 0.6087 |
| True positives | 35 | 35 |
| False negatives | 14 | 14 |
| True negatives | 78 | 49 |
| False positives | 2 | 31 |

Figure 3 shows the test-set ROC curves and confusion matrices.

![Left: ROC curves on the 129 test slides; the Transformer curve (AUROC 0.873) lies above the logistic-regression curve (AUROC 0.722). Middle: Transformer confusion matrix with 78 true negatives, 2 false positives, 14 false negatives and 35 true positives. Right: logistic-regression confusion matrix with 49 true negatives, 31 false positives, 14 false negatives and 35 true positives.](report/figures/test_performance.png)

**Figure 3. Test performance comparison.** Receiver operating characteristic (ROC) curves use the saved probabilities for all 129 test slides. Confusion matrices use the validation-selected thresholds; rows are reference labels and columns are predicted labels.

The Transformer reduces false positives substantially while both models miss 14 positive slides at their selected thresholds.

The paired AUROC difference is 0.1513, with a bootstrap 95% confidence interval of 0.0699–0.2424.

[Aggregate test results](report/test_evaluation.json) include thresholds, confidence intervals and provenance.

### Performance in Context

Several factors make this task difficult. Metastases may occupy only a small fraction of a slide, and the 1,024 sampled patches cover about 11% of a median slide, so some tumour tissue may never be sampled. Training also relies on only 216 slides and a frozen encoder. Under these constraints, the Transformer performs well above chance: its 95% bootstrap AUROC interval is 0.7982–0.9395, and the 95% interval for its paired improvement over a baseline with identical features (0.0699–0.2424) excludes zero. However, the 14 missed metastatic slides and the drop from validation AUROC (0.9247) to test AUROC (0.8735) show that the model is not clinically adequate. We hypothesize that the limited patch budget explains most of the missed slides, but we have not tested this directly.

### Qualitative Test Examples

The following examples are actual predictions from the official held-out test set.

| Slide | Ground Truth | Transformer Score | Transformer Prediction | Baseline Score | Baseline Prediction |
|---|---|---:|---|---:|---|
| test_029 | Metastasis | 0.962246 | Metastasis (correct) | 0.007781 | Normal (incorrect) |
| test_004 | Metastasis | 0.061007 | Normal (incorrect) | 0.000159 | Normal (incorrect) |

**Successful example — test_029**

For test_029, the Transformer score exceeds its frozen threshold of 0.9293, correctly identifying a positive slide that the baseline misses. This demonstrates a concrete case in which the aggregation systems differ despite receiving the same patch appearance features.

**Unsuccessful example — test_004**

For test_004, both models miss a reference-positive slide. The Transformer assigns a low score, so the error would persist across a broad range of thresholds.

Sampling may omit relevant tissue, or the sampled features and aggregation may fail to express the metastatic signal. These are hypotheses. The existing feature-level records do not establish the tissue-level cause.

## Discussion

The Transformer achieves a held-out AUROC of 0.8735 compared with 0.7222 for logistic regression.

Its advantage at the selected operating points is primarily fewer false positives, with the same count of missed positive slides.

Several mechanisms could plausibly explain the Transformer's advantage. Mean pooling can dilute a signal present in a few patches. Learned attention and nonlinear processing can combine patch evidence differently, while coordinates supply spatial context.

However, the systems also differ in capacity and coordinate access. Our experiments support their overall comparison. They do not isolate a causal contribution from attention or positional embeddings.

## Limitations

### Sparse Tumour Coverage

We retain up to 1,024 patches from a much larger slide. Uniform sampling may miss a small lesion. Larger patch budgets, repeated subsets and a prospectively evaluated sampling strategy are possible extensions.

### Limited Cohort and Grouping Information

The study uses a single development split and three training seeds. Its seed standard deviation measures variability within that split.

Patient identifiers are unavailable in the metadata used here. Centre, staining and scanner differences may also affect performance.

Independent external evaluation and patient-aware partitions where identifiers exist would provide stronger evidence of generalization.

### Frozen Representations and Incomplete Ablations

The released encoder determines which tissue features are available to the downstream model.

We have not compared encoders, varied patch budgets or isolated coordinates and attention in completed ablations. A longer training budget could change the smaller-learning-rate comparison.

### Calibration and Localization

AUROC evaluates ranking, and our classification thresholds optimize validation F1. Calibration has not been assessed.

A slide-level score alone provides limited information about where to inspect tissue. Attention visualization would require validation before being interpreted as evidence of a causal tissue contribution.

## Ethical Considerations

A model like this could be used to prioritize pathology review. False negatives could deprioritize slides containing metastases, and the 14 missed positive test slides show why this risk requires direct attention.

False positives could increase review workload. The operating point should therefore be chosen with the intended use and consequences specified, alongside appropriate human oversight.

The data represent a limited benchmark cohort. Stronger evidence would be needed across hospitals, scanners and populations before a healthcare application.

Reporting a high AUROC without its missed-positive count could encourage over-reliance. We report both the ranking measure and the confusion counts to make the observed limitations visible.

Use of the released embeddings must follow their non-commercial academic licence and attribution requirements.

## Repository Structure

```text
METASTASIS-DETECTION/
├── configs/                 # Model and experiment configurations
├── infra/                   # Modal infrastructure
├── report/
│   ├── figures/             # Training and evaluation figures
│   ├── CSC413_Final_Report_Metastasis_Detection.pdf
│   ├── validation_study.json
│   └── test_evaluation.json
├── scripts/                 # Preparation, training and evaluation
├── src/metastasis/          # Model and feature-processing implementation
├── tests/                   # Automated tests
├── README.md
└── requirements.txt
```

## Authors and Contributions

University of Toronto Mississauga — CSC413, Fall 2026

- Michael Chang
- Jie Shen
- Anas Almasri

The project was completed collaboratively through shared working sessions. All members contributed to project planning, methodological discussions, and the development of the final deliverables. Responsibilities overlapped throughout the implementation, experimentation, and report preparation stages, with members working together to resolve technical issues and review results.

## References

- Ehteshami Bejnordi et al. (2017). Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer. JAMA.
- Chen et al. (2024). Towards a General-Purpose Foundation Model for Computational Pathology. Nature Medicine.
- Lu et al. (2021). Data-efficient and weakly supervised computational pathology on whole-slide images. Nature Biomedical Engineering. (CLAM)
- Ilse, Tomczak, and Welling (2018). Attention-Based Deep Multiple Instance Learning. ICML.
- Shao et al. (2021). TransMIL: Transformer Based Correlated Multiple Instance Learning for Whole Slide Image Classification. NeurIPS.
- [CAMELYON16 UNI Feature Release](https://huggingface.co/datasets/kaczmarj/camelyon16-uni)

This repository is intended for academic research and educational purposes.