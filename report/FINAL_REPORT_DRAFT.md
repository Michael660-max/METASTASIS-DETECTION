# Learning Across Tissue Patches — Transformer-Based Metastasis Detection

Working content draft for the CSC413 final paper and repository documentation  
Michael Chang, Jie Shen and Anas Almasri  
University of Toronto  
December 5, 2026

## Draft status and submission requirements

This draft contains the implemented method and verified experimental results. Transfer and edit the paper sections into the NeurIPS LaTeX template, with exactly eight pages of main text and additional pages for references. The final report is due December 8, 2026. Submit the repository link on Crowdmark. Confirm that course staff can access the repository. The stated contact deadline for private repositories was December 1.

**Team input required.** Proposal writing feedback has not been supplied. Obtain it and apply each issue throughout the paper. Confirm the actual contributions of each author before submitting the contribution statement. The draft includes training and test-performance plots, an architecture diagram in Mermaid, and the exact training-history values. The architecture diagram still needs conversion to a figure suitable for LaTeX.

# Paper content

## Abstract

Whole-slide classification of lymph-node tissue is challenging because metastatic regions may occupy a small portion of a slide. We study whether a lightweight spatial Transformer can improve slide-level metastasis detection over mean pooling of the same tissue representations. We use publicly released CAMELYON16 patch embeddings from the frozen UNI histopathology encoder. Each patch has a 1,024-dimensional feature vector and an aligned spatial coordinate. We select up to 1,024 patches per slide with a reproducible annotation-independent sampler, project the features to 128 dimensions, add learned coordinate embeddings, and aggregate them with two Transformer encoder blocks. The comparison uses 216 training slides, 54 validation slides and 129 official test slides. A small validation study selects the learning rate across three training seeds, while logistic regression regularization is tuned on the same validation set. On the test set, the selected Transformer achieves AUROC 0.8735, compared with 0.7222 for logistic regression on mean-pooled features. At thresholds selected by validation F1, both models detect 35 of 49 positive slides, while the Transformer produces two false positives compared with 31 for the baseline. These results support learned spatial aggregation for this setting, while the 14 missed positive slides and limited validation cohort identify substantial remaining limitations.

## 1. Introduction

Whole-slide images digitize tissue sections at a resolution that allows detailed inspection of tissue morphology. Their large size presents a computational challenge, particularly when evidence of disease is localized to a small fraction of the tissue. CAMELYON16 provides a benchmark for detecting breast-cancer metastases in lymph-node sections, with slide-level reference diagnoses and a designated test partition [1].

A slide can contain many normal tissue patches even when its overall diagnosis is positive. Assigning the slide label to every patch would therefore provide misleading patch supervision. Multiple-instance learning addresses this setting by treating the slide as a bag of instances with one label. The learner must combine evidence across patches to produce a slide-level prediction [3].

Our project studies the aggregation step. We use fixed UNI representations extracted by an external feature-release provider, allowing us to train a compact classifier with limited computational resources. Each selected patch supplies both a feature vector describing tissue appearance and its location in the slide. A Transformer combines these inputs through self-attention and predicts the probability of metastasis.

The central question is whether this learned spatial aggregator performs better than a simpler classifier that averages identical selected patch features. Mean pooling followed by logistic regression provides a useful control because it uses the same frozen encoder, patches and slide partitions. Differences between these systems reflect the combined effects of learned aggregation, nonlinear capacity and spatial information.

Our contribution is an implemented and reproducible comparison on CAMELYON16. We provide annotation-independent patch selection, explicit split verification, a small validation study, and a frozen test evaluation. The Transformer achieves a test AUROC improvement of 0.1513 over the baseline. Its advantage at the selected operating points is primarily fewer false positives, with the same count of missed positive slides.

## 2. Background and related work

### 2.1 Whole-slide metastasis detection

CAMELYON16 established a benchmark for lymph-node metastasis detection in digitized histopathology. The published challenge evaluation uses 270 development slides and 129 test slides [1]. The corrected release documentation records changes that matter for reproducing class counts, including relabeling normal_086 as tumor_111 and removing duplicate test_049 [6].

### 2.2 Multiple-instance learning

In multiple-instance learning, the model receives a bag of instances and a bag-level label. For our task, instances are tissue patches and the bag is a slide. Ilse et al. introduced attention-based aggregation that learns how to weight instances in a bag [3]. This motivates using aggregation that can emphasize informative tissue regions rather than assigning equal weight to every selected patch.

### 2.3 Transformer aggregation and foundation features

TransMIL applies Transformer-based modeling to relationships among whole-slide patch representations and incorporates spatial information [4]. Our implementation uses a small conventional Transformer with a learned coordinate MLP. Its architecture is specified in Section 4.

UNI is a self-supervised histopathology foundation model introduced by Chen et al. [2]. We use released patch features computed with UNI, keeping the representation fixed during our experiments. This permits a controlled comparison of downstream aggregation methods. The feature provider supplies aligned coordinate arrays and documents the physical patch size [5].

The present comparison uses identical appearance features for both classifiers. The Transformer additionally receives coordinates and has substantially more trainable capacity. A dedicated coordinate ablation or attention-based MIL control would be needed to attribute the improvement to an individual component.

## 3. Data and preprocessing

### 3.1 Source and cohort

We use CAMELYON16 lymph-node whole-slide images through the precomputed UNI release kaczmarj/camelyon16-uni. The pinned dataset revision is 4f795b7392aef72bd1098a659cc30d27ab823061. The release contains one feature tensor and one coordinate file per slide. The provider describes 128 × 128 µm patches produced using a modified CLAM pipeline, with patch rows aligned between the two files [5].

We verified the feature and coordinate slide-ID inventories against the official reference CSV. Development filename labels were checked against the reference type. Test labels use the same official reference. The corrected cohort contains 399 slides, including 160 positive and 239 normal slides. The original development cohort has 111 positive and 159 normal slides. The official test cohort has 49 positive and 80 normal slides [6].

**Table 1. Slide counts by project partition.** The validation subset is formed exclusively from the official development cohort. Positive denotes a slide containing metastasis.

| Partition | Normal | Positive | Total | Positive fraction |
|---|---:|---:|---:|---:|
| Training | 127 | 89 | 216 | 41.2% |
| Validation | 32 | 22 | 54 | 40.7% |
| Official test | 80 | 49 | 129 | 38.0% |
| Total | 239 | 160 | 399 | 40.1% |

The modest class imbalance makes accuracy alone an incomplete description of performance. Table 1 also shows that validation estimates are based on only 22 positive slides.

### 3.2 Split construction and leakage controls

We preserve the official test partition. The 270 development slides are divided 80/20 using split seed 413, stratified jointly by label and the centre code in the official reference. Every selected patch remains with its parent slide. The reference metadata used here omit patient identifiers, so independence can be verified at the slide level. Patient-level independence remains a limitation.

The standardizer and logistic regression are fitted on training slides. Transformer parameter updates also use training slides. Validation determines hyperparameters, checkpoint epoch and decision thresholds. The chosen model hashes and thresholds were saved before test inference. The test results have now been examined, and any subsequent model development would need to disclose that exposure.

### 3.3 Features, coordinates and patch statistics

Each slide initially has an N × 1,024 feature tensor and an aligned N × 2 coordinate array. N varies across slides.

Across all 399 slides, the coordinate metadata record 4,089,581 original patches. The median is 9,370 patches per slide, with a range of 144–46,492. Only nine slides contain at most 1,024 patches. The compact selection retains 404,464 patches in total. Averaged over slides, 18.04% of patches are retained, so the selected subset can cover a small fraction of a large slide.

These statistics were recomputed from the original-count metadata and selected indices of the prepared bags on Modal. The evidence is saved as /prepared/88392292cf2a0125/report_statistics.json.

For a slide with coordinates c_i = (x_i, y_i), we compute its coordinate minima over all original patches and use one common axis scale:

```math
o = (min_i x_i, min_i y_i)
s = max(1, max_i x_i - min_i x_i, max_i y_i - min_i y_i)
normalized_c_i = (c_i - o) / s
```

A common scale preserves the aspect ratio of the coordinate layout. Bounds are computed from the complete original coordinate array before selecting patches.

### 3.4 Annotation-independent selection and persistence

We select M = min(N, 1,024) patches uniformly without replacement. A SHA-256 digest of the sampling seed and slide ID initializes a NumPy PCG64 generator. Sampling seed 413 is fixed throughout the study. Selected source row indices are saved, ensuring both classifiers receive identical appearance features.

Our implementation uses fixed subsets across training epochs. The proposal suggested epoch-wise resampling, but the completed controlled experiment uses persistent fixed subsets. Image augmentation and stain augmentation are absent from our downstream pipeline because it operates on frozen released features. Varying training seeds changes initialization, dropout and slide order while preserving the selected patches.

Preparation runs on Modal CPUs. Each slide's feature tensor and coordinates download directly from Hugging Face into temporary container storage. Size, available LFS checksums, array shape, row alignment and finite-value checks are performed. Compact outputs are verified and committed to a persistent Volume before temporary originals are cleaned up. The 399 compact files occupy 1,671,583,556 bytes, approximately 1.56 GiB. The pipeline records dataset revision, sampling settings, normalization, source checksums and split metadata.

## 4. Model architecture

### 4.1 Forward pass

For selected patch i, the input appearance vector f_i has 1,024 dimensions. A linear layer maps it to 128 dimensions. A spatial MLP maps the normalized two-dimensional coordinate to the same width. The patch token is their sum:

```math
z_i = W_f f_i + b_f + Linear_2(ReLU(Linear_1(normalized_c_i)))
```

The coordinate MLP has dimensions 2 → 128 → 128. Self-attention cost grows quadratically with the number of tokens, motivating the bounded patch sample. A learned 128-dimensional CLS token is prepended to the patch sequence. The resulting (M + 1) × 128 sequence passes through two Transformer encoder blocks. Each block has four attention heads, giving head dimension 32, and a feed-forward network with hidden width 512. It uses residual connections, ReLU, dropout 0.1 and post-residual layer normalization with epsilon 0.00001. Padding masks are supported for padded tokens. The completed training runs process one slide per batch.

The final CLS representation passes through a 128 → 64 → 1 MLP with ReLU in its hidden layer. The output is a scalar logit. Sigmoid converts it into a metastasis probability. Training uses numerically stable binary cross-entropy with logits.

**Figure 1. Forward computation of the slide classifier.** Feature and coordinate rows are selected together. The same selected appearance features also feed the mean-pooling baseline.

```mermaid
flowchart TD
    A["Released UNI features N × 1024 and coordinates N × 2"] --> B["Fixed annotation-independent selection M ≤ 1024"]
    B --> C["Linear feature projection M × 128"]
    B --> D["Full-slide coordinate normalization then MLP 2 → 128 → 128"]
    C --> E["Add appearance and spatial vectors"]
    D --> E
    E --> F["Prepend learned CLS token"]
    F --> G["Two encoder blocks · 4 heads · FFN 512 · dropout 0.1"]
    G --> H["Final CLS representation"]
    H --> I["MLP 128 → 64 → 1"]
    I --> J["Sigmoid · slide metastasis probability"]
    B --> K["Mean of selected UNI features"]
    K --> L["Training-fitted standardizer"]
    L --> M["Logistic regression · slide probability"]
```

### 4.2 Parameter count

The slide classifier has 553,089 trainable parameters. UNI features are precomputed, and the encoder is outside the trainable classifier.

**Table 2. Trainable classifier parameter breakdown.** Counts include weights and biases.

| Component | Calculation | Parameters |
|---|---|---:|
| Feature projection | 1,024 × 128 + 128 | 131,200 |
| Coordinate MLP | (2 × 128 + 128) + (128 × 128 + 128) | 16,896 |
| CLS token | 128 | 128 |
| Two encoder blocks | 2 × 198,272 | 396,544 |
| Classification head | (128 × 64 + 64) + (64 × 1 + 1) | 8,321 |
| Total | Sum of components | 553,089 |

Within each encoder block, attention projections contribute 66,048 parameters, the two feed-forward layers contribute 131,712, and the two layer-normalization operations contribute 512.

### 4.3 Mean-pooling baseline

The baseline averages the identical selected 1,024-dimensional patch features into one slide vector. A standardizer estimates the mean and standard deviation of each feature using training slides. L2-regularized logistic regression then predicts the slide label.

The logistic classifier has 1,025 fitted coefficients including its intercept. Its standardizer additionally estimates 2,048 feature statistics. This control tests whether a learned spatial aggregation system improves on a compact classifier using the same appearance representations.

## 5. Training and experimental design

### 5.1 Optimization

We optimize the slide classifier with unweighted binary cross-entropy. For label y and logit a, the per-slide objective is softplus(a) − ya. AdamW uses learning rate 0.0001 for the selected configuration, weight decay 0.01, betas (0.9, 0.999), and epsilon 0.00000001. Batch size is one slide. Each run lasts ten epochs with shuffled training-slide order. The earliest checkpoint achieving the highest validation AUROC is retained.

The model uses independently initialized Xavier-uniform weight matrices in its two encoder blocks. Training seed controls model initialization, dropout and slide order. Sampling seed is recorded separately. Runs execute on one Modal T4 GPU with two CPU cores and 8 GiB of requested container memory. The software specification pins Python 3.11, PyTorch 2.5.1, NumPy 1.26.4 and scikit-learn 1.5.2. GPU kernel variation can affect repeat runs with the same seed.

### 5.2 Validation study

An initial exploratory ten-epoch run achieved validation AUROC 0.906250 and motivated the controlled follow-up study. For that study, we predeclared two learning rates, 0.0001 and 0.00003, and three training seeds, 413, 414 and 415. All six runs use the same fixed patches, development split and ten-epoch budget. We select the learning rate by mean best-checkpoint validation AUROC across seeds. We nominate seed 413 for that rate as the representative run. This rule was recorded before the study completed.

**Table 3. Transformer hyperparameter study.** Each entry is the highest validation AUROC in a ten-epoch run. SD is sample standard deviation across training seeds.

| Learning rate | Seed 413 | Seed 414 | Seed 415 | Mean ± SD |
|---|---:|---:|---:|---:|
| 0.0001 | 0.9247 | 0.9162 | 0.9219 | 0.9209 ± 0.0043 |
| 0.00003 | 0.8494 | 0.8949 | 0.7699 | 0.8381 ± 0.0633 |

Table 3 favors 0.0001 under this compute budget. The selected run is uni_validation_v1_lr0.0001_seed413. Its selected checkpoint is epoch 5. The smaller learning rate may require a longer training budget, especially because two of its runs attained their best score at epoch 10.

The baseline uses the same validation cohort to select C from 0.01, 0.1, 1 and 10. Their validation AUROCs are 0.7841, 0.7855, 0.7912 and 0.7798, respectively. We retain C=1 with scikit-learn's L2 logistic regression and a maximum of 2,000 solver iterations.

### 5.3 Selected run's training curve

![Selected model training curve](figures/training_curve.png)

**Figure 2. Training behavior of the selected Transformer run.** The first panel shows training and validation BCE. The second shows validation AUROC. The dashed line marks epoch 5, the selected checkpoint. The measured values are listed below.

| Epoch | Training BCE | Validation BCE | Validation AUROC |
|---|---:|---:|---:|
| 1 | 0.678299 | 0.676925 | 0.603693 |
| 2 | 0.655387 | 0.667483 | 0.676136 |
| 3 | 0.583119 | 0.581647 | 0.816761 |
| 4 | 0.385599 | 0.367945 | 0.866477 |
| 5 | 0.218752 | 0.347367 | 0.924716 |
| 6 | 0.228914 | 0.388002 | 0.859375 |
| 7 | 0.223243 | 0.307385 | 0.903409 |
| 8 | 0.163231 | 0.327580 | 0.901989 |
| 9 | 0.092683 | 0.359027 | 0.892045 |
| 10 | 0.092354 | 0.456567 | 0.892045 |

Figure 2 shows that lower training loss in later epochs does not consistently improve validation ranking. Epoch 7 has the lowest validation BCE, while epoch 5 has the highest validation AUROC. This distinction follows from the metrics measuring probability error and ranking, respectively. Our predeclared checkpoint criterion selects epoch 5. The final validation BCE increase alongside decreasing training BCE is consistent with overfitting.

### 5.4 Threshold selection and final evaluation

For each selected model, we choose a threshold that maximizes F1 on the 54 validation slides. Ties are resolved by sensitivity and then the highest threshold. A score greater than or equal to the threshold predicts metastasis. The resulting thresholds are 0.9292929769 for the Transformer and 0.02965907524 for the baseline.

These thresholds reflect the validation objective and the fitted score distributions. They should be interpreted together with sensitivity and false-positive rate. A clinical operating-point requirement would need to be specified and validated separately.

Before test inference, we reproduce the saved validation probabilities and persist the thresholds, checkpoint hash, baseline hash, settings hash and manifest hash. We then evaluate fixed models on all 129 official test slides.

## 6. Results

### 6.1 Metrics and uncertainty

Our primary measure is slide-level AUROC, which measures how well predictions rank positive slides above normal slides across thresholds. We also report sensitivity, specificity, false-positive rate, precision, F1 and accuracy at the frozen validation-selected thresholds. Sensitivity makes the missed-metastasis count visible, while precision and false-positive rate describe the burden of false alarms.

We estimate 95% percentile intervals with 2,000 class-stratified bootstrap resamples of the test cohort, using bootstrap seed 413. Each resample uses identical sampled slides for both models, allowing a paired AUROC difference interval. These intervals characterize slide-sampling uncertainty conditional on these fixed models. They do not capture uncertainty from new hospitals or the full training procedure.

### 6.2 Quantitative test performance

**Table 4. Performance on the 129 official test slides.** The cohort contains 49 positive and 80 normal slides. Thresholds are selected using validation F1 before test inference.

| Measure | Transformer | Mean pooling + logistic regression |
|---|---:|---:|
| AUROC | 0.8735 | 0.7222 |
| AUROC 95% bootstrap interval | 0.7982–0.9395 | 0.6237–0.8082 |
| Accuracy | 0.8760 | 0.6512 |
| Sensitivity | 0.7143 | 0.7143 |
| Specificity | 0.9750 | 0.6125 |
| False-positive rate | 0.0250 | 0.3875 |
| Precision | 0.9459 | 0.5303 |
| F1 | 0.8140 | 0.6087 |
| True positives | 35 | 35 |
| False negatives | 14 | 14 |
| True negatives | 78 | 49 |
| False positives | 2 | 31 |

Table 4 shows a paired AUROC improvement of 0.1513, with bootstrap 95% interval 0.0699–0.2424. At the chosen operating points, the Transformer produces 29 fewer false positives while detecting the same number of positive slides. Equal true-positive counts do not establish that the two models detect the same individual positive slides.

![Official test ROC and confusion matrices](figures/test_performance.png)

**Figure 3. Test performance comparison.** ROC curves use saved probabilities for 129 test slides, including 49 positive and 80 normal slides. Confusion matrices use the frozen validation-F1 thresholds. The AUROC bootstrap 95% intervals are 0.7982–0.9395 for the Transformer and 0.6237–0.8082 for logistic regression. Rows denote reference labels and columns denote predicted labels.

### 6.3 Two actual test examples

**Table 5. An illustrative successful and unsuccessful Transformer prediction.** These are actual saved predictions. We selected the positive slide with the highest Transformer score and the positive slide with the lowest Transformer score to illustrate contrasting outcomes. This selection is for qualitative discussion.

| Slide | Reference label | Transformer score | Transformer prediction | Baseline score | Baseline prediction |
|---|---|---:|---|---:|---|
| test_029 | Metastasis | 0.962246 | Metastasis, correct | 0.007781 | Normal, incorrect |
| test_004 | Metastasis | 0.061007 | Normal, incorrect | 0.000159 | Normal, incorrect |

For test_029, the Transformer score exceeds its frozen threshold of 0.929293, correctly identifying a positive slide that the baseline misses. This demonstrates a concrete case in which the aggregation systems differ despite receiving the same patch appearance features.

For test_004, both models miss a reference-positive slide. The Transformer assigns a low score, so the error would persist across a broad range of thresholds. Sampling may omit relevant tissue, or the sampled features and aggregation may fail to express the metastatic signal. These are hypotheses. The existing feature-level records do not establish the tissue-level cause.

**Team task before submission.** Add tissue views or another clearly labeled visualization for these two examples if available, using the source slide and saved indices to locate selected regions. Verify any morphological explanation against the actual image and reference annotations. Include captions with slide ID, label, score and threshold. The numeric examples above can already support the README's successful/unsuccessful prediction requirement.

## 7. Discussion

The Transformer performs reasonably on this difficult benchmark relative to the implemented baseline. Both systems share the frozen UNI features, patch selections and partitions. The Transformer achieves higher AUROC across the three tested training seeds at the selected learning rate and improves held-out AUROC by 0.1513. This supports the practical value of the more expressive spatial aggregation system in our setting.

The operating-point comparison adds an important qualification. At validation-F1-selected thresholds, both systems detect 35 positive slides. The Transformer's higher precision and specificity arise from reducing false alarms. The result therefore supports improved discrimination, while sensitivity remains a substantial limitation. Missing 14 of 49 positive slides would be consequential in a diagnostic workflow.

The gap between selected validation AUROC, 0.9247, and test AUROC, 0.8735, also qualifies the result. Validation estimates rely on only 54 slides and participate in selecting learning rate, checkpoint and threshold. Differences in slide characteristics and selection-related optimism can contribute to the gap. We have measured the gap, while its individual causes remain unverified.

The selected run shows that training longer can lower training loss while worsening generalization. Saving the highest-validation-AUROC checkpoint is consequential, and epoch 10 would provide a weaker validation ranking than the retained epoch-5 model. The smaller learning rate learns more slowly and varies more across seeds under the fixed budget.

Several mechanisms could plausibly explain the Transformer's advantage. Mean pooling can dilute a signal present in a few patches. Learned attention and nonlinear processing can combine patch evidence differently, while coordinates supply spatial context. However, the systems also differ in capacity and coordinate access. Our experiments support their overall comparison. They do not isolate a causal contribution from attention or positional embeddings.

## 8. Limitations and ethical considerations

### 8.1 Limitations

**Sparse tumour coverage.** We retain up to 1,024 patches from a much larger slide. Uniform sampling may miss a small lesion. For a slide with N patches, k tumour-containing patches and a sample of M patches, the probability of selecting at least one relevant patch under uniform sampling without replacement is 1 − choose(N − k, M) / choose(N, M), with boundary cases handled appropriately. We have not measured k for the evaluated slides. Larger budgets, repeated subsets and a prospectively evaluated sampling strategy are possible extensions.

**Limited cohort and grouping information.** The study uses a single development split and three training seeds. Its seed SD measures variability within that split. Patient identifiers are unavailable in the metadata used here. Centre, staining and scanner differences may also affect performance. Independent external evaluation and patient-aware partitions where identifiers exist would provide stronger evidence of generalization.

**Frozen representations and incomplete ablations.** The released encoder determines which tissue features are available to the downstream model. We have not compared encoders, varied patch budgets or isolated coordinates and attention in completed ablations. A longer budget could change the smaller-learning-rate comparison.

**Calibration and localization.** AUROC evaluates ranking, and our classification thresholds optimize validation F1. Calibration has not been assessed. A slide-level probability alone provides limited information about where to inspect tissue. Attention visualization would require validation before being interpreted as evidence of a causal tissue contribution.

### 8.2 Ethical considerations

A model like this could be used to prioritize pathology review. False negatives could deprioritize slides containing metastases, and the 14 missed positive test slides show why this risk requires direct attention. False positives could increase review workload. The operating point should therefore be chosen with the intended use and consequences specified, alongside appropriate human oversight.

The data represent a limited benchmark cohort. Stronger evidence would be needed across hospitals, scanners and populations before a healthcare application. Reporting a high AUROC without its missed-positive count could encourage over-reliance. We report both the ranking measure and the confusion counts to make the observed limitations visible.

Use of the released embeddings must follow their non-commercial academic licence and attribution requirements [5]. Credentials are stored in a Modal Secret. The repository contains processing and training code, aggregate evidence and documentation. Large feature files and private credentials are kept in their designated storage locations.

## 9. Conclusion

We implemented a lightweight spatial Transformer for slide-level metastasis classification using fixed UNI patch features. Against logistic regression on identical mean-pooled patch features, the selected model improves official test AUROC from 0.7222 to 0.8735 and reduces false positives from 31 to two at validation-selected thresholds. Both models detect 35 of 49 positive slides. The comparison supports learned spatial aggregation under the evaluated protocol, while incomplete sensitivity, sampling coverage and limited validation data remain central limitations. The next research steps would examine missed slides, sampling coverage and external generalization.

## References for the paper

1. Ehteshami Bejnordi, B. et al. Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer. JAMA 318(22), 2199–2210, 2017. [Publisher article](https://jamanetwork.com/journals/jama/fullarticle/2665774)
2. Chen, R. J. et al. Towards a general-purpose foundation model for computational pathology. Nature Medicine 30, 850–862, 2024. [Publisher article](https://www.nature.com/articles/s41591-024-02857-3)
3. Ilse, M., Tomczak, J. and Welling, M. Attention-based Deep Multiple Instance Learning. Proceedings of ICML, PMLR 80, 2127–2136, 2018. [Proceedings](https://proceedings.mlr.press/v80/ilse18a.html)
4. Shao, Z. et al. TransMIL: Transformer based Correlated Multiple Instance Learning for Whole Slide Image Classification. NeurIPS 34, 2021. [Proceedings](https://proceedings.neurips.cc/paper/2021/hash/10c272d06794d3e5785d5e7c5356e9ff-Abstract.html)
5. Kaczmarzyk, J. CAMELYON16 patch embeddings made with UNI. Dataset revision 4f795b7392aef72bd1098a659cc30d27ab823061. Accessed December 5, 2026. [Dataset release](https://huggingface.co/datasets/kaczmarj/camelyon16-uni)
6. CAMELYON16 release notes and official evaluation reference. Accessed December 5, 2026. [Release notes](https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/README.md), [Reference CSV](https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/evaluation/reference.csv)

# Material for the README and submission preparation

## Authors and contribution statement

Authors are Michael Chang, Jie Shen and Anas Almasri.

**Team input required.** Confirm actual implementation, experimentation, analysis and writing contributions. The proposal's planned division is insufficient evidence for completed work. Fill the following table with contributions confirmed by the team.

| Author | Actual completed contributions to confirm |
|---|---|
| Michael Chang | [TEAM INPUT REQUIRED] |
| Jie Shen | [TEAM INPUT REQUIRED] |
| Anas Almasri | [TEAM INPUT REQUIRED] |

The proposal records that Michael contributed the concept, introduction and proposed architecture, Jie contributed related work, experimental design, evaluation methodology and the architecture figure, and Anas contributed data description, exploratory analysis and ethical considerations. Verify that wording against the final team account. Confirm whether course rules require any disclosure of coding or writing assistance and add the appropriate statement.

## Reproduction and evidence locations

The active preparation, training and evaluation source is committed in the repository. Feature preparation uses src/metastasis/preparation.py, the shared loader uses src/metastasis/features.py, the model uses src/metastasis/model.py, and the training and evaluation entry points are scripts/train.py and scripts/evaluate.py. Modal wrappers are in infra/modal_app.py.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
modal setup
modal run infra/modal_app.py::prepare --limit 3
modal run --detach infra/modal_app.py::prepare --limit 0
modal run --detach infra/modal_app.py::study
modal run --detach infra/modal_app.py::evaluate
```

Authentication instructions are in infra/README.md. Preparation and study resume behavior preserves completed outputs. Existing runs remain on the Modal Volume. Completed evaluation returns its saved summary. Keep the existing test exposure in the record when reproducing or extending the experiments.

| Evidence | Location |
|---|---|
| Selected model history | Modal Volume /runs/uni_validation_v1_lr0.0001_seed413/history.csv |
| Selected Transformer weights | Modal Volume /runs/uni_validation_v1_lr0.0001_seed413/transformer.pt |
| Selected baseline and scaler | Modal Volume /runs/uni_validation_v1_lr0.0001_seed413/baseline.npz |
| Study plan | configs/validation_study.toml |
| Aggregate study results | report/validation_study.json |
| Frozen thresholds and hashes | Modal Volume /evaluations/uni_validation_v1/selection.json |
| Actual per-slide test predictions | Modal Volume /evaluations/uni_validation_v1/test_predictions.csv |
| Aggregate test results | report/test_evaluation.json |
| Complete workflow and storage details | infra/README.md |
| Project decisions and progress | PROJECT_CONTEXT.md |

## README content to transfer

| Required component | Content already drafted here | Remaining work |
|---|---|---|
| Introduction | Abstract and Section 1 | Adapt opening to repository readers |
| Model diagram and parameter count | Figure 1 and Table 2 | Render a legible architecture figure |
| Successful and unsuccessful test examples | Table 5 and example analysis | Add tissue or coordinate visualization where feasible |
| Data source, statistics and transformations | Section 3 and Table 1 | Add a patch-count figure if space permits |
| Train/validation/test split | Section 3.2 | Link the reproducible split workflow |
| Training curve | Figure 2 caption and measured history | Include the supplied curve in the final documents |
| Hyperparameter tuning | Section 5.2 and Table 3 | Link the exported study evidence |
| Quantitative and qualitative results | Sections 6 and 7, Tables 4 and 5 | Verify captions and references after editing |
| Limitations and ethics | Section 8 | Integrate actual proposal feedback |
| Authors | Contribution table above | Obtain confirmed actual contributions |

## Eight-page paper assembly

Use the NeurIPS LaTeX template and exactly eight pages of main text. Additional pages are available for references. These README and submission notes belong outside the submitted paper body.

The supplied section guidance suggests about 1.5 pages for abstract and introduction, at most one page for background, 1–1.5 for data, about one page for architecture including its figure, 2–3 for results and discussion, about half a page for limitations and ethics, and at most half a page for conclusion. Training details can be integrated with architecture or experiments. Adjust the draft after figures and tables are typeset, then count the actual PDF pages.

## Rubric and final checks

| Rubric item | Points | Draft evidence and final action |
|---|---:|---|
| Abstract | 4 | Replace proposal intentions with the completed experiment and actual test results |
| Introduction | 4 | State the research question, task and completed comparison clearly |
| Background and related work | 4 | Define MIL and WSI, cite referenced methods and add TA-suggested work |
| Data | 4 | Include verified counts, feature provenance, preprocessing and split limitations |
| Model architecture | 4 | Give dimensions, operations, loss, optimizer and selection protocol |
| Architecture figure | 2 | Render Figure 1 with readable dimensions and a complete forward pass |
| Results | 4 | Include baseline, justified metrics, captions, intervals and actual examples |
| Discussion | 4 | Interpret false positives, missed metastases, validation gap and confounding factors |
| Limitations | 2 | Discuss sampling, cohort, calibration and missing ablations with possible extensions |
| Ethical considerations | 2 | Connect possible use to false negatives, workload, generalization and licence terms |
| Conclusion | 2 | Keep claims consistent with the 129-slide test results |
| Writing revision | 4 | Obtain feedback and apply each identified issue throughout the final text |
| Total | 40 | Complete manuscript, README evidence and staff access checks |

Before submission, verify the main-text page count, references, all table and figure numbering, authors' names and contributions, repository access, and the Crowdmark repository link. Confirm that code and source links are present and that credentials, raw slides and feature caches remain outside Git.
