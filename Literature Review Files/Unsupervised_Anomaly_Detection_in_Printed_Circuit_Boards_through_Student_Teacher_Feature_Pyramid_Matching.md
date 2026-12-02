# Unsupervised Anomaly Detection in Printed Circuit Boards through Student–Teacher Feature Pyramid Matching

## 1. Paper Details

| Field | Details |
|---|---|
| **Title** | Unsupervised Anomaly Detection in Printed Circuit Boards through Student–Teacher Feature Pyramid Matching |
| **Authors** | Venkat Anil Adibhatla, Yu-Chieh Huang, Ming-Chung Chang, Hsu-Chi Kuo, Abhijeet Utekar, Huan-Chuang Chih, Maysam F. Abbod, and Jiann-Shing Shieh |
| **Publication year** | 2021 |
| **Journal** | *Electronics*, Volume 10, Article 3177 |
| **Issue** | 24 |
| **Publication date** | 20 December 2021 |
| **DOI** | [10.3390/electronics10243177](https://doi.org/10.3390/electronics10243177) |
| **Research objective** | Detect and localize PCB anomalies with an unsupervised student–teacher feature pyramid matching (STPM) framework trained on anomaly-free PCB images, reducing the need for large manually labelled defect datasets while retaining pixel-level localization and practical inference speed. |

The paper was received on 19 November 2021 and accepted on 15 December 2021. The authors are affiliated with Yuan Ze University, Zhen Ding Technology Holding Limited / Boardtek Electronics Corporation, Avary Holding (Shenzhen) Co., Ltd., and Brunel University London.

## 2. Problem Statement

PCB inspection is important because defects can compromise the reliability and safety of electronic products. The paper describes existing inspection practice as including automated visual inspection (AVI), automated optical inspection (AOI), manual inspection, and supervised deep-learning detectors. Traditional inspection systems may miss defects, while supervised approaches such as YOLO-family detectors require many defect examples and substantial human annotation effort.

The central difficulty identified by the authors is that real manufacturing anomalies are not known in advance. Their type, size, location, and shape can vary, making it difficult to collect representative defective samples and define a complete supervised classification problem. In contrast, normal/qualified PCB samples are comparatively available. The authors therefore frame PCB defect inspection as an unsupervised anomaly-detection problem: learn the feature distribution of normal PCB regions, then treat deviations from that learned normality as anomalies.

The paper distinguishes image-level anomaly detection from pixel-level anomaly detection. Image-level detection indicates whether an image is anomalous; pixel-level detection additionally aims to localize anomalous regions. The proposed STPM method targets both image-level anomaly scoring and pixel-level anomaly maps.

**Research problem addressed:** Can a student–teacher feature-matching framework learn normal PCB appearance from normal-only training images and identify previously unseen defects, including their locations, without requiring defect labels during training?

## 3. Dataset

### 3.1 Source and composition

The dataset was collected from a **single golden-sample PCB panel**. The paper states that the PCB had two sides, each with a resolution of **20,000 × 20,000 pixels**. The panel was divided into approximately 3,000 sections, each represented as a **250 × 250-pixel image**. The authors state that these sections covered almost every region of the PCB.

| Dataset property | Paper-reported information |
|---|---|
| Dataset name | No formal public dataset name is given; the paper describes an internally collected PCB dataset |
| Source | One golden-sample PCB panel |
| Panel dimensions | Each side: 20,000 × 20,000 pixels |
| Number of sides | Two |
| Number of extracted images | 3,000 |
| Section size at extraction | 250 × 250 pixels |
| Training content | 3,000 good / anomaly-free PCB images are described as the training set |
| Defect classes | No named defect taxonomy or per-defect class list is reported |
| Testing images | Approximately 215 images are reported for testing |
| Public availability | No public download link or dataset release is specified in the paper |

### 3.2 Classes and labels

The training data consist of normal/anomaly-free samples. During evaluation, the paper uses the binary terms **OK** and **NG**:

- **OK:** PCB predicted as OK and not damaged.
- **NG:** PCB predicted as damaged.

The confusion-matrix note defines true positives, true negatives, false positives, and false negatives in terms of OK/NG outcomes. The paper does **not** provide a named list of defect categories or report counts for individual physical defect types.

### 3.3 Splitting and evaluation protocol

The authors report **10-fold cross-validation**. The data are divided into ten equally distributed segments; nine segments are used for training and the remaining segment for testing. The procedure is repeated ten times, with reshuffling, so that a different segment is used for testing in each fold. The authors report two optimizer configurations, each evaluated over ten folds, amounting to 20 fold-level evaluations across the two experimental configurations.

The paper also states that approximately 215 images were used for testing. It does not clearly reconcile this count with the 3,000 extracted images and the ten-fold protocol, nor does it enumerate exact train/test image counts for each fold.

**Validation split:** A distinct validation set is not described.

**Independent external test set:** No separate external dataset or independent production-line test cohort is reported. The test results are presented through the cross-validation procedure.

### 3.4 Preprocessing

The source panel is sectioned into 250 × 250-pixel image crops. In the experiment description, images are also said to be reshaped to **256 × 256** to balance detection efficiency and accuracy.

The paper mentions a sliding-window mechanism during distillation: the image is divided into patches and the same patch is passed to the teacher and student. It does not provide enough detail to reproduce the crop generation and resizing pipeline fully. Specifically, it does not state the interpolation used for resizing inputs, colour normalization, augmentation policy, image encoding, or a detailed patch stride/overlap.

**Important distinction:** 250 × 250 is the reported extracted section size; 256 × 256 is the reported network-experiment input size after reshaping.

## 4. Methodology

### 4.1 Overview of the STPM framework

The method is called **Student–Teacher Feature Pyramid Matching (STPM)**. It is a feature-based knowledge-distillation approach used for unsupervised anomaly detection.

It contains two networks:

1. **Teacher network:** A ResNet18 pre-trained on ImageNet. Its parameters are fixed during the student training process.
2. **Student network:** A ResNet18 with the same architecture as the teacher, randomly initialized and trained to match the teacher's feature representations on normal PCB images.

The teacher provides reference feature representations of normal appearances. The student learns to reproduce those representations from anomaly-free PCB training images. At test time, a discrepancy between teacher and student features is treated as evidence of an anomaly.

### 4.2 Feature pyramid extraction and hierarchical matching

The framework extracts feature maps from multiple stages of ResNet18. The paper identifies the first three ResNet18 blocks as the feature-pyramid extractors:

- `conv2_x`
- `conv3_x`
- `conv4_x`

Earlier feature stages have higher spatial resolution and capture lower-level details such as colour, edges, and texture. Deeper stages have lower spatial resolution but encode more contextual information. The authors use features from multiple levels so that anomalies of different sizes can produce detectable discrepancies.

Figure 1 (page 4) shows the teacher and student processing paths, feature maps at multiple stages, bilinear upsampling, and the resulting anomaly map. The diagram illustrates the multi-level teacher/student matching process and the production of a spatial anomaly heatmap.

The paper describes dense correspondences between feature maps as a way to compare normal and anomalous regions without explicitly aligning images to a reference image. It states that the selected feature representations encode both fine-grained local information and global context.

### 4.3 Training objective

Let the anomaly-free training data be:

\[
D = \{I_1, I_2, \ldots, I_n\}.
\]

For input image `I_K`, the teacher and student produce feature maps at level `l`. The feature vectors at spatial location `(i,j)` are normalized using their `L2` norms. The level-specific matching loss is the squared `L2` distance between the normalized teacher and student feature vectors:

\[
\ell^l(I_K)_{ij}
= \frac{1}{2}
\left\|
\widehat{F_t^l(I_K)_{ij}} -
\widehat{F_s^l(I_K)_{ij}}
\right\|_2^2.
\]

The paper then averages the position-wise loss over the feature map to obtain a loss for level `l`. The total image loss is a weighted sum of the losses from the selected feature levels:

\[
\ell(I_K) = \sum_{l=1}^{L} \alpha_l\,\ell^l(I_K),
\qquad \alpha_l \geq 0.
\]

For all reported experiments, the authors set the feature-level weights to **`α_l = 1`**. A mini-batch is sampled from the normal training data, and the student is updated by minimizing the summed matching loss over the batch. The teacher remains fixed throughout training.

The authors describe the normalized feature distance as equivalent to a cosine-similarity-based comparison. The central training aim is to make the student reproduce the teacher's representations for normal PCB samples.

### 4.4 Test-time anomaly map generation

For a test image `J`, both the teacher and student generate feature maps at each selected level. The difference between normalized feature vectors yields a level-specific anomaly map `Ω^l(J)`.

Each level-specific anomaly map is upsampled to the input image resolution using **bilinear interpolation**. The final anomaly map is obtained by element-wise multiplication of the upsampled maps:

\[
\Omega(J) =
\prod_{l=1}^{L}
\operatorname{Upsample}\left(\Omega^l(J)\right).
\]

The pixel positions with larger scores indicate greater deviation from the learned normal feature distribution. The image-level anomaly score is given by the maximum value in the final map:

\[
\operatorname{AnomalyScore}(J) = \max(\Omega(J)).
\]

This produces both a per-image anomaly score and a pixel-level heatmap for localization.

### 4.5 Annotation process

The method is unsupervised during training: only anomaly-free images are used to learn normality, and defect labels are not needed to train the student. The paper emphasizes that this avoids the labour-intensive labelling step required by supervised defect detection.

However, the paper does not provide an annotation protocol for the test images, the identity/number of annotators, inter-annotator agreement, or the procedure used to create pixel-level ground-truth masks. Figure 1 includes a ground-truth illustration, and Figures 2–5 show examples of correct and incorrect detections, but the paper does not explain in detail how those ground-truth masks were produced.

### 4.6 Training and implementation procedure

The reported implementation and training details are:

| Component | Paper-reported configuration |
|---|---|
| Deep-learning framework | PyTorch |
| Hardware accelerator | NVIDIA TITAN-V GPU |
| Teacher | ImageNet-pre-trained ResNet18 |
| Student | Same ResNet18 architecture, randomly initialized |
| Feature extraction stages | `conv2_x`, `conv3_x`, `conv4_x` |
| Training images | 3,000 good/anomaly-free PCB images |
| Input size for experiments | 256 × 256 |
| Patch handling | Sliding-window division; matching patches sent to teacher and student |
| Batch size | 32 |
| Weight decay | `10^-4` |
| Feature weights | `α_l = 1` for each selected level |
| First optimizer experiment | SGD |
| SGD iterations | 500 iterations are reported in the initial description |
| SGD learning rate | Inconsistent reporting: 0.4 in one passage and 0.04 in the experiment description and tables |
| Second optimizer experiment | Adam |
| Adam learning rate | 0.001 |
| Teacher update | Teacher is held fixed; student is optimized |

**Reproducibility note on SGD:** The results narrative, Table 1 and the description preceding Table 2 identify the SGD experiment as learning rate **0.04**, while an earlier sentence in the experiment description says **0.4**. Table 2's heading also displays 0.4, despite the narrative immediately before it describing 0.04. The paper's discussion later refers to 0.04. This is an internal inconsistency in the source; this review preserves it rather than choosing one value as definitively correct.

The number of training epochs for the Adam experiment, Adam's other optimizer parameters, scheduler, random seed, initialization details beyond “randomly initialized,” and full implementation code are not specified in the paper.

## 5. Experimental Setup and Evaluation

### 5.1 Hardware and software

The experiments were implemented using **PyTorch** on an **NVIDIA TITAN-V GPU**. No CPU model, system RAM, CUDA version, PyTorch version, operating system, or detailed runtime environment is specified.

### 5.2 Evaluation metrics

The paper reports accuracy, misclassification rate, true positive rate (sensitivity), false positive rate, true negative rate, precision, prevalence, and standard deviation of accuracy.

The authors define accuracy as `(TP+TN)/Total` and misclassification as `(FP+FN)/Total`. The paper's notes explain the other reported rates in the context of defect/normal predictions.

The paper does not report AUROC, AUPRO, per-pixel intersection over union (IoU), Dice/F1 score, pixel-level average precision, or a formal localization metric.

### 5.3 SGD results

Table 2 reports fold-wise STPM results for the SGD configuration. Its heading states a learning rate of 0.4, whereas the experiment description and Table 1 identify the SGD learning rate as 0.04.

| Fold | Accuracy | Misclassification | TPR | FPR | TNR | Precision | Prevalence |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 94.41% | 0.05 | 0.95 | 0.08 | 0.92 | 0.95 | 0.65 |
| 2 | 93.39% | 0.06 | 0.97 | 0.12 | 0.88 | 0.93 | 0.65 |
| 3 | 93.95% | 0.06 | 0.94 | 0.06 | 0.93 | 0.96 | 0.65 |
| 4 | 95.34% | 0.04 | 0.97 | 0.09 | 0.90 | 0.95 | 0.65 |
| 5 | 94.41% | 0.05 | 0.97 | 0.10 | 0.89 | 0.94 | 0.65 |
| 6 | 94.88% | 0.05 | 0.93 | 0.02 | 0.97 | 0.98 | 0.65 |
| 7 | 95.34% | 0.04 | 0.95 | 0.04 | 0.96 | 0.97 | 0.65 |
| 8 | 95.81% | 0.04 | 0.96 | 0.05 | 0.94 | 0.97 | 0.65 |
| 9 | 94.41% | 0.05 | 0.97 | 0.12 | 0.88 | 0.93 | 0.65 |
| 10 | 94.41% | 0.05 | 0.98 | 0.13 | 0.86 | 0.93 | 0.65 |
| **Mean ± SD** | **94.63 ± 0.68%** | — | — | — | — | — | — |

The highest fold-wise SGD accuracy in Table 2 is 95.81% (fold 8). The discussion text identifies folds 4 and 7 as 95.34%, but does not mention fold 8's larger Table 2 value. This is a discrepancy between the narrative and tabulated fold results.

### 5.4 Adam results

Table 3 reports the Adam experiment with a learning rate of 0.001.

| Fold | Accuracy | Misclassification | TPR | FPR | TNR | Precision | Prevalence |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 97.20% | 0.02 | 0.99 | 0.06 | 0.93 | 0.96 | 0.65 |
| 2 | 97.20% | 0.02 | 0.98 | 0.05 | 0.94 | 0.97 | 0.65 |
| 3 | 96.27% | 0.03 | 0.97 | 0.06 | 0.93 | 0.96 | 0.65 |
| 4 | 97.67% | 0.02 | 0.98 | 0.04 | 0.96 | 0.97 | 0.65 |
| 5 | 98.15% | 0.01 | 0.99 | 0.04 | 0.96 | 0.97 | 0.65 |
| 6 | 97.67% | 0.02 | 0.97 | 0.02 | 0.97 | 0.98 | 0.65 |
| 7 | 97.20% | 0.02 | 0.99 | 0.06 | 0.93 | 0.96 | 0.65 |
| 8 | 98.13% | 0.01 | 0.98 | 0.02 | 0.97 | 0.98 | 0.65 |
| 9 | 97.67% | 0.02 | 0.97 | 0.01 | 0.98 | 0.99 | 0.65 |
| 10 | 97.20% | 0.02 | 0.99 | 0.06 | 0.93 | 0.96 | 0.65 |
| **Mean ± SD** | **97.43 ± 0.52%** | — | — | — | — | — | — |

The best fold-level accuracy is 98.15% (fold 5). The authors' discussion explicitly reports this value and the mean accuracy of 97.43% with standard deviation 0.52.

### 5.5 Confusion matrix and qualitative results

Table 1 presents OK/NG confusion-matrix counts for each of the ten cross-validation folds, for both SGD and Adam. Figures 2–5 show example true-positive, false-negative, true-negative, and false-positive cases. In these visual examples, heatmaps indicate the model's localized response, while the captions distinguish successful detection from missed defects and false alarms.

These figures demonstrate that the system can highlight localized regions, but also that it is not error-free: some actual defective regions are missed (false negatives), and some normal regions receive anomalous responses (false positives).

### 5.6 Runtime and memory comparison

Table 4 compares the authors' STPM method against YOLOv5-Large:

| Measure | YOLOv5-Large | STPM anomaly detection |
|---|---:|---:|
| Time (minutes) | 1,860 | 10 |
| Memory (MB) | 192 | 127 |

The table is labelled as a comparison of time and memory. The paper does not provide sufficient protocol details for this table to establish a fully controlled, hardware-matched benchmark: it does not specify the exact measurement definition, hardware for the YOLOv5-Large baseline, input throughput, or whether the configurations and data-processing procedures were identical. These values should therefore be reported as the authors' table values, not interpreted as a universally reproducible speedup.

The abstract separately claims inference speed of approximately **100 frames per second**. The paper does not provide a detailed latency distribution or an independently reproducible FPS benchmarking protocol in the experimental description.

### 5.7 Interpretation of the results

The Adam configuration reports a higher mean accuracy than the SGD configuration:

| Optimizer experiment | Mean accuracy | Accuracy SD |
|---|---:|---:|
| SGD (learning-rate reporting inconsistent: 0.4 / 0.04) | 94.63% | 0.68 |
| Adam (learning rate 0.001) | 97.43% | 0.52 |
| **Difference in reported mean** | **+2.80 percentage points** | — |

This comparison changes both optimizer and learning rate, so it does not isolate the causal effect of either change independently. The authors attribute the improvement to optimizer/hyperparameter tuning and state that lowering the learning rate helps reduce loss and improve accuracy.

**Training vs validation vs test:** The paper reports training on normal images and ten-fold testing. It does not report a separate validation set or a separate external independent test cohort. The fold-level test metrics must not be described as validation metrics.

## 6. Findings and Conclusions

The main reported findings are:

1. A ResNet18 student–teacher framework can learn normal PCB feature representations using only anomaly-free training images.
2. Matching multiple feature-pyramid levels allows the model to detect anomalies at different spatial scales.
3. The model produces pixel-level anomaly maps by comparing teacher and student features, upsampling the feature-level discrepancy maps with bilinear interpolation, and combining them through element-wise multiplication.
4. The Adam configuration (learning rate 0.001) achieved a reported mean accuracy of **97.43% ± 0.52** over ten cross-validations, with a highest fold accuracy of **98.15%**.
5. The SGD configuration reported mean accuracy of **94.63% ± 0.68**, subject to the paper's internal learning-rate inconsistency.
6. The study uses 3,000 normal PCB images, and the authors argue that the unsupervised setup reduces the burden of collecting and labelling defective samples.
7. The abstract reports approximately 100 FPS, while Table 4 reports 10 minutes and 127 MB for STPM against 1,860 minutes and 192 MB for YOLOv5-Large under an incompletely documented comparison.

The authors conclude that STPM is a promising unsupervised method for PCB anomaly detection and a step toward industrial use of deep learning in PCB inspection. They identify improving accuracy and inference as future work, mention possible use of meta-learning, and propose investigating other anomaly-detection approaches including SPADE, PaDiM, PatchCore, self-organizing maps, and deep belief networks.

## 7. Advantages

The paper addresses a practical industrial limitation: defective PCB examples may be rare, diverse, and expensive to label. By learning from normal-only images, STPM reduces dependence on labelled defect datasets and the associated annotation effort. Its student–teacher design is relatively straightforward, using a familiar ResNet18 backbone for both networks, with the teacher initialized from ImageNet and the student learning to match its representations. The feature-pyramid strategy combines high-resolution local information with deeper contextual information, which is appropriate for defects of different sizes. It produces both image-level anomaly scores and spatial heatmaps, giving more diagnostic information than a binary OK/NG decision alone. The paper reports a mean accuracy of 97.43% ± 0.52 for its Adam experiment and an abstract-level inference-speed claim of approximately 100 FPS. The small stated training-image count (3,000) and the avoidance of defect annotation make the approach an informative industrial anomaly-detection baseline.

## 8. Disadvantages and Limitations

**Limitations acknowledged by the authors:** The conclusion states that further work is required to improve accuracy and inference and to classify/detect several other kinds of defects. The authors propose investigating meta-learning and other anomaly-detection approaches, including SPADE, PaDiM, PatchCore, self-organizing maps, and deep belief networks. This indicates that the presented system is not positioned as a complete solution for all PCB defect types.

**Critical observations from this review:** The dataset is drawn from one golden-sample PCB panel, limiting evidence of generalization across different PCB designs, manufacturers, production lines, imaging conditions, and board revisions. No formal dataset name, public release, named defect taxonomy, per-defect image counts, or detailed image-level and pixel-level annotation procedure is provided. The paper does not report a separate validation set or an independent external test set. Although it shows localization heatmaps and ground-truth examples, it does not report standard pixel-level localization metrics such as IoU, Dice, AUROC, or AUPRO, so localization quality is not quantitatively established to the same degree as image-level accuracy. The SGD learning rate is inconsistent across the paper (0.4 in one description/table heading and 0.04 in the fold protocol and discussion), and the discussion's description of the highest SGD folds conflicts with Table 2's fold values. The training description gives 500 SGD iterations but does not provide a sufficiently complete training recipe for exact reproduction, particularly for Adam. The comparison with YOLOv5-Large lacks enough benchmark protocol detail to establish a fair, independently reproducible comparison. The test set's approximately 215-image count is not fully reconciled with the 3,000-image dataset and ten-fold split description. Finally, high accuracy on a single-panel dataset does not by itself demonstrate robustness to production-domain shifts or previously unseen board layouts.

## 9. Research Gaps

The following are potential research gaps supported by the study's scope and omissions. They are not claims that the authors explicitly tested or disproved these areas.

1. **Cross-board and cross-domain generalization:** The experiment uses one golden-sample PCB panel. Evaluation across multiple board designs, production batches, suppliers, imaging stations, and manufacturing lines is needed to establish wider applicability.
2. **Broader defect coverage:** The paper does not enumerate a comprehensive set of physical defect classes or provide per-defect performance. A systematic evaluation across defect morphologies, sizes, and locations remains open.
3. **Stronger quantitative localization evaluation:** Pixel-level anomaly maps are presented visually, but standard localization metrics are not reported. Future work could quantify localization with pixel AUROC, AUPRO, IoU, and Dice where suitable ground truth is available.
4. **Robustness to subtle and small defects:** Multi-scale feature matching is intended to detect various anomaly sizes, but the paper does not provide size-stratified results. Small, low-contrast, and visually ambiguous defects require dedicated evaluation.
5. **Reliable false-alarm and miss analysis:** The paper includes false-positive and false-negative examples, but does not provide a systematic error analysis by defect type, spatial location, or defect size.
6. **Benchmark reproducibility:** The SGD learning-rate discrepancy and insufficient details for the YOLOv5-Large comparison leave room for a fully documented, controlled benchmark with reproducible hardware, preprocessing, training budget, and runtime measures.
7. **Independent production validation:** The reported cross-validation is not a substitute for evaluation on an external dataset or a later production batch. Testing domain shift and temporal drift is still needed.
8. **Multi-model or multi-agent inspection:** The paper implements a single STPM anomaly-detection framework with a teacher and student network; it does not investigate a coordinated set of specialised agents. A framework that separates and coordinates distinct inspection responsibilities is outside the paper's scope and could be explored in future research.
9. **Defect interpretation and actionable diagnosis:** The anomaly map localizes deviations, but the paper does not describe a subsequent reasoning stage that explains a defect, assigns it a semantic defect category, checks consistency, or generates an operator-facing inspection report.
10. **Operational evaluation:** The paper claims high inference speed but does not fully document end-to-end throughput under production conditions, including image acquisition, board-level stitching, false-alarm review, and integration with existing AOI workflows.

## 10. Relevance to Our Project

**Project direction:** *A Multi-Agent Framework for Neural Network-Based Automated Anomaly Inspection in Printed Circuit Boards (PCBs).*

This paper is directly relevant as a PCB-specific reference for normal-only anomaly detection and pixel-level localization. It provides a concrete baseline and identifies design decisions that can be assessed within a broader multi-agent framework. The relevance below does not assume a final agent architecture.

### 10.1 What can be adopted or experimentally evaluated

- **Normal-only training:** The paper's use of anomaly-free PCB images is useful where labelled defects are scarce. A normal-only detector could be considered as one candidate inspection capability.
- **Teacher–student feature discrepancy:** The method of comparing pre-trained teacher features with student features trained on normal samples offers a clear anomaly-scoring mechanism.
- **Multi-scale feature representations:** The use of `conv2_x`, `conv3_x`, and `conv4_x` demonstrates how multiple feature levels can capture fine details and broader context. This can inform experiments on multi-scale inspection.
- **Pixel-level heatmaps:** The anomaly map provides spatial evidence that could be passed to another inspection or review component, rather than relying only on an OK/NG output.
- **Explicit image-level score:** The maximum anomaly-map value offers a simple image-level score that could be compared with thresholding or downstream decision strategies.
- **A lightweight CNN baseline:** ResNet18 gives the project a comparatively compact reference point against which more complex models can be evaluated.
- **Evaluation discipline:** The fold-wise metrics and confusion matrices provide a starting point, but the project's evaluation should add external testing and pixel-level localization metrics.

### 10.2 What should be improved or extended

- **Broaden the data:** Use multiple PCB designs and independent acquisition conditions rather than relying on a single panel. Keep board identities separated between training and test partitions where appropriate to reduce leakage from near-duplicate regions.
- **Make localization measurable:** In addition to image-level accuracy, report pixel AUROC/AUPRO and IoU/Dice where pixel masks are available. Include defect-size-specific performance and false-negative/false-positive analysis.
- **Evaluate semantic defect categorization separately:** STPM indicates anomalous regions but does not provide a named defect class taxonomy. The proposed project can investigate whether a separate analysis capability can map localized anomalies to interpretable defect categories, while clearly measuring classification separately from anomaly detection.
- **Add evidence-based review and verification:** An anomaly heatmap can be treated as evidence for subsequent checking, but any coordination or voting among specialised components should be evaluated for false-alarm reduction, missed-defect risk, and traceability.
- **Strengthen benchmarking:** Reconcile optimizer configurations, record all hyperparameters, and compare candidate methods using the same data partitions, hardware, input resolution, and timing protocol.
- **Assess production constraints:** Measure end-to-end throughput, memory, latency, and stability on realistic image sizes and acquisition workflows, not only model inference in isolation.

### 10.3 What should be avoided

- Do not claim general PCB-industry performance from results on a single golden-sample panel.
- Do not treat the reported 97.43% image-level accuracy as proof of pixel-level localization quality; the paper does not provide standard pixel-level metrics.
- Do not compare models using the paper's YOLOv5-Large time/memory figures without first resolving the undocumented benchmark conditions.
- Do not assume the teacher–student architecture alone explains or solves all defect types; the paper itself calls for further work on broader defect detection.
- Do not reproduce the SGD experiment without resolving the paper's 0.4 versus 0.04 learning-rate inconsistency.

### 10.4 Position within the literature survey

This work is most useful as a **PCB-specific unsupervised anomaly-detection baseline**. It is less relevant as evidence for multi-agent coordination, semantic defect classification, or a comprehensive industrial inspection pipeline, because those capabilities are not implemented in the paper. In the literature survey, it can support the motivation for reducing dependence on labelled defects and for producing localized anomaly evidence, while its dataset and evaluation limitations motivate more rigorous generalization and localization experiments in our project.

## 11. Overall Assessment

Adibhatla et al. present a relevant and technically understandable application of student–teacher feature matching to PCB anomaly detection. The combination of an ImageNet-pretrained ResNet18 teacher, a trainable student with the same architecture, multi-level feature-pyramid matching, and pixel-level anomaly-map construction makes the paper a useful baseline for normal-only visual inspection. The reported Adam result of 97.43% ± 0.52 mean accuracy is promising within the study's own evaluation.

The strength of the contribution is its direct treatment of a practical industrial problem: defects can be unpredictable and difficult to label, while normal samples are more readily available. Its multi-scale anomaly maps are also relevant to inspection systems that need to identify where a defect-like deviation occurs.

The evidence, however, is narrower than the headline accuracy might suggest. The dataset is based on one golden-sample PCB panel, the test-set description is not fully reconciled with the cross-validation account, standard pixel-level metrics are absent, and the comparison with YOLOv5-Large is insufficiently documented for a definitive efficiency claim. The internal SGD learning-rate inconsistency also needs to be retained when interpreting or reproducing the results.

**Overall, this paper is a strong domain-relevant reference for unsupervised PCB anomaly detection and feature-level localization, but not a complete benchmark for general-purpose PCB inspection.** For our literature survey, it offers a credible normal-only detection baseline and a useful source of research gaps around generalization, localization metrics, defect interpretation, and coordinated multi-component inspection.

---

## Source and Verification Notes

- **Primary source:** Adibhatla et al., *Electronics* 2021, 10, 3177, DOI: [10.3390/electronics10243177](https://doi.org/10.3390/electronics10243177).
- This review was prepared from the uploaded 15-page PDF, including the feature-pyramid framework diagram (Figure 1, page 4), confusion-matrix and metric tables (Tables 1–3, pages 7–8), qualitative true-positive/false-negative/true-negative/false-positive examples (Figures 2–5, pages 8–12), the YOLOv5-Large comparison (Table 4, page 12), and the discussion and conclusion (pages 12–13).
- Where the paper does not report a detail, this review states that it is not reported rather than supplying an assumed value.
- Critical observations and project-oriented recommendations are identified as analysis, not attributed to the authors.