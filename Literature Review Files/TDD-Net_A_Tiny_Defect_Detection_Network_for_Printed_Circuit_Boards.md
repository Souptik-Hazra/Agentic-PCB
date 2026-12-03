# TDD-Net: A Tiny Defect Detection Network for Printed Circuit Boards

## Detailed Literature Review

**Source reviewed:** Runwei Ding, Linhui Dai, Guangpeng Li, and Hong Liu, “TDD-net: a tiny defect detection network for printed circuit boards,” *CAAI Transactions on Intelligence Technology*, 2019, Vol. 4, Issue 2, pp. 110–116. DOI: [10.1049/trit.2019.0019](https://doi.org/10.1049/trit.2019.0019).

> **Source-grounding note:** This review is based on the complete seven-page PDF supplied for this task. Page references below refer to the printed article pages 110–116 (PDF pages 1–7). Statements labelled **Critical observation** or **Project implication** are analysis of what the paper reports, not claims made by its authors. Details absent from the paper are marked “not reported.”

## 1. Paper Details

| Field | Details |
|---|---|
| Title | *TDD-net: a tiny defect detection network for printed circuit boards* |
| Authors | Runwei Ding, Linhui Dai, Guangpeng Li, and Hong Liu |
| Publication | *CAAI Transactions on Intelligence Technology* |
| Year | 2019 |
| Volume / issue / pages | Vol. 4, Issue 2, pp. 110–116 |
| DOI | 10.1049/trit.2019.0019 |
| Received / revised / accepted | 19 March 2019 / 11 April 2019 / 16 April 2019 |
| Affiliations | Key Laboratory of Machine Perception, Peking University, Shenzhen Graduate School; Shenzhen Skyworth-RGB Electronic Co., Ltd. |
| Research objective | To develop a detector specialised for tiny PCB defects by adapting the Faster R-CNN paradigm with data-derived anchors, multi-scale feature fusion, and online hard example mining (OHEM). |

The authors identify PCB inspection as an important quality-control task and state that conventional inspection methods have difficulty coping with diverse PCB designs and defect appearances. The abstract reports **98.90% mAP** on the PCB defect dataset. (PDF pp. 1, 7; article pp. 110, 116.)

## 2. Problem Statement and Motivation

The paper addresses automatic localisation and classification of small defects on printed circuit boards. The authors describe three practical challenges:

1. **PCB design diversity:** commercially produced PCBs have different and complex wiring designs, making it difficult for one traditional inspection algorithm to generalise across board types.
2. **Defect diversity:** defect categories and their visual characteristics vary.
3. **Limited and imbalanced data:** acquiring many defective PCB samples is difficult in industrial settings, partly because circuit designs are confidential and image acquisition is expensive. This creates data scarcity and imbalance.

The authors explain that traditional image-processing approaches—including morphological processing, similarity measurement, and segmentation-based methods—can depend on alignment with a standard reference image and can be affected by low contrast, uneven brightness, irregular defect shapes, colour or reflectivity variation, surrounding variation, and fuzzy boundaries. They also note that existing automatic optical inspection systems can exhibit false detections and missed detections.

The core deep-learning issue motivating TDD-Net is that PCB defects occupy only a very small fraction of a full PCB image. In a conventional Faster R-CNN pipeline, large predefined anchors are poorly matched to these small regions. In addition, high-level backbone feature maps have low spatial resolution; small-defect information may disappear during successive convolution and down-sampling operations. ROI pooling over low-resolution maps can therefore provide weak features for tiny objects.

The study focuses on two technical questions: **(i)** how to design anchors appropriate for tiny PCB defects, and **(ii)** how to fuse feature maps from multiple backbone levels so that spatially detailed low-level information is retained alongside semantically strong high-level information. (PDF pp. 1–2; article pp. 110–111.)

## 3. Dataset

### 3.1 Original dataset

The authors use the PCB defect dataset hosted at `http://robotics.pkusz.edu.cn/resources/dataset/`. The original collection contains **693 defective PCB images** with corresponding annotation files. The paper reports an average image size of approximately **2,777 × 2,138 pixels** and six defect classes. One image may contain multiple defects. (PDF p. 5; article p. 114.)

| Defect class | Original images | Annotated defects |
|---|---:|---:|
| Missing hole | 115 | 497 |
| Mouse bite | 115 | 492 |
| Open circuit | 116 | 482 |
| Short | 116 | 491 |
| Spur | 115 | 488 |
| Spurious copper | 116 | 503 |
| **Total** | **693** | **2,953** |

### 3.2 Augmentation and cropped dataset

Before training, the authors apply six augmentation operations: Gaussian-noise addition, illumination change, image rotation, flipping, random cropping, and shifting. Images are then cropped into **600 × 600** sub-images. The paper reports a resulting augmented/cropped collection of **12,428 sub-images**, divided into **9,920 training images** and **2,508 testing images**. The class-wise totals in Table 2 are:

| Defect class | Cropped images | Defect instances |
|---|---:|---:|
| Missing hole | 1,832 | 3,612 |
| Mouse bite | 1,852 | 3,684 |
| Open circuit | 1,740 | 3,548 |
| Short | 1,732 | 3,508 |
| Spur | 1,752 | 3,636 |
| Spurious copper | 1,760 | 3,676 |
| **Total** | **10,668** | **21,664** |

**Important reporting inconsistency:** the paper states in the dataset narrative that the augmented/cropped sets contain 9,920 training and 2,508 testing images (12,428 in total), but Table 2 sums to **10,668 images**, not 12,428. The paper does not reconcile this discrepancy. In addition, Table 4 gives a test-set count of **2,134**, which agrees with neither the narrative test count (2,508) nor the class-wise table total (10,668). These values are reproduced as reported and should not be silently treated as equivalent.

### 3.3 Splitting, annotation, and preprocessing

- **Split:** training/testing only is reported; a separate validation set is not described.
- **Sub-image size:** 600 × 600 pixels.
- **Input scaling:** at model input, the shorter side is set to 600 pixels (the paper describes this in the experimental details). The paper does not explain in detail how this resizing instruction interacts with the earlier 600 × 600 crop generation.
- **Annotations:** corresponding annotation files and ground-truth bounding boxes are used. The paper does not report the annotation software, annotator count, annotation protocol, quality-control procedure, or inter-annotator agreement.
- **Augmentation box handling:** Gaussian-noise addition and illumination changes do not require bounding-box changes. Rotation, cropping, and shifting do. For random crops that truncate defects, the authors state that abnormal boxes are discarded using a threshold; the threshold value and exact rule are not reported.
- **Class balance:** original image counts are close across the six categories (115–116 each), while instance counts range from 482 to 503. The augmented image counts are also relatively close (1,732–1,852 per class). The paper does not provide a formal imbalance ratio or explain whether crops from one original PCB image can appear in both train and test partitions.

**Critical observation:** The article does not state whether the original PCB images were split before augmentation and crop generation, or whether crops were randomly split afterwards. Without this information, image-level independence between training and testing cannot be verified from the paper. This is a reporting limitation, not evidence that leakage definitely occurred. (PDF pp. 4–5; article pp. 113–114.)

## 4. Methodology

### 4.1 Overall detection framework

TDD-Net follows the **two-stage Faster R-CNN detection paradigm**. Its broad workflow is:

1. Read a PCB image and extract hierarchical features using an ImageNet-pretrained ResNet-101 backbone.
2. Construct multi-scale feature maps using a Feature Pyramid Network (FPN)-style top-down pathway and lateral feature connections.
3. Use region proposal machinery with anchors adapted to PCB defect bounding-box dimensions.
4. Pool region features and use the detection head to classify defect regions and refine their bounding boxes.
5. During training, use online hard example mining to select difficult RoIs; train the model end-to-end with the stated multi-task losses.
6. Apply non-maximum suppression to overlapping proposals/detections.

**Architecture illustration:** Figure 3 on PDF page 3 (article page 112) depicts ResNet-101 feature stages C1–C5, 1 × 1 lateral convolutions, 2× up-sampling in the top-down path, feature merging, and a detection head after ROI pooling. The diagram is useful for understanding that TDD-Net combines bottom-up feature extraction with top-down aggregation rather than relying only on the final backbone feature map.

### 4.2 Backbone and feature extraction

The backbone is **ResNet-101**, pre-trained on ImageNet and fine-tuned on the PCB defect dataset. The paper identifies the feature outputs from residual stages `conv2_x`, `conv3_x`, `conv4_x`, and `conv5_x` as `C2`, `C3`, `C4`, and `C5`, with strides of **4, 8, 16, and 32 pixels**, respectively, relative to the input image.

The paper describes high-resolution feature maps as structurally strong but semantically weaker, while lower-resolution, deeper maps are semantically stronger. Tiny-defect detection benefits from retaining the structural details in the higher-resolution maps.

### 4.3 Multi-scale feature fusion

The network uses an FPN architecture to combine low-resolution, semantically strong features with high-resolution, structurally strong features through a top-down pathway and lateral connections.

The stated fusion procedure is:

- Apply a **1 × 1 convolution** to the corresponding bottom-up feature map to reduce channel dimensions.
- Upsample the coarser top-down feature map by a factor of **2**, using nearest-neighbour up-sampling.
- Merge the upsampled map with the corresponding bottom-up map by element-wise addition (the article uses the word “concatenated” in one sentence but then explicitly describes element-wise addition).
- Apply a **3 × 3 convolution** to each merged map to generate the final feature map.

The resulting pyramid feature maps are denoted `P2`, `P3`, `P4`, and `P5`, corresponding to `C2`–`C5`. RoIs of different scales are assigned to pyramid levels using the FPN level-assignment expression in Equation (8), based on RoI width and height and a canonical scale of 224.

**Figure 5 (PDF page 4; article page 113)** visually contrasts a feature map taken only from the last ResNet level with the proposed multi-scale feature pyramid. The purpose is to show why the network supplements deep semantic features with shallower spatial structure.

### 4.4 Data-derived anchor design

The authors argue that standard Faster R-CNN anchors—three scales `{128², 256², 512²}` and three aspect ratios `{1:1, 2:1, 1:2}`—are too large or otherwise unsuitable for the tiny PCB defect regions.

They use **k-means clustering** on the PCB training-set ground-truth bounding boxes, with distance:

`d(box, centroid) = 1 − IoU(box, centroid)`.

The resulting anchor box-area scales are reported as `{15², 25², 40², 60², 80²}` pixels, and four aspect ratios are reported as `{2, 3, 4, 5}`. The article does not provide the number of k-means iterations, initialisation method, convergence criterion, or a more precise definition of how the listed area scales and aspect-ratio values are converted into anchor width-height pairs. Table 3 lists “2k” anchors for the compared models, but the article does not elaborate further on this table entry.

### 4.5 Data augmentation

Six augmentation methods are used: Gaussian noise, illumination changes, rotation, flipping, random crop, and shifting. For geometric transformations, the bounding boxes must be transformed accordingly. Figure 4 on PDF page 4 (article page 113) shows a missing-hole defect before cropping and an example of a crop that truncates the defect. The authors identify truncated defects as harmful to feature learning and discard abnormal bounding boxes using a threshold, but do not report the threshold or its precise implementation.

### 4.6 Online hard example mining (OHEM)

The article applies OHEM during training to improve the quality of RoI proposals. As described, the RoI network performs a forward pass over the feature map and RoIs; a hard-RoI module then uses RoI losses to select examples. The aim is to prioritise difficult examples instead of relying on manually selected heuristics and hyperparameters. The authors describe OHEM as being used in the whole training phase. Specific OHEM implementation settings (for example, the number of RoIs retained per batch or the exact hard-example selection rule) are not reported in the article.

### 4.7 Detection head and loss functions

The Faster R-CNN-style detector uses a region proposal network (RPN) followed by ROI pooling and fully connected detection layers. The detection head has sibling outputs for class scores and bounding-box regression. The paper refers to two fully connected layers (“2fc”) in its comparison table.

The total loss is described as a weighted sum of four terms:

- `rpn_loss_bbox`
- `rpn_loss_cls`
- `fast_rcnn_loss_bbox`
- `fast_rcnn_loss_cls`

Classification uses a log-loss expression for object versus non-object, and bounding-box regression uses **Smooth L1**. The authors also outline the usual Faster R-CNN anchor parameterisation for box centre, width, and height. The paper does not report the numerical weights applied to the four loss components.

### 4.8 Training procedure

The network is trained end-to-end, using stochastic gradient descent (SGD). The experimental section reports synchronised SGD and the following settings:

| Parameter | Reported setting |
|---|---|
| Backbone initialisation | ImageNet-pretrained ResNet-101 |
| Framework | TensorFlow Object Detection API |
| Input image scaling | Shorter side set to 600 pixels |
| GPU count used for the stated training run | 1 GPU |
| Images per GPU per mini-batch | 2 |
| RoIs per image | 512 |
| Learning rate | 0.001 |
| Training duration | 30,000 mini-batches |
| Momentum | 0.9 |
| Weight decay | 0.0001 |
| Reported training time | Approximately 7 hours |

The paper does not report the precise ResNet-101 checkpoint identifier, random seed, learning-rate schedule beyond the stated value, gradient clipping, mixed precision, software package versions beyond the environment below, or the validation-based model-selection procedure.

## 5. Experimental Setup and Evaluation

### 5.1 Hardware and software

| Component | Reported environment |
|---|---|
| GPU hardware stated for experiments | Computer with 4 NVIDIA GeForce GTX 1080 GPUs |
| GPU count stated for model training | 1 GPU |
| Python | 2.7.12 |
| CUDA | 8.0.44 |
| cuDNN | 5.1.10 |
| Detection implementation | TensorFlow Object Detection API |
| Training time | About 7 hours |

The article states that experiments were conducted on a computer containing four GTX 1080 GPUs, while its training-details paragraph says the model was trained on one GPU. These statements are compatible if the host had four GPUs but only one was used for the reported run; the paper does not explain the distinction further.

### 5.2 Evaluation metrics

The authors consider two tasks:

- **Defect-region localisation:** evaluated using intersection over union (IoU), with **0.5** used as the threshold for determining true positives.
- **Defect classification/detection:** evaluated using mean Average Precision (mAP), reported at IoU 0.5 (`mAP@0.5`).

The paper also presents a precision–recall curve (Figure 8, PDF page 6 / article page 115). It does not provide a separate numerical table of precision, recall, F1-score, per-class AP, or inference latency. The text calls the headline result “mean average and precision” once, but the abstract, comparison table, and conclusion consistently identify the headline metric as **mAP 98.90%**.

### 5.3 Comparison with baselines

Table 3 compares the proposed model with Faster R-CNN and FPN-based configurations on the PCB defect dataset:

| Model | Backbone | Anchors (as reported) | Feature input | Head | mAP@0.5 |
|---|---|---:|---|---|---:|
| Faster R-CNN | VGG-16 | 2k | Last layer | 2fc | 58.57% |
| Faster R-CNN | ResNet-101 | 2k | C5 | 2fc | 94.27% |
| FPN | ResNet-101 | 2k | `{Pk}` | 2fc | 92.23% |
| Faster R-CNN (fine-tuned) | ResNet-101 | 2k | C5 | 2fc | 96.44% |
| **TDD-Net (proposed)** | **ResNet-101** | **2k** | **`{Pk}`** | **2fc** | **98.90%** |

The reported comparison indicates that the proposed configuration obtains the highest mAP@0.5 among the listed methods. The table does not include confidence intervals, repeated-run averages, statistical significance tests, or a comparison of speed and computational cost.

### 5.4 Ablation study

Table 4 progressively adds the proposed components to the ResNet-101 Faster R-CNN baseline:

| Configuration | Test-set count (as printed) | mAP@0.5 | Increase over preceding row |
|---|---:|---:|---:|
| Original Faster R-CNN + ResNet-101 | 2,134 | 94.27% | — |
| + Reasonable anchors | 2,134 | 96.44% | +2.17 percentage points |
| + Multi-scale feature fusion | 2,134 | 98.02% | +1.58 percentage points |
| + OHEM | 2,134 | **98.90%** | +0.88 percentage points |

The gains above are percentage-point differences calculated from the reported mAP values. The ablation suggests that each added component improves the reported result, with the largest single increase occurring after reasonable-anchor design. The paper attributes the final improvement to the combination of anchors, multi-scale features, and OHEM.

**Test-set count discrepancy:** Table 4 specifies 2,134 test examples. This conflicts with the 2,508 test sub-images stated in the dataset narrative. The paper does not explain whether 2,134 is a filtered subset, a corrected count, or a typographical error. Therefore, the 2,134 value should be quoted specifically as the Table 4 value and not substituted for the dataset-section split without qualification.

### 5.5 Per-class evidence and qualitative results

Figure 8 (PDF page 6 / article page 115) shows a precision–recall curve with per-class AP labels. The plotted labels appear as:

| Class | AP shown in Figure 8 |
|---|---:|
| Open circuit | 0.9858 |
| Short | 0.9854 |
| Mouse bite | 0.9923 |
| Spurious copper | 0.9869 |
| Spur | 0.9897 |
| Missing hole | 0.9944 |

These values are transcribed from the plotted figure. The article does not provide them as a separate text table. Figure 9 (same page) presents qualitative detection examples, showing predicted defect boxes on PCB images. The paper does not give a systematic qualitative error analysis or examples of false positives and false negatives.

## 6. Findings and Conclusions

The paper reports that TDD-Net achieves **98.90% mAP@0.5** on its PCB defect benchmark and outperforms the listed Faster R-CNN and FPN comparison configurations. The authors highlight three design contributions:

1. **Reasonable anchors:** k-means clustering on PCB training bounding boxes produces anchors better suited to tiny defect regions, improving localisation/detection performance.
2. **Multi-scale feature fusion:** the feature pyramid combines spatially detailed low-level features with semantically strong higher-level features, helping preserve small-defect information.
3. **OHEM:** hard RoIs are selected during training to improve proposal quality and use training examples more effectively.

The ablation study reports increases from 94.27% for the original ResNet-101 Faster R-CNN baseline to 96.44% after anchor adaptation, 98.02% after adding feature fusion, and 98.90% after adding OHEM.

The authors characterise TDD-Net as a clean and simple network for PCB quality control and state that it can potentially be extended to fabric and aluminium defect detection. Their proposed future directions are: (i) exploring zero-shot learning because the training dataset is small; (ii) optimising the network and post-processing methods; and (iii) extending the method to more PCB defect types. (PDF p. 7; article p. 116.)

## 7. Advantages

TDD-Net directly addresses the small spatial extent of PCB defects rather than applying an unmodified general-purpose detector: it derives anchor dimensions from PCB-specific bounding boxes, combines high-resolution structural information with deeper semantic features through a feature pyramid, and uses OHEM to focus training on difficult RoIs. The approach retains the familiar two-stage Faster R-CNN framework, uses an ImageNet-pretrained ResNet-101 backbone, and is evaluated with both localisation-oriented IoU and detection-oriented mAP. The ablation study provides component-wise evidence that each of the three additions contributes to the reported mAP improvement, culminating in 98.90% mAP@0.5 on the authors’ benchmark. The paper also documents its six defect classes, original image counts, augmentation operations, and principal training settings, making it a useful technical reference for supervised small-defect localisation.

## 8. Disadvantages and Limitations

**Author-acknowledged limitations:** the authors explicitly recognise that PCB defect training data are limited and that the dataset is small; they identify zero-shot learning, network and post-processing optimisation, and extension to additional PCB defect types as future work. **Critical observations based on the paper:** evaluation is reported on a single dataset of 693 original defective images and six known classes, so generalisation to other factories, camera conditions, PCB designs, unseen defect types, or production lines is not established. The paper does not report a separate validation set, independent external test set, repeated runs, confidence intervals, statistical tests, inference speed, memory use, model size, or deployment performance. The split protocol is insufficiently described to verify whether crops from the same original PCB were kept within one partition. Its dataset counts are internally inconsistent: the stated train/test split totals 12,428 crops, Table 2 totals 10,668 images, and Table 4 reports 2,134 test examples. Annotation procedures and the crop-truncation threshold are not specified. The study is a supervised object-detection approach requiring labelled bounding boxes; it does not demonstrate unsupervised discovery of unknown anomalies, explainability, process-level defect reasoning, multi-agent coordination, or decision-support behaviour. The paper also does not quantify the speed or compute trade-off introduced by ResNet-101, the FPN, and OHEM, despite discussing industrial inspection motivation.

## 9. Research Gaps Supported by the Paper

The following gaps are either explicitly identified by the authors or arise directly from limitations in the experimental evidence they provide:

1. **Small labelled dataset and limited learning from scarce examples — author-identified.** The authors identify the small training set as a challenge and propose exploring zero-shot learning. Further investigation could examine few-shot, semi-supervised, or transfer-learning strategies, while clearly distinguishing these from the paper’s supervised setup.
2. **Limited defect-category coverage — author-identified.** Only six common classes are included. The authors propose extending the method to more PCB defect types. A broader evaluation should test additional defect morphologies and report performance for rare or previously unseen categories.
3. **Network and post-processing optimisation — author-identified.** The authors list optimisation of the network and post-processing methods as future work. The paper does not quantify inference time, throughput, memory footprint, or model size, leaving the deployment trade-off unresolved.
4. **Cross-board and cross-environment generalisation — evidence limitation.** The motivation discusses diverse PCB designs and industrial imaging conditions, but the experiments report one dataset. Generalisation across different PCB layouts, acquisition systems, illumination conditions, and production environments remains unverified.
5. **Robust evaluation protocol and split traceability — critical observation.** The article does not explain the image-level split procedure, and the dataset counts conflict across the narrative and tables. A reproducible study should split original boards before augmentation, document the split manifest, and resolve crop-level counts.
6. **Unknown or anomalous defect discovery — scope gap.** The method detects six labelled categories. The paper’s proposed zero-shot direction indicates the limited-data problem, but it does not evaluate open-set recognition or unsupervised anomaly detection. The ability to flag defects outside the six trained categories remains untested.
7. **Operational confidence and error analysis — evidence limitation.** No systematic false-positive/false-negative breakdown, uncertainty calibration, defect severity analysis, or human-review mechanism is reported. Such evaluation would be relevant before factory deployment.
8. **System-level orchestration and explainable inspection — project-level opportunity, not a paper claim.** TDD-Net is a single detector and does not study specialised agents, task routing, evidence aggregation, or inspection workflow coordination. A multi-component inspection system could investigate whether independent specialised functions improve robustness, traceability, or decision quality; this would require its own controlled evaluation.

## 10. Relevance to Our Project: Multi-Agent PCB Inspection Framework

The paper is relevant as a **supervised tiny-defect detection baseline and methodological reference**, not as evidence for a multi-agent architecture. Its contributions can inform candidate components without requiring the proposed project to adopt the same detector or commit to a fixed architecture.

### What can be adopted or investigated

- **Small-defect-aware localisation:** the paper demonstrates the importance of adapting detection to the scale of PCB defects. Anchor design or another scale-aware localisation strategy could be considered if the selected detector uses region proposals.
- **Multi-scale representation:** preserving fine spatial detail while incorporating deeper semantic context is a useful design principle for PCB inspection. The paper’s FPN-style fusion is one concrete implementation that could be evaluated as a baseline.
- **Hard-example-focused training:** OHEM offers a candidate strategy for addressing difficult regions and imperfectly represented examples in a labelled training set.
- **Augmentation with geometry-consistent labels:** the listed noise, illumination, rotation, flipping, crop, and shift transformations can inform a controlled augmentation study, provided bounding boxes or masks are transformed correctly and truncated defects are handled explicitly.
- **Ablation-driven evaluation:** the paper’s staged comparison of anchor adaptation, feature fusion, and OHEM is a useful experimental pattern. Any new framework should isolate the value of each component rather than attributing all performance changes to the overall system.
- **Metrics and baseline reporting:** mAP@0.5 and IoU-based localisation can be included for comparison with this paper. Additional metrics should be selected for the project’s task and dataset, and reported separately rather than compared as though they were identical.

### What should be improved or independently validated

- **Dataset integrity:** resolve split and count inconsistencies; keep source PCB images or boards disjoint across training, validation, and test partitions before generating crops or augmented variants.
- **Generalisation:** evaluate on additional PCB sources or acquisition conditions and, where possible, hold out entire board designs or production batches.
- **Rare and unknown defects:** test long-tail categories and the detection of anomalies outside the known training classes, particularly if the proposed framework is intended to support anomaly inspection rather than only six-class detection.
- **Operational performance:** measure throughput, latency, memory, model size, and false-alarm behaviour on representative hardware.
- **Decision traceability:** preserve model outputs, localisation evidence, confidence, and reasons for escalation so that any system-level decision can be audited.

### Possible roles in a not-yet-final architecture

TDD-Net could be used as a reference implementation or candidate specialist for **known-class tiny-defect localisation and classification**. Other specialised components in a future framework might independently address image-quality checks, unknown-anomaly screening, evidence verification, or report generation. These are project design possibilities, not components present in TDD-Net. Their inclusion should depend on project experiments and the actual dataset, not be assumed from this article.

## 11. Overall Assessment

TDD-Net is a focused and technically useful 2019 study of small, labelled PCB defect detection. Its main research value is the combination of PCB-specific anchor clustering, FPN-style multi-scale feature fusion, and OHEM within a Faster R-CNN pipeline. The reported 98.90% mAP@0.5 and the progressive ablation results provide evidence that these changes improved performance on the dataset used by the authors.

As a research reference, the paper is particularly useful for understanding why tiny PCB defects challenge conventional region-based detectors and for identifying practical design choices for supervised defect localisation. Its empirical claims should, however, be interpreted within the limits of one small dataset and the reported protocol. In particular, the absence of a validation-set description, unclear original-image split procedure, lack of external testing and runtime measurements, and inconsistent dataset counts weaken reproducibility and confidence about production generalisation.

For the proposed multi-agent PCB research direction, the paper can support the detector/baseline part of the literature survey and motivate experiments on scale-aware localisation and multi-scale features. It does **not** establish the need for, or effectiveness of, multi-agent orchestration; that contribution would need to be defined and measured separately. Overall, TDD-Net is a strong foundational reference for supervised tiny-defect detection, but not a complete solution to open-set, cross-domain, or system-level PCB anomaly inspection.

---

## Source Page Guide

| Article page | PDF page | Material used in this review |
|---:|---:|---|
| 110 | 1 | Bibliographic details, abstract, motivation, defect categories, challenges |
| 111 | 2 | Related work and limitations of referential/non-referential approaches; Faster R-CNN motivation |
| 112 | 3 | Faster R-CNN overview, TDD-Net architecture diagram, three principal changes |
| 113 | 4 | Anchor design, augmentation, crop-truncation figure, multi-scale feature fusion, OHEM |
| 114 | 5 | Losses, dataset tables, evaluation metrics, hardware/software, training details, comparison table |
| 115 | 6 | Precision–recall plot, qualitative detections, ablation table and discussion |
| 116 | 7 | Conclusion, explicit future work, acknowledgement, references |

## Reference

Ding, R., Dai, L., Li, G., and Liu, H. (2019). “TDD-net: a tiny defect detection network for printed circuit boards.” *CAAI Transactions on Intelligence Technology*, 4(2), 110–116. https://doi.org/10.1049/trit.2019.0019.
