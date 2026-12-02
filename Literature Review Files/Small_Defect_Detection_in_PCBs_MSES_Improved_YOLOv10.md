# Small Defect Detection in Printed Circuit Boards Based on the Multiscale Edge Strengthening and an Improved YOLOv10

## Detailed Literature Review

> **Source:** Weixun Chen, Xuneng Ke, and Siming Meng, *Scientific Reports* (2025), 15:36445. DOI: [10.1038/s41598-025-20387-x](https://doi.org/10.1038/s41598-025-20387-x).  
> **Review basis:** The complete 15-page article supplied for this review, including its figures, tables, equations, and conclusion. The review distinguishes information stated in the article from critical interpretation. It is written in English.

---

## 1. Paper Details

| Item | Details |
|---|---|
| Title | **Small defect detection in printed circuit boards based on the multiscale edge strengthening and an improved YOLOv10** |
| Authors | Weixun Chen, Xuneng Ke, and Siming Meng |
| Publication year | 2025 |
| Journal | *Scientific Reports* |
| Volume / article number | Volume 15, Article 36445 |
| DOI | [https://doi.org/10.1038/s41598-025-20387-x](https://doi.org/10.1038/s41598-025-20387-x) |
| Received / accepted | 21 April 2025 / 15 September 2025 |
| Published online | 17 October 2025 |
| Institution | The College of Artificial Intelligence, Guangzhou Railway Polytechnic, Guangzhou, China |
| Baseline | YOLOv10n |
| Proposed method | YOLO MSES-SPDConv, referred to as **MS-YOLO** |
| Research objective | To improve the detection of small PCB surface defects in low-resolution and visually complex images while balancing detection accuracy, inference speed, and model size. |

### Research objective

The paper proposes MS-YOLO, an improved YOLOv10n-based, single-stage object detector for minor PCB surface defects. Its central aim is to better preserve fine-grained and edge information, reduce false and missed detections of small defects, and retain a compact model suitable for efficient deployment. The proposed changes combine a Multiscale Edge Strengthening (MSES) module, an Improved Spatial Pyramid Decomposition Convolution (SPDConv) module, LAMP-based pruning, and a dual-distillation strategy.

---

## 2. Problem Statement

PCB manufacturing increasingly involves miniaturized and high-density electronic circuits. Small defects can impair circuit-board performance, reliability, product yield, and, in severe cases, cause board failure. The paper identifies defects such as missing holes, mouse bites, open circuits, short circuits, burrs, and spurious copper. Defects may occur on the substrate, copper surface, traces, and vias.

The paper explains that conventional inspection approaches have shortcomings:

- **Manual inspection** is vulnerable to visual fatigue and can have low efficiency and high error rates.
- **Functional testing** can be expensive and time-consuming and may not identify a wide variety of defects quickly.
- **In-line testing** has a restricted detection range and is primarily limited to electrical functional defects.
- **Traditional image processing** relies on local visual information such as texture, edges, and contrast. Feature methods such as SIFT and SURF can be less effective in complex backgrounds.
- **Conventional machine-learning approaches**, including SVM, decision trees, and random forests, depend on feature extraction and may struggle with foreground-background separation and small targets.
- **Two-stage detectors** such as Faster R-CNN, DetectoRS, and Mask R-CNN may provide high precision but have more complex training, slower inference, and larger model sizes.
- **Existing one-stage detectors** can still struggle with small targets, complex PCB backgrounds, and the accuracy-efficiency trade-off.

The authors summarize three key challenges in PCB inspection:

1. Tiny defects are difficult to identify, leading to missed detections.
2. Defect appearance can resemble the background, resulting in false detections.
3. Large model sizes can make deployment on edge devices impractical.

The work therefore focuses on small-target detection under complex background interference, while attempting to retain real-time performance and lightweight deployment.

---

## 3. Dataset

### 3.1 PKU-Market-PCB

The main dataset is **PKU-Market-PCB**, publicly released by Peking University. The article describes it as a synthetically generated PCB defect image dataset.

| Property | Information reported in the paper |
|---|---|
| Dataset | PKU-Market-PCB |
| Source | Peking University |
| Original image count | 1,386 |
| Normally placed images | 693 |
| Randomly rotated images | 693 |
| Average image dimensions | 2777 × 2138 pixels |
| Defect categories | Six |
| Defect types | Missing hole, short, mouse bite, open circuit, spur, spurious copper |
| Defects per image | The paper states that each defect image contains only one defect category |
| Augmented image count | 4,158 |
| Training split | 2,910 images |
| Validation split | 416 images |
| Testing split | 832 images |
| Split ratio | 7:1:2 |
| Split method | Random split, based on the six defect categories |

The six classes are illustrated in Figure 8 (page 8). Figure 9 (page 9) shows the category-wise image and bounding-box distribution after augmentation. The paper's description reports an equal number of original normally placed and rotated images; it does not provide a tabulated per-class image-count list in the article text.

#### Data augmentation

The authors expand the 1,386-image dataset to 4,158 images using:

- Gaussian blur;
- random scaling;
- cropping;
- random brightness adjustment;
- salt-and-pepper noise; and
- random rotation.

The article does not fully specify every augmentation probability, parameter range, or whether augmentation was applied exclusively after the train/validation/test split. That ordering is important for reproducing the experiment and for ruling out augmented-image leakage between data splits; it should not be assumed from the paper.

### 3.2 DeepPCB

The paper also evaluates the model on **DeepPCB**, a publicly available dataset released by the Institute of Image Processing and Pattern Recognition at Shanghai Jiao Tong University.

| Property | Information reported in the paper |
|---|---|
| Dataset | DeepPCB |
| Source | Institute of Image Processing and Pattern Recognition, Shanghai Jiao Tong University |
| Defect images | 1,500 |
| Defect categories | Six |
| Categories as written in the article | Open, short, mousebite, spur, copper, pin-hole |
| Approximate defects per image | 3 to 12 |
| Defect generation | Artificially synthesized defects are included |
| Preprocessing noted | Binarization to reduce the influence of lighting and background variations |
| Train/validation/test counts | Not reported in the main article |
| DeepPCB augmentation details | Not reported in the main article |

Figure 10 (page 9) illustrates the DeepPCB defect categories. The paper reports that additional hyperparameter settings and DeepPCB ablation details are in Supplementary Material S1. Those supplementary details were not part of the supplied 15-page article and are therefore not inferred here.

### 3.3 Dataset interpretation

The PKU-Market-PCB experiment uses a relatively small original image set and expands it through augmentation. DeepPCB supplies a second benchmark with multiple defects per image, whereas the PKU-Market-PCB description says each defect image contains one defect category. The second dataset experiment is useful evidence beyond the primary benchmark, but the main article does not give the DeepPCB split protocol or per-class breakdown needed to reproduce it fully.

---

## 4. Methodology

### 4.1 Baseline network: YOLOv10n

The study selects **YOLOv10n** as its baseline because the authors prioritize efficient deployment and real-time PCB inspection. The network is described in three main parts:

1. **Backbone:** extracts image features.
2. **Neck:** fuses feature layers.
3. **Head:** produces classification and localization predictions.

The authors modify the YOLOv10n architecture by replacing C2f modules with MSES modules, incorporating Improved SPDConv in the neck, and applying pruning and knowledge distillation. Figure 2 (page 4) presents the MS-YOLO architecture.

### 4.2 Multiscale Edge Strengthening (MSES)

The paper introduces **MSES** to improve multiscale edge-detail extraction and the representation of complex PCB features. It consists of two components:

- **SPA (Single-Pass Aggregation)**
- **MCEE (Multi-Channel Edge Enhancement)**

#### SPA: three-path cascaded architecture

The input PCB feature map is processed through three paths:

1. **First path:** uses RepConv for initial feature extraction and channel adjustment. RepConv combines convolution and identity mapping.
2. **Second path:** uses stacked MCEE modules.
3. **Third path:** also uses stacked MCEE modules.

The latter paths use residual connections to improve cross-channel interaction and reuse features across levels. The outputs are integrated at the end through a single-pass feature aggregation operation. Channel shuffle is used to rearrange channels and encourage cross-feature interaction. The output retains the same spatial size as the input while enriching multiscale feature representations.

Figure 3 (page 4) illustrates the MSES and SPA structure.

#### MCEE: Multi-Channel Edge Enhancement

MCEE is designed to enhance high-frequency edge information while limiting inference cost. The article describes distinct training and inference structures.

**Training stage**

- The feature channels are split into two branches using channel shuffling.
- The edge-processing branch uses two 3 × 3 convolutions and an EdgeEnhancer module.
- EdgeEnhancer processes features at multiple scales.
- Average-pooled features are subtracted from the original features through residual computation to suppress low-frequency background components and enhance high-frequency edge features.
- Cross-scale edge features are aggregated by channel concatenation.

**Inference stage**

Structural reparameterization converts the EdgeEnhancer module and two 3 × 3 convolutions into a single 3 × 3 RepConv. This changes the multi-branch training structure into a simpler single-branch inference structure, reducing computational complexity and memory consumption while seeking to preserve the feature representation learned during training.

Figure 4 (page 5) contrasts the training and inference structures.

### 4.3 Improved Spatial Pyramid Decomposition Convolution (Improved SPDConv)

The Improved SPDConv module is introduced to preserve fine-grained information during downsampling and improve small-target feature extraction.

The paper changes the original SPDConv design in two ways:

1. The input feature map is divided into **two equal parts rather than four**.
2. The original **1 × 1 convolution is replaced by a 3 × 3 convolution** for dimensionality reduction and feature connection.

The described processing is:

1. The spatial partitioning operation produces two sub-feature maps, each with dimensions (H/2 	imes W/2 	imes C).
2. The two sub-feature maps are concatenated along the channel dimension, producing (H/2 	imes W/2 	imes 2C).
3. A 3 × 3 convolution reduces the channel dimension and connects the feature information.
4. The resulting feature map has dimensions (H/2 	imes W/2 	imes C).

The authors state that the method better preserves feature-map information than conventional convolutional downsampling and improves small-scale feature extraction. In the network, the backbone convolutional layers are retained, while a downsampling convolutional module is used in the neck. The paper reports a 0.9 percentage-point improvement in mAP@0.5–0.95 when this module is introduced after MSES.

Figure 6 (page 6) depicts the SPDConv operation. The article's architecture text refers to the neck, while one later conclusion passage uses different wording for the module's placement; the architecture description and Figure 2 identify it as a neck modification.

### 4.4 LAMP pruning

The authors apply **Layer-Adaptive Magnitude-based Pruning (LAMP)** to reduce model complexity after introducing the architectural improvements.

The paper describes globally removing the lowest-scoring connections until a desired sparsity is reached. It further reports sparse training to recover performance after pruning. The ablation experiment identifies the pruning ratio as **1.4**.

The paper does not provide a complete layer-by-layer sparsity schedule or all implementation details in the main article. The effect reported in Table 3 is a reduction in computation, parameter count, and weight size relative to the unpruned Model 3, at the cost of a reduction in mAP@0.5–0.95.

### 4.5 Dual-distillation strategy

To recover accuracy lost after pruning, the authors propose a dual-distillation strategy based on **BCKD (Bidirectional Channel Knowledge Distillation)**.

- The unpruned improved model (Model 3) acts as the **teacher**.
- The pruned model (Model 4) acts as the **student**.
- The teacher provides output probability distributions to guide the student.
- The strategy contains **one-to-one** and **one-to-many** distillation paths.
- Distillation considers both classification and localization.

#### Classification distillation

The paper uses cross-entropy-based distillation losses. In the one-to-one path, the student prediction is compared with the corresponding teacher prediction. The authors introduce an importance weighting based on the difference between teacher and student probability values, described as a focal-style weighting approach.

In the one-to-many path, the student is supervised by multiple teacher output layers. Their probability values are averaged, and a factor of **0.5** is applied to this path so that its supervision does not interfere excessively with the one-to-one path.

#### Localization distillation

The localization target is based on the Intersection over Union (IoU) between teacher and student predicted bounding boxes. The boxes are decoded from the corresponding predictions and anchor positions. The localization distillation loss penalizes the difference through (1 - IoU), weighted by the importance weights described in the paper.

#### Combined distillation objective

The final distillation loss combines classification and localization components:

[
L_{mathrm{dis}}^{mathrm{total}}(x)
= alpha_1 L_{mathrm{dis}}^{mathrm{cls}}(x)
+ alpha_2 L_{mathrm{dis}}^{mathrm{loc}}(x)
]

The article provides this expression but does not state numerical values for (alpha_1) and (alpha_2) in the main text.

Figure 7 (page 8) shows the teacher-student dual-distillation arrangement, including classification and localization outputs and the one-to-one and one-to-many paths.

### 4.6 End-to-end workflow

Figure 1 (page 3) summarizes the workflow into four broad stages:

1. **Data processing:** PCB images are prepared and augmented.
2. **Model building:** the YOLOv10n-based network is modified using MSES and Improved SPDConv.
3. **Pruning:** LAMP pruning is applied to reduce model complexity.
4. **Distillation:** a teacher detector supervises a pruned student detector through the dual-distillation strategy.

The final model is referred to as MS-YOLO.

### 4.7 Annotation process

The software table identifies **LabelImg 1.8.6** as the labelling software. However, the main article does not explain the annotation protocol in detail. It does not state:

- who performed the annotations;
- whether annotations were manually created or obtained from the dataset release;
- the exact bounding-box guidelines;
- whether annotation quality was independently checked;
- inter-annotator agreement; or
- how annotation disagreements were resolved.

Accordingly, LabelImg is the only explicitly reported annotation-related detail; a more elaborate annotation procedure cannot be attributed to this study.

---

## 5. Experimental Setup and Evaluation

### 5.1 Hardware and software

| Component | Reported configuration |
|---|---|
| CPU | Intel Core i9-13900HX |
| GPU | NVIDIA GeForce RTX 4070 |
| GPU memory | 32 GB, as stated by the article |
| Operating system | 64-bit Windows 11 |
| Programming language | Python 3.8 |
| Labelling software | LabelImg 1.8.6 |
| PyTorch | 2.1.0 + cu118 |
| Torchvision | 0.16.0 + cu118 |
| CUDA | Version 11.7 |

The article reports the GPU memory as 32 GB. This value is reproduced as published and has not been independently corrected.

### 5.2 Training configuration

| Parameter | Value |
|---|---:|
| Initial learning rate | 0.01 |
| Optimizer | SGD |
| Momentum | 0.937 |
| Weight decay | 0.0005 |
| Batch size | 32 |
| Epochs | 300 |

The main article does not report all potentially relevant training details, such as the complete learning-rate schedule, random seeds, image input resolution, optimizer parameter groups, confidence threshold, NMS settings, or the precise hardware/software conditions used for FPS measurement.

### 5.3 Evaluation metrics

The paper uses:

- **Precision:** (TP/(TP+FP)), the proportion of predicted positives that are correct.
- **Recall:** (TP/(TP+FN)), the proportion of actual positives that are detected.
- **Average Precision (AP):** area under the precision-recall curve.
- **Mean Average Precision (mAP):** mean of class-wise AP values.
- **mAP@0.5:** mAP at an IoU threshold of 0.5.
- **mAP@0.5–0.95:** mAP evaluated across IoU thresholds from 0.5 to 0.95.
- **GFLOPs:** computational cost.
- **Parameters:** number of model parameters.
- **Weight/Model size:** reported model-weight size.
- **FPS:** inference frames per second.

### 5.4 Ablation study on PKU-Market-PCB

The ablation study progressively introduces MSES, Improved SPDConv, pruning, and distillation.

| Model | MSES | Improved SPDConv | Pruning | Distillation | GFLOPs | Params (M) | Weight (MB) | mAP@0.5 (%) | mAP@0.5–0.95 (%) |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| Model 1 | — | — | — | — | 6.5 | 2.2 | 5.6 | 98.7 | 77.4 |
| Model 2 | ✓ | — | — | — | 18.2 | 4.7 | 11.1 | 98.9 | 78.3 |
| Model 3 | ✓ | ✓ | — | — | 18.4 | 4.8 | 11.0 | 98.9 | 79.2 |
| Model 4 | ✓ | ✓ | ✓ | — | 13.2 | 2.8 | 6.6 | 98.7 | 78.4 |
| Model 5 | ✓ | ✓ | ✓ | ✓ | 13.2 | 2.8 | 6.6 | 98.7 | 79.5 |

**Interpretation reported by the authors**

- Adding MSES increases mAP@0.5–0.95 from 77.4% to 78.3%, while increasing computation by 11.7 GFLOPs and parameters by 2.5 million.
- Adding Improved SPDConv further improves mAP@0.5–0.95 by 0.9 percentage points, reaching 79.2%, with further increases in model complexity.
- Pruning reduces GFLOPs, parameters, and weight size relative to Model 3, but reduces mAP@0.5–0.95 from 79.2% to 78.4%.
- Distillation recovers and improves the mAP@0.5–0.95 result to 79.5%, while retaining the Model 4 reported resource figures.

**Important reading of Table 3:** Model 5's 79.5% mAP@0.5–0.95 is the best ablation result. Its mAP@0.5 remains 98.7%. The article's prose sometimes describes the effects in percentage terms; the table values above are reproduced directly.

### 5.5 Comparison on PKU-Market-PCB

All models in the comparison were trained on the same dataset, according to the paper.

| Model | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5–0.95 (%) | Params (M) | FPS |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv5n | 97.8 | 96.1 | 97.7 | 57.5 | 3.8 | 181 |
| YOLOv8n | 90.4 | 87.8 | 97.9 | 70.3 | 6.1 | 155 |
| YOLOv9t | 98.7 | 96.1 | 98.2 | 74.2 | 4.5 | 162 |
| YOLOv10n | 90.8 | 95.9 | 98.7 | 76.9 | 5.6 | 176 |
| YOLOv11n | 98.1 | 95.3 | 97.3 | 69.2 | 5.3 | 165 |
| GCC-YOLO | 99.0 | 97.3 | 98.2 | 69.8 | 14.8 | 90 |
| **MS-YOLO** | **98.8** | **97.5** | **98.9** | **79.5** | **4.7** | **164** |

MS-YOLO achieves the highest mAP@0.5 and mAP@0.5–0.95 among the listed models. It does not have the highest precision, highest recall, or highest FPS in this table: GCC-YOLO has the highest precision (99.0%) and recall (97.3%), while YOLOv5n has the highest reported FPS (181). MS-YOLO's reported strength is its combination of high mAP, 4.7 M parameters, and 164 FPS.

Figure 11 (page 12) presents qualitative detection comparisons over six defect types. The accompanying text reports that GCC-YOLO produced six false positives and one false negative in the illustrated comparison. YOLOv5, YOLOv8, and YOLOv11 each missed two targets; YOLOv9 and YOLOv10 missed three. YOLOv8, YOLOv9, and YOLOv10 each had two false positives, while YOLOv5 and YOLOv11 each had one. The authors state that MS-YOLO performs particularly well for mouse bites and burrs. This qualitative count is tied to the detections illustrated in Figure 11 and should not be interpreted as a dataset-wide error count.

### 5.6 Comparison on DeepPCB

| Model | Precision (%) | Recall (%) | mAP@0.5 (%) | mAP@0.5–0.95 (%) | Params (M) | FPS |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv5n | 98.2 | 94.7 | 97.5 | 67.5 | 3.8 | 184 |
| YOLOv8n | 96.7 | 90.1 | 94.7 | 64.1 | 6.1 | 157 |
| YOLOv9t | 98.4 | 95.8 | 95.7 | 67.2 | 4.5 | 164 |
| YOLOv10n | 97.1 | 90.2 | 95.4 | 67.3 | 5.6 | 173 |
| YOLOv11n | 95.3 | 90.4 | 94.7 | 66.0 | 5.3 | 163 |
| GCC-YOLO | 96.3 | 92.8 | 96.7 | 67.5 | 14.8 | 94 |
| **MS-YOLO** | **96.4** | **91.7** | **96.4** | **68.5** | **4.7** | **164** |

The paper reports that MS-YOLO achieves 68.5% mAP@0.5–0.95 on DeepPCB, compared with 67.5% for YOLOv5n, 64.1% for YOLOv8n, 67.2% for YOLOv9t, 67.3% for YOLOv10n, 66.0% for YOLOv11n, and 67.5% for GCC-YOLO. Its mAP@0.5 is 96.4%; this is not the highest result in the table, as YOLOv5n has 97.5% and GCC-YOLO has 96.7%. MS-YOLO's main advantage on this dataset is the highest mAP@0.5–0.95 among the listed methods, not a win on every metric.

The authors state that more DeepPCB hyperparameter settings and ablation results are available in Supplementary Material S1. Those details are not reproduced in the main paper.

### 5.7 Training, validation, and test result distinction

The paper specifies a 2,910 / 416 / 832 training, validation, and testing split for PKU-Market-PCB. However, the main article's result tables do **not** separately label each reported metric as a training, validation, or independent test metric. The comparative table is described as training results, and the text says the models were trained on the same dataset. It is therefore not possible to confidently classify every table value as an independent held-out test result from the main article alone. The review does not relabel those numbers as test performance.

---

## 6. Findings and Conclusions

The study presents MS-YOLO, a YOLOv10n modification designed for small PCB defect detection. Its main findings are:

1. **MSES improves multiscale edge representation.** Replacing C2f with MSES increases mAP@0.5–0.95 from 77.4% to 78.3% in the first ablation step.
2. **Improved SPDConv improves fine-grained feature extraction.** Its addition raises the ablation result from 78.3% to 79.2% mAP@0.5–0.95.
3. **Pruning reduces model complexity but costs accuracy.** The pruning stage reduces parameters and model size, while mAP@0.5–0.95 falls from 79.2% to 78.4%.
4. **Dual distillation recovers accuracy.** The final ablation model reaches 79.5% mAP@0.5–0.95.
5. **The PKU-Market-PCB comparison shows strong results.** MS-YOLO reports 98.9% mAP@0.5, 79.5% mAP@0.5–0.95, 4.7 M parameters, and 164 FPS.
6. **The DeepPCB experiment offers a second benchmark.** MS-YOLO reports 68.5% mAP@0.5–0.95 and 164 FPS in the comparison table.

The authors conclude that the combination of multiscale edge strengthening, Improved SPDConv, score-based pruning, and dual-label distillation mitigates false positives and false negatives and balances detection accuracy, speed, and model size for PCB surface inspection.

The paper does not present a multi-agent system. Its contribution is a modified single-stage object detector and a teacher-student model-compression/training strategy.

---

## 7. Advantages

The principal advantage of the paper is its systematic improvement of a compact YOLOv10n detector for small PCB defects through complementary feature-extraction and model-optimization techniques: MSES introduces multibranch multiscale edge learning and reparameterizes to a simpler inference structure; Improved SPDConv aims to preserve fine-grained information during downsampling; LAMP pruning reduces model complexity; and dual distillation helps recover detection performance after pruning. The authors support these choices with ablation experiments and comparisons against several YOLO variants and GCC-YOLO on both PKU-Market-PCB and DeepPCB. On PKU-Market-PCB, the reported 79.5% mAP@0.5–0.95, 98.9% mAP@0.5, 4.7 M parameters, and 164 FPS indicate a useful accuracy-speed-size balance. The second-dataset experiment provides additional evidence that the approach is not evaluated only on the primary PKU-Market-PCB benchmark.

---

## 8. Disadvantages and Limitations

**Author-acknowledged limitations:** The article does not provide a dedicated limitations section or explicitly enumerate shortcomings of MS-YOLO; its conclusion instead emphasizes the method's performance and industrial applicability. The authors do acknowledge, through their ablation discussion, that MSES and Improved SPDConv increase computation, parameter count, and model size before pruning, and that pruning reduces mAP@0.5–0.95 from 79.2% to 78.4%, motivating the use of distillation. They also state that the paper's supplementary material contains additional DeepPCB experimental details, which means those details are not present in the main article.

**Critical observations from the paper (reviewer analysis):** The primary PKU-Market-PCB dataset begins with only 1,386 images and is expanded to 4,158 through augmentation; this is a limited image base for establishing broad industrial generalization, and the article does not make the augmentation-before/after-split order sufficiently clear to assess leakage risk. The dataset is synthetically generated, while DeepPCB also includes artificially synthesized defects, so performance on naturally occurring production-line defects remains insufficiently demonstrated. The DeepPCB result table shows MS-YOLO does not lead every metric: its precision and recall are below some competing models, and its mAP@0.5 is below YOLOv5n and GCC-YOLO. The main paper does not clearly identify the tabulated comparative metrics as independent held-out test results, despite reporting a train/validation/test split. The annotation process is not described beyond naming LabelImg 1.8.6. Important reproducibility details—including input resolution, random seeds, confidence/NMS thresholds, complete augmentation parameters, distillation weights, detailed LAMP configuration, and FPS measurement conditions—are not fully provided in the main text. The study evaluates a single detector pipeline rather than a multi-agent inspection workflow and does not report agent coordination, independent verification, uncertainty-aware escalation, defect reasoning, or human-in-the-loop review. Finally, the authors' claims about edge-device suitability are supported by FPS and model parameters but the listed experiments use a high-performance RTX 4070 platform; direct measurements on a constrained industrial edge device are not reported in the article.

---

## 9. Research Gaps

The following gaps are derived from what the paper does and does not report. They are potential research directions, not claims made by the authors.

1. **Multi-agent inspection is not explored.** MS-YOLO is a single detector. The paper does not study whether specialized agents can independently examine different defect categories, feature scales, or inspection stages and then combine their evidence.
2. **Independent validation on real production data is limited.** The benchmarks described are synthetic or include artificially synthesized defects. Evaluation on diverse real factory images, production lines, board layouts, cameras, and lighting conditions would strengthen external validity.
3. **Robustness to domain shift is not established.** The article does not systematically evaluate changes in imaging equipment, illumination, PCB designs, manufacturing processes, or unseen defect appearances.
4. **Uncertainty estimation and escalation are absent.** The detector produces predictions, but the study does not describe confidence calibration, uncertainty-based reinspection, or routing ambiguous cases to a second inspection process.
5. **Cross-agent or independent verification is not addressed.** The paper does not compare independent specialist predictions, consensus mechanisms, or disagreement resolution as a way to reduce false positives and false negatives.
6. **Explainability and defect-level reasoning are limited.** The work focuses on localization and classification metrics. It does not provide a structured explanation of why a region is defective, how the defect may affect PCB function, or how an operator should act on the result.
7. **Reproducibility and test-protocol reporting could be improved.** The main article omits several training, annotation, data-split, and inference-measurement details. Independent reproduction and fair comparison would benefit from full protocols and clear held-out test reporting.
8. **Edge deployment requires direct measurement.** The paper reports 164 FPS on its experimental setup but does not report latency, power, memory utilization, or throughput on a clearly specified constrained edge device.
9. **Novel and compound defects are not deeply examined.** The main benchmark uses six predefined classes; the paper does not investigate open-set detection, unknown defects, multiple interacting defect types, or defects outside the known label set.
10. **A detector-only architecture leaves workflow-level quality assurance open.** The study does not address evidence aggregation across images or inspection stages, traceable decisions, audit logs, or operator feedback loops.

---

## 10. Relevance to Our Project

**Proposed project direction:** *A Multi-Agent Framework for Neural Network-Based Automated Anomaly Inspection in Printed Circuit Boards (PCBs).* The final architecture should remain open at this stage; the following are options informed by this paper, not fixed design decisions.

### What can be adopted or investigated

- **Small-defect feature learning:** MSES is a useful reference for learning edge-sensitive, multiscale features. A specialist inspection component could use or adapt this principle when examining fine traces, holes, spurs, or small copper anomalies.
- **Fine-grained downsampling:** Improved SPDConv offers a design idea for preserving spatial detail in small-defect detection. It can be evaluated against conventional downsampling in a controlled ablation.
- **Training/inference reparameterization:** MCEE's multi-branch training and single-branch inference concept may help reconcile expressive training-time feature learning with deployment-time efficiency.
- **Model compression:** LAMP pruning and knowledge distillation can be investigated if a selected neural model becomes too large for the intended deployment environment.
- **Teacher-student supervision:** The paper's one-to-one and one-to-many distillation arrangement provides a concrete approach to transferring knowledge from a stronger detector to a smaller student.
- **Benchmark design:** PKU-Market-PCB and DeepPCB are relevant datasets to consider for baseline experiments, provided their image-level split, annotation, and leakage controls are documented carefully.
- **Evaluation protocol:** Precision, recall, mAP@0.5, mAP@0.5–0.95, parameters, GFLOPs, and FPS provide a useful baseline set of detection and efficiency metrics.

### What our project could improve or extend

- **Specialized inspection roles:** Rather than relying solely on one detector, the project could investigate whether distinct neural inspection components or agents can specialize in different defect types, image regions, feature scales, or complementary inspection tasks.
- **Evidence fusion:** A coordination layer could combine outputs and supporting image evidence from specialized components. The fusion strategy should be evaluated against a single-detector baseline rather than assumed to improve accuracy.
- **Disagreement handling:** Independent verification or a second-stage review could be explored for uncertain or conflicting predictions, with explicit measurement of whether it reduces false positives and false negatives.
- **Explainable inspection results:** The system could provide defect class, bounding region, confidence, visual evidence, and a concise reason for flagging a board, while avoiding unsupported claims about electrical failure.
- **Unknown-defect handling:** The project could examine how to identify or escalate patterns that do not match the six known benchmark classes.
- **Deployment evaluation:** Measure latency, memory, model size, throughput, and power on the actual target hardware rather than inferring edge suitability from workstation FPS.
- **Robust data evaluation:** Separate original images and derived augmentations before dataset partitioning; report a genuinely held-out test set and, where possible, evaluate on real production images or a dataset from a different source.

### What should not be assumed or copied uncritically

- Do not describe MS-YOLO as an agentic or multi-agent system; it is a single-stage detector with a teacher-student distillation procedure.
- Do not treat the paper's reported PKU-Market-PCB or DeepPCB metrics as proof of generalization to all real manufacturing conditions.
- Do not claim that the reported FPS was measured on an edge device; the paper lists an RTX 4070 experimental platform.
- Do not assume a detailed annotation protocol, DeepPCB split, or independent test result where the main article does not provide one.
- Do not adopt MSES, Improved SPDConv, pruning, or distillation without ablation on our own data and target hardware. Their benefit and cost must be measured in the intended architecture.

### Overall relevance

This paper is most useful as a **strong single-detector baseline and a source of small-defect feature-extraction and model-compression techniques**. It offers concrete components and quantitative ablations that can inform the neural inspection part of a broader system. Its lack of multi-agent coordination, independent specialist verification, uncertainty handling, and workflow-level reasoning leaves room for a project that studies those capabilities on top of, or in comparison with, a detector of this kind.

---

## 11. Overall Assessment

The paper makes a focused engineering contribution to small PCB surface-defect detection. Its strongest aspect is the combination of an edge-enhancement module, a fine-grained downsampling module, structured pruning, and dual distillation, supported by ablation and cross-dataset comparison tables. The PKU-Market-PCB results show a strong mAP@0.5–0.95 result while retaining a moderate parameter count and reported inference speed. The DeepPCB experiment adds useful, though not exhaustive, evidence of performance on a second benchmark.

The work should nevertheless be interpreted as a detector-architecture study rather than a complete industrial inspection solution. Its dataset and test-protocol reporting leave questions about real-world generalization and independent test evaluation; key reproducibility details are absent from the main article; and edge deployment is not directly demonstrated on constrained hardware. It also does not investigate multi-agent collaboration, uncertainty-based review, or explainable decision workflows.

For the MCA project, this paper is a relevant reference for **neural small-defect detection, multiscale edge representation, fine-grained feature preservation, model compression, and quantitative evaluation**. It can serve as a baseline against which a broader multi-agent framework is evaluated, but it does not itself establish the effectiveness of such a framework.

---

## Source Figures and Tables Consulted

| Paper location | Content used in this review |
|---|---|
| Figure 1, page 3 | Overall data-processing, model-building, pruning, and distillation workflow |
| Figure 2, page 4 | MS-YOLO network architecture |
| Figure 3, page 4 | MSES / SPA structure |
| Figure 4, page 5 | MCEE training and inference structures |
| Figure 5, page 6 | Example mouse-bite missed-detection and normal-detection comparison |
| Figure 6, page 6 | SPDConv schematic |
| Figure 7, page 8 | Dual-distillation framework |
| Figure 8, page 8 | PKU-Market-PCB defect categories |
| Figure 9, page 9 | PKU-Market-PCB class image and bounding-box distribution |
| Figure 10, page 9 | DeepPCB defect categories |
| Table 1, page 10 | Software environment |
| Table 2, page 10 | Training parameters |
| Table 3, page 11 | PKU-Market-PCB ablation results |
| Table 4, page 11 | Comparison on PKU-Market-PCB |
| Figure 11, page 12 | Qualitative detection comparison |
| Table 5, page 13 | Comparison on DeepPCB |

## Reference

Chen, W., Ke, X., & Meng, S. (2025). Small defect detection in printed circuit boards based on the multiscale edge strengthening and an improved YOLOv10. *Scientific Reports, 15*, 36445. https://doi.org/10.1038/s41598-025-20387-x

**Publication date:** 17 October 2025.  
**License note:** The article is published under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License. This Markdown is an independently written review and summary, not a reproduction of the article.
