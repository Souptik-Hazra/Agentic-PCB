# SEPDNet: Simple and Effective PCB Surface Defect Detection Method

## Detailed Literature Review

**Research context:** MCA project - *A Multi-Agent Framework for Neural Network-Based Automated Anomaly Inspection in Printed Circuit Boards (PCBs)*  
**Source reviewed:** Du Lang and Zhenzhen Lv, “SEPDNet: simple and effective PCB surface defect detection method,” *Scientific Reports*, 15, 10919 (2025).  
**DOI:** [10.1038/s41598-024-84859-2](https://doi.org/10.1038/s41598-024-84859-2)

> **Evidence and scope note.** This review is based on the supplied 15-page PDF, including its architecture diagrams, dataset figures, ablation tables, comparison tables, training curves, confusion matrix, precision-recall plots and qualitative prediction figure. Page references below refer to the printed page numbers in the article. The paper reports training-set and validation-set results; it does **not** report a separate independent test-set evaluation. Details not stated in the paper are marked “not reported” rather than inferred.

---

## 1. Paper Details

| Item | Details |
|---|---|
| **Title** | SEPDNet: simple and effective PCB surface defect detection method |
| **Authors** | Du Lang and Zhenzhen Lv |
| **Publication** | *Scientific Reports*, Volume 15, Article 10919 |
| **Publication year** | 2025 (the PDF identifies the 2025 volume/article; an exact online publication date is not stated in the article text) |
| **Received / accepted** | Received 24 September 2024; accepted 27 December 2024 |
| **Publisher** | Springer Nature / *Scientific Reports* |
| **DOI** | 10.1038/s41598-024-84859-2 |
| **Research area** | PCB surface-defect detection; small-object detection; lightweight object detection |
| **Code** | https://github.com/justld/SEPDNet/tree/main |
| **Dataset source** | Peking University’s Open Laboratory for Intelligent Robotics: https://robotics.pkusz.edu.cn/resources/dataset |

### Research objective

The authors aim to design a compact and accurate PCB surface-defect detector directly around the characteristics of the selected dataset, instead of repeatedly modifying an existing detector such as YOLO. Their dataset analysis identifies defects as predominantly small and concentrated in size. In response, they propose **SEPDNet (Simple and Effective PCB Defect Detection Network)**, using a single high-resolution detection head, a simplified Feature Pyramid Network (FPN) neck, and RepConv-based feature extraction. The objective is to balance detection accuracy, model parameter count and inference speed for PCB inspection (pp. 1-2, 4-7).

---

## 2. Problem Statement

PCB quality affects the reliability and performance of electronic systems. Manual visual inspection is time-consuming and costly, is influenced by environmental conditions, and can cause inspector visual fatigue when identifying very small defects. These factors can reduce inspection efficiency and increase misclassification (p. 1).

The paper discusses limitations in both conventional image-processing approaches and existing deep-learning detectors. Traditional image processing can be sensitive to input-image quality and environmental variation. Deep-learning methods improve feature learning and detection, but existing PCB approaches often adapt baseline architectures by adding modules. Such modifications can increase model complexity, parameter count or inference cost. The paper also notes that increasing image resolution can preserve small-defect information but increases computation and slows detection (pp. 1-3).

The central problem addressed is therefore:

**How can a PCB defect detector be designed to exploit the actual size and spatial characteristics of a PCB defect dataset, while maintaining strong detection accuracy with a simpler architecture, fewer parameters and suitable inference speed?**

The authors' key observation is that most defects in their selected dataset occupy less than 0.0016 of the total image area and have a concentrated, relatively similar size distribution. They argue that a conventional multi-scale, three-head design may be unnecessarily complex for this particular distribution. Their proposed solution uses one detection head operating on a high-resolution feature map (pp. 4-7).

---

## 3. Dataset

### 3.1 Source and size

The dataset was obtained from **Peking University’s Open Laboratory for Intelligent Robotics**. The paper reports **555 training samples** and **138 validation samples**, for a total of **693 samples** (p. 4).

| Split | Number of samples | Role in the paper |
|---|---:|---|
| Training | 555 | Used to train model parameters |
| Validation | 138 | Used to evaluate and compare the models |
| Independent test | Not reported | No separate held-out test split or test-set results are described |
| **Total reported** | **693** | Training plus validation |

The split is explicitly described as training and validation. It should not be represented as a train/validation/test split. The paper does not explain the split-generation procedure, whether the split is board-wise or image-wise, or whether any images from the same physical board can occur across both subsets.

### 3.2 Defect classes

The dataset contains six defect categories (p. 4):

1. Missing hole
2. Mouse bite
3. Open circuit
4. Short
5. Spur
6. Spurious copper

The text and figures use these class names. “Missing hole” and “mouse bite” are treated as separate categories.

### 3.3 Image resolution and target characteristics

The source images have different resolutions. The paper provides examples including:

- 2464 × 3056
- 2156 × 2544
- 2316 × 2868
- 1921 × 2904
- 2154 × 2759

The article says that resolutions vary and gives these as examples; it does not provide a complete per-image resolution inventory (p. 4).

The authors inspect the training-set category counts and the spatial and size distributions of defect bounding boxes:

- **Figure 4 (p. 5)** shows the number of defect instances for each of the six classes. The authors interpret the counts as approximately balanced, with no evident class imbalance.
- **Figure 5 (p. 5)** plots normalized defect-centroid positions and normalized bounding-box width and height. The horizontal and vertical centroid coordinates are normalized to [0, 1]. Width and height are scaled correspondingly.
- Most defect regions occupy **less than 0.0016 of the complete image area**.
- The authors characterize the defects as small targets with a concentrated, relatively similar size distribution (p. 4).

The figure supports the authors’ design rationale: a high-resolution feature map can retain spatial detail, while a single head may be sufficient when target sizes are concentrated. The paper does not provide a numerical mean, median or standard deviation of the target width, height or area.

### 3.4 Annotation and preprocessing

The paper evaluates an object-detection task and refers to defect bounding boxes, centroids and widths/heights. However, the following details are **not reported** in the article:

- The annotation tool or software used.
- The identity or number of annotators.
- Annotation quality-control or inter-annotator agreement procedures.
- The exact annotation-file format.
- Whether annotations were independently re-checked.
- The exact resizing, padding or letterboxing implementation used to transform the original images to the model input.
- Any normalization procedure beyond the normalized coordinates used for the dataset-distribution plots.
- Any class-specific or image-level preprocessing steps.

The model input resolution is stated as **640 × 640** for both training and evaluation (p. 8). This is the reported network input size; the paper does not explain in detail how each original high-resolution image is mapped to that input size.

### 3.5 Data augmentation

The paper states that **mosaic data augmentation was disabled** during training (p. 8). It does not provide a complete list of other possible augmentations or state that all other augmentation methods were disabled. It would therefore be inaccurate to describe the training as using no augmentation at all.

---

## 4. Methodology

### 4.1 Overall design approach

Rather than modifying an existing YOLO model by adding modules, the authors state that they designed SEPDNet from scratch using existing deep-learning building blocks. The architecture is deliberately simplified to match the distribution observed in the selected PCB dataset (pp. 2, 5-7).

The principal design decisions are:

- Reduce backbone downsampling to preserve spatial information for small defects.
- Use FPN rather than PAN in the neck to simplify feature fusion.
- Predict from one high-resolution feature map rather than using three detection heads.
- Use RepConv to improve feature representation during training and re-parameterize it for inference.
- Retain lightweight feature-processing modules such as SPPELAN and RepNCSPELAN4.

### 4.2 SEPDNet architecture

**Figure 6 (p. 6)** presents the overall architecture, divided into Backbone, Neck and Head.

#### A. Backbone

The authors state that the SEPDNet backbone performs **four downsampling operations**, producing a minimum feature-map resolution of **1/16** of the input. The YOLO-series comparison architecture discussed in the paper performs five downsampling stages and reaches 1/32 resolution. SEPDNet therefore uses one fewer downsampling operation (p. 6).

This is intended to reduce the loss of spatial information associated with repeated downsampling, which is particularly relevant to small PCB defects.

The authors state that RepConv is incorporated into both the Backbone and Neck modules (p. 5). They describe RepConv as using multiple distinct branches during training and fusing them into a single convolutional layer for inference through re-parameterization (p. 6). This is intended to improve feature representation without increasing inference cost. The text also identifies RepNCSPELAN4 in the neck; however, the article does not provide a fully explicit layer-by-layer map that resolves every module placement.

#### B. Neck

SEPDNet uses **FPN (Feature Pyramid Network)** rather than the **PAN (Path Aggregation Network)** feature-fusion approach used in the comparison YOLO-style design. As shown in **Figure 7 (p. 7)**, the authors consider FPN simpler and composed of fewer layers than PAN.

The FPN creates a **1/4-resolution feature map** by merging shallow backbone features with upsampled deeper features. The final detection head receives this high-resolution feature map. The neck contains RepNCSPELAN4 in the described architecture (pp. 6-7).

#### C. Detection head

SEPDNet uses **one detection head**, operating directly on a feature map at **1/4 of the input resolution**. The authors state that the head has approximately one-third of the parameters of the YOLO-series three-head design discussed in the paper (p. 6).

The single-head choice is justified by the concentrated target-size distribution in this dataset. The authors explicitly qualify that other datasets may require additional heads depending on their bounding-box distributions (p. 7).

The detector is described as **anchor-free** (p. 8).

### 4.3 Main architectural modules

The paper identifies the following principal components: Concat, Conv, Detect, Upsample, RepCov (the spelling used in the component list), SPPELAN and RepNCSPELAN4 (p. 6). Elsewhere it uses “RepConv”; this review uses RepConv except when noting the paper's spelling.

| Component | Description reported in the paper | Role in SEPDNet |
|---|---|---|
| **Concat** | Concatenates feature maps | Combines feature information in the neck |
| **Conv** | Conv2d, BatchNorm2d and SiLU activation | Basic convolutional feature processing |
| **RepConv** | Multiple branches during training, fused into one convolution during inference | Improves feature representation without adding inference-time branch cost |
| **Upsample** | Used to upsample features in the neck | Supports high-resolution feature fusion |
| **FPN** | Merges shallow backbone features with upsampled features | Produces the 1/4-resolution feature map for detection |
| **SPPELAN** | Uses multiple pooling layers to expand the receptive field and extract contextual semantic information | Context aggregation in the backbone design |
| **RepNCSPELAN4** | Comprises two RepCSP modules and several Conv layers, with residual connections | Lightweight aggregated feature-processing structure |
| **RepCSP** | Consists of three Conv layers and N RepBottleneck modules | Reduces parameters while retaining feature extraction capability |
| **RepBottleneck** | Figure 10 shows variants with and without a residual connection | Bottleneck building block within RepCSP |
| **Detect** | Detection module; the detector is described as anchor-free | Produces final object predictions |

**Figure 8 (p. 7)** illustrates Conv and RepConv. The surrounding text identifies **Figure 9 (p. 7)** as depicting SPPELAN, RepNCSPELAN4 and RepCSP, although the printed Figure 9 caption repeats the Conv/RepConv caption used for Figure 8. **Figure 10 (p. 8)** shows RepBottleneck with and without the residual addition. The article also contains a figure cross-reference inconsistency when discussing the RepConv diagram; the descriptions here follow the visible figure content and surrounding explanatory text. The article does not provide a complete layer-by-layer configuration listing all channel widths, convolution counts, kernel choices and repeat counts for the final implemented network in the text reviewed here.

### 4.4 Assignment strategy and losses

The training configuration includes:

- **Anchor-free detection head.**
- **TaskAlignedAssigner** sampling/assignment strategy.
- **Cross-entropy loss.**
- **CIoU loss** (spelled “ciou loss” in the article).

The loss functions and TaskAlignedAssigner are implemented using the Ultralytics framework (p. 8). The article does not detail the exact weighting coefficients for the loss components or a complete set of assignment hyperparameters.

### 4.5 Training procedure

All compared models are reported as trained with identical hyperparameters for fairness (p. 8).

| Training setting | Reported configuration |
|---|---|
| Framework | Ultralytics |
| Deep-learning library | PyTorch 2.2.0 |
| Maximum epochs | 300 |
| Base learning rate | 0.001 |
| Batch size | 16 |
| Optimizer | AdamW |
| Input resolution | 640 × 640 |
| Mosaic augmentation | Disabled |
| Detection assignment | TaskAlignedAssigner |
| Losses | Cross-entropy and CIoU |
| Detection head | Anchor-free |

The paper does not specify in the reported experimental setup whether training stopped early before the 300-epoch maximum, nor does it provide a complete learning-rate schedule, weight decay, warm-up configuration, random seed, checkpoint-selection rule or per-model training duration. Figure 11 plots validation mAP progression by epoch for selected models, but a precise epoch of convergence is not tabulated.

### 4.6 Architecture diagrams and their significance

- **Figure 6 (p. 6):** Shows the SEPDNet backbone, FPN-based neck and single detection head. The output is produced at the 1/4 feature-map scale.
- **Figure 7 (p. 7):** Contrasts FPN and PAN, visually supporting the simpler neck choice.
- **Figure 8 (p. 7):** Illustrates the multi-branch training and fused inference form of RepConv.
- **Figure 9 (p. 7):** Shows internal structures of SPPELAN, RepNCSPELAN4 and RepCSP.
- **Figure 10 (p. 8):** Shows the RepBottleneck variants with residual addition enabled or disabled.

---

## 5. Experimental Setup and Evaluation

### 5.1 Hardware and software environment

The main experimental environment is reported as follows (p. 8):

| Item | Configuration |
|---|---|
| CPU | Intel Core i9-12900K |
| GPU | One NVIDIA RTX 4090 |
| RAM | 64 GB |
| Operating system | Ubuntu 22.04 |
| Framework | Ultralytics |
| PyTorch | 2.2.0 |

For CPU inference comparisons, the article additionally reports results on **Intel i9-13900KF** and **Intel i9-12900K** CPUs (Table 6, p. 11).

### 5.2 Evaluation metrics

The authors use the following metrics (pp. 8-10):

- **Precision:** TP / (TP + FP).
- **Recall:** TP / (TP + FN).
- **F1 score:** Harmonic mean of precision and recall.
- **AP:** Area under the precision-recall curve for a class.
- **mAP:** Mean AP across classes.
- **mAP50:** mAP at IoU 0.50.
- **mAP50:95:** The result tables use this label. In the metric explanation, the article describes AP across ten IoU thresholds from 50% to 95% in 5% increments and calls it **AP50:5:95**. This review retains the table label mAP50:95 when reporting tabulated results.
- **FPS:** Frames per second, used to report inference speed. FPS is averaged over five experiments.
- **Parameter count:** Number of model parameters, reported in millions.

The reported values are based on the validation dataset. The paper does not provide an independent test-set metric table.

### 5.3 Detection-head ablation

**Table 1 (p. 9)** compares different detection-head resolutions and combinations. “1/4”, “1/8” and “1/16” refer to the feature-map resolution relative to the input image.

| Head feature resolution | Parameters (M) | F1 score | mAP50 (%) | mAP50:95 (%) |
|---|---:|---:|---:|---:|
| 1/8 | 2.27 | 0.925 | 94.6 | 50.2 |
| 1/16 | 2.40 | 0.938 | 94.5 | 51.0 |
| 1/4, 1/8 | 3.13 | 0.936 | 95.3 | 52.1 |
| 1/4, 1/16 | 3.57 | 0.932 | 94.9 | 52.0 |
| 1/8, 1/16 | 3.36 | 0.922 | 93.0 | 50.2 |
| 1/4, 1/8, 1/16 | 3.99 | 0.934 | 94.8 | 52.2 |
| **1/4** | **2.05** | **0.937** | **95.1** | **53.1** |

The single 1/4-resolution head obtains the highest mAP50:95 (53.1%) and the lowest parameter count (2.05 M) among the tested configurations. Its F1 score (0.937) is slightly below the 1/16-only configuration (0.938), and its mAP50 (95.1%) is below the 1/4 + 1/8 configuration (95.3%). Thus, the evidence supports the authors' choice primarily on the combination of mAP50:95 and fewer parameters, not because it is best on every metric individually.

### 5.4 Neck ablation

**Table 2 (p. 9)** compares neck modules.

| Neck module | F1 score | mAP50 (%) | mAP50:95 (%) |
|---|---:|---:|---:|
| Conv | 0.922 | 94.5 | 50.9 |
| RepConv | 0.921 | 94.2 | 51.5 |
| C3 | 0.933 | 94.6 | 51.8 |
| C2f. | 0.920 | 93.9 | 51.6 |
| **RepNCSPELAN4** | **0.937** | **95.1** | **53.1** |

RepNCSPELAN4 gives the strongest values across all three reported metrics in this neck comparison. The article states mAP50 gains of 0.6, 0.9, 0.5 and 1.2 percentage points over Conv, RepConv, C3 and C2f., respectively (p. 9).

### 5.5 Backbone ablation

**Table 3 (p. 9)** compares backbone modules.

| Backbone module | F1 score | mAP50 (%) | mAP50:95 (%) |
|---|---:|---:|---:|
| Conv | 0.911 | 94.1 | 52.1 |
| RepNCSPELAN4 | 0.920 | 93.8 | 51.2 |
| C3 | 0.924 | 94.0 | 51.1 |
| C2f. | 0.936 | **95.2** | 51.7 |
| **RepConv** | **0.937** | 95.1 | **53.1** |

RepConv produces the best F1 score and mAP50:95 in this comparison. C2f. has a marginally higher mAP50 (95.2% versus 95.1%). The table therefore supports RepConv on the overall reported combination, but not on every metric individually.

### 5.6 Comparison with YOLO detectors

**Table 4 (p. 10)** reports the main validation comparison.

| Method | FPS | Parameters (M) | F1 score | mAP50 (%) | mAP50:95 (%) |
|---|---:|---:|---:|---:|---:|
| YOLOv3-tiny | 250.00 | 12.13 | 0.806 | 83.1 | 39.1 |
| YOLOv5u-s | 161.29 | 9.11 | 0.905 | 91.8 | 48.2 |
| YOLOv6u-s | 175.44 | 16.30 | 0.870 | 87.5 | 44.7 |
| YOLOv7 | 68.493 | 36.51 | 0.890 | 91.7 | 45.6 |
| YOLOv8s | 158.73 | 11.13 | 0.894 | 92.1 | 48.1 |
| YOLOv9u-s | 105.26 | 7.17 | 0.912 | 92.4 | 49.3 |
| YOLOv10u-s | 169.49 | 8.04 | 0.870 | 90.7 | 48.6 |
| **SEPDNet** | **204.08** | **2.05** | **0.937** | **95.1** | **53.1** |

SEPDNet reports the highest F1 score, mAP50 and mAP50:95 among the methods in this table. Its 2.05 M parameters are fewer than 30% of YOLOv9u-s's 7.17 M parameters. Compared with YOLOv9u-s, the tabulated differences are:

- F1 score: 0.937 - 0.912 = **0.025**.
- mAP50: 95.1% - 92.4% = **2.7 percentage points**.
- mAP50:95: 53.1% - 49.3% = **3.8 percentage points**.
- Parameter count: 2.05 M versus 7.17 M.

SEPDNet's reported FPS in Table 4 is 204.08, which is higher than the other listed YOLO models except YOLOv3-tiny at 250.00 FPS. It is therefore not the fastest model in Table 4, even though its accuracy and parameter-count results are strongest in that comparison. The experimental environment lists an RTX 4090 GPU, but the Table 4 caption does not separately state the precise device and timing protocol used for each FPS value; therefore, this review does not treat 204.08 as a directly documented GPU-only measurement.

### 5.7 Per-class validation results

**Table 5 (p. 10)** reports per-class mAP50:95 values for SEPDNet and four YOLO variants.

| Defect class | YOLOv5u-s (%) | YOLOv8s (%) | YOLOv9u-s (%) | YOLOv10u-s (%) | **SEPDNet (%)** |
|---|---:|---:|---:|---:|---:|
| Missing hole | 61.1 | 58.8 | 61.3 | 63.4 | **63.7** |
| Mouse bite | 47.8 | 50.9 | 48.8 | 48.7 | **54.9** |
| Open circuit | 47.6 | 46.2 | 48.9 | 45.2 | **56.7** |
| Short | 48.2 | 47.5 | 47.3 | 47.7 | **50.5** |
| Spur | 36.7 | 37.3 | 39.1 | 38.5 | **41.6** |
| Spurious copper | 47.6 | 48.2 | 50.5 | 47.9 | **51.4** |
| **All** | **48.2** | **44.7** | **48.1** | **48.6** | **53.1** |

SEPDNet has the highest reported value for each of the six classes in this comparison. The lowest SEPDNet class result is spur at 41.6%, indicating that this class remains relatively difficult even though the model leads the listed alternatives. **Numerical consistency note:** the “all” row for YOLOv8s in Table 5 is 44.7%, whereas Table 4 reports 48.1% mAP50:95 for YOLOv8s. The article does not explain this discrepancy. The values are reproduced as printed and should not be silently reconciled; use caution when citing the Table 5 overall row or comparing it with Table 4.

### 5.8 CPU inference speed

**Table 6 (p. 11)** reports CPU FPS for two processors.

| Method | i9-13900KF (FPS) | i9-12900K (FPS) |
|---|---:|---:|
| SEPDNet | 14.53 | 7.18 |
| YOLOv5u-s | 30.40 | 14.90 |
| YOLOv6u-s | 25.51 | 12.18 |
| YOLOv8s | 28.09 | 13.05 |
| YOLOv9u-s | 23.15 | 12.33 |
| YOLOv10u-s | 29.59 | 14.84 |

SEPDNet is slower on both listed CPUs than all the YOLO models in the table. This is an important qualification to its speed claims: its high reported FPS does not carry over to the CPU-only measurements. The authors explicitly identify limitations for edge devices that cannot use GPU acceleration (p. 10-11).

### 5.9 Visual and curve-based evaluation

- **Figure 11 (p. 10):** Shows validation mAP50 and mAP50:95 over training epochs for selected YOLO models and SEPDNet. The plotted curves indicate that SEPDNet stabilizes at a higher validation metric level than the compared models.
- **Figure 12 (p. 11):** Presents the SEPDNet validation confusion matrix across the six defect categories and background. It provides class-level visual information, but the paper does not tabulate the complete numerical confusion matrix in the text.
- **Figure 13 (p. 12):** Shows precision-recall curves for the compared detectors. The authors interpret the larger area under SEPDNet's curves as evidence of stronger detection performance.
- **Figure 14 (p. 13):** Shows predictions from different models on three PCB defect images. The authors state that SEPDNet's predictions show higher accuracy in the examples. This is qualitative evidence and does not replace a separate quantitative test evaluation.

### 5.10 Training, validation and independent test distinction

| Evaluation stage | What the paper reports | Interpretation |
|---|---|---|
| Training | Training on 555 samples; validation metrics plotted across epochs | The training split is used for parameter learning. The paper does not provide final training-set metric values in the comparison tables. |
| Validation | 138 samples; confusion matrix, F1, mAP50, mAP50:95, PR curves and model comparisons | All headline quantitative comparisons are validation results. |
| Independent test | Not reported | No independent test split, test metrics or external evaluation set is presented. |

Consequently, the reported 0.937 F1 score, 95.1% mAP50, 53.1% mAP50:95 and 204.08 FPS should be described as the paper's reported results, with the detection metrics evaluated on its validation set. They should not be labelled test-set performance.

---

## 6. Findings and Conclusions

The study's main finding is that a detector designed around the distribution of a particular PCB dataset can achieve a strong accuracy-parameter trade-off without adding multiple enhancement modules to a conventional detector.

The authors report that SEPDNet achieves:

- **F1 score:** 0.937.
- **mAP50:** 95.1%.
- **mAP50:95:** 53.1%.
- **Parameter count:** 2.05 M.
- **Reported FPS:** 204.08 in the main model comparison.

Against YOLOv9u-s, the paper reports an improvement of 0.025 in F1, 2.7 percentage points in mAP50 and 3.8 percentage points in mAP50:95, while using fewer than 30% of its parameters (pp. 1, 10-11).

The ablation studies support the selected design: the single 1/4-resolution head gives the highest mAP50:95 among the tested head configurations with the fewest parameters; RepNCSPELAN4 gives the strongest neck metrics; and RepConv gives the strongest backbone F1 and mAP50:95 (p. 9).

The authors also emphasize that SEPDNet should not be applied unchanged to every defect-detection domain. The single-head design is suited to data where target sizes are concentrated. Other datasets may need changes to the backbone, neck and head. They also state that further improvement is required for application settings without GPU-accelerated computing (pp. 11-12).

---

## 7. Advantages

SEPDNet's main advantage is its dataset-driven lightweight design: the authors analyse defect size and distribution before choosing the network structure, then use a single 1/4-resolution detection head to retain information about small defects while reducing the head parameter count. Its FPN neck is simpler than the PAN alternative discussed, and RepConv provides multi-branch representation during training while being fused for inference. On the reported validation set, this combination achieves the highest F1, mAP50 and mAP50:95 among the compared YOLO detectors, with only 2.05 M parameters; the per-class table also shows the strongest mAP50:95 value for each of the six defect classes. The paper supplies ablation studies for the head, neck and backbone, making the architecture decisions more traceable than a results-only proposal. It also publishes code and identifies the dataset source, which supports further examination and reproduction (pp. 4-12).

---

## 8. Disadvantages and Limitations

### Author-acknowledged limitations

The authors explicitly state that SEPDNet's single detection head is suited to datasets with concentrated target sizes and may not perform well when directly transferred to other defect-detection domains; the backbone, neck and head would need adjustment according to the target data characteristics. They also acknowledge that performance needs further improvement on devices or application environments without GPU acceleration. Their CPU results substantiate this concern: SEPDNet reaches only 14.53 FPS on the i9-13900KF and 7.18 FPS on the i9-12900K, both below the compared YOLO models (pp. 10-12).

### Critical observations based on the paper

The evaluation is limited to one dataset from one source and a training/validation split of 555/138 samples; the paper does not report an independent test set, cross-dataset evaluation, production-line trial or external replication. The description of data annotation, split construction, image resizing/letterboxing, complete augmentation policy and several training hyperparameters is insufficient for fully independent reproduction. The primary comparison is performed with an RTX 4090-based environment, while the CPU results show that a small parameter count alone does not guarantee efficient CPU deployment. Although the authors describe the training-set instance counts as approximately balanced (Figure 4, p. 5), the paper does not provide a detailed split-wise class-count table or statistical uncertainty estimates such as repeated-run standard deviations for detection metrics. FPS is said to be averaged over five experiments, but the paper does not provide variability or confidence intervals, and the hardware/timing details for the main FPS column are less explicit than the CPU table. In addition, the Table 5 YOLOv8s overall value (44.7%) conflicts with the Table 4 value (48.1%); the paper provides no explanation. Finally, Table 4 shows that YOLOv3-tiny has a higher reported FPS (250.00) than SEPDNet (204.08), so SEPDNet should not be characterized as the fastest of all evaluated methods. These are review observations about the reported evidence, not limitations explicitly listed by the authors.

---

## 9. Research Gaps

The following gaps are supported by what the paper does and does not evaluate. They are potential directions, not claims made by the authors as completed work.

1. **Generalization across datasets and PCB imaging conditions.** SEPDNet is designed around one dataset's concentrated defect-size distribution. The authors themselves caution that the architecture may not transfer directly to other defect-detection domains. Evaluation across different PCB datasets, board designs, cameras, illumination conditions and production environments remains open (pp. 4, 7, 11-12).

2. **Independent test and external validation.** The study reports training and validation results but no separate independent test results. A held-out test set, board-level split and external dataset evaluation would provide stronger evidence of generalization.

3. **Adaptation to variable defect scales.** A single detection head is effective for the analysed size distribution, but the authors note that other distributions may require additional heads. An adaptive or conditional strategy for selecting multi-scale features or detector heads is not explored (pp. 6-7, 11-12).

4. **CPU and edge deployment.** CPU inference is substantially slower than the compared YOLO detectors. Further work on CPU-efficient operators, quantization, pruning, hardware-aware architecture design and edge-device benchmarks would address this limitation. These specific techniques are possible research approaches; they are not evaluated in the paper (pp. 10-12).

5. **Robustness to real manufacturing variation.** The paper does not report systematic tests under changes in lighting, camera position, image noise, board appearance, manufacturing batch or unseen defect patterns. Robustness under such shifts remains unestablished by the presented experiments.

6. **Rare, ambiguous or previously unseen anomalies.** The task is supervised detection over six predefined defect classes. The paper does not evaluate open-set recognition, unknown-defect discovery, anomaly localization without predefined labels, or mechanisms for escalating uncertain predictions.

7. **Operational quality and decision support.** Evaluation centers on detection metrics and FPS. The paper does not evaluate a full inspection workflow involving defect severity, reinspection, traceability, operator feedback, uncertainty handling, root-cause analysis or quality-control decisions.

8. **Reproducibility and statistical reliability.** The paper does not provide full annotation-process details, complete implementation hyperparameters or confidence intervals for the principal detection metrics. Independent reproduction and controlled repeated-run reporting would strengthen the evidence.

9. **Interpretability and failure analysis.** Although confusion-matrix, PR-curve and qualitative prediction figures are provided, the paper does not present a detailed taxonomy of false positives/false negatives, explanations for difficult defects, calibrated confidence, or per-defect uncertainty analysis.

10. **Multi-model or multi-agent coordination.** The paper proposes one integrated detector and does not explore multiple specialized models or agents, independent evidence aggregation, disagreement resolution or orchestration. This is not necessarily a weakness for its stated objective, but it leaves a distinct system-level direction open for research.

---

## 10. Relevance to Our Project

**Project direction:** *A Multi-Agent Framework for Neural Network-Based Automated Anomaly Inspection in Printed Circuit Boards (PCBs).* The proposed project architecture is not assumed to be finalized here. The paper is relevant as a strong single-detector reference and as evidence for the importance of dataset analysis before architectural decisions.

### 10.1 What can be adopted or investigated

- **Dataset characterization before model selection:** Reproduce the paper's analysis of class frequency, bounding-box centers, target width/height and object-area distribution on the dataset selected for our work. In particular, check whether defect scales are concentrated or highly variable before deciding whether a single-head or multi-scale detector is appropriate.
- **Small-defect feature preservation:** The 1/4-resolution detection head and reduced backbone downsampling provide a concrete design option to evaluate when tiny defects are a major challenge.
- **Efficient feature extraction:** RepConv and RepNCSPELAN4 can be considered as candidate components for an efficient detection specialist, subject to implementation compatibility and controlled ablation.
- **Alternative feature-fusion design:** FPN is a candidate simpler neck compared with PAN. The choice should be based on evaluation using our own data rather than assumed to be universally superior.
- **Ablation discipline:** The paper's head, neck and backbone ablations offer a useful experimental pattern. Our project can isolate the contribution of each specialist/model component and any coordination layer instead of reporting only an end-to-end score.
- **Broad evaluation:** Report precision, recall, F1, per-class AP, mAP50, mAP50:95, parameter count and inference speed. Clearly distinguish validation from independent testing.

### 10.2 What should be improved or investigated beyond this paper

- **Do not assume one detector is sufficient:** SEPDNet is designed for a concentrated target-size distribution. Our dataset analysis should determine whether distinct scales, defect appearances or anomaly types call for different detection or anomaly-analysis approaches.
- **Evaluate system-level coordination:** A multi-agent framework could investigate whether independent specialist outputs add value beyond a single detector, for example through complementary detection, verification or uncertainty review. The paper does not provide evidence for any particular agent arrangement, so this must be designed and tested as part of our research rather than attributed to SEPDNet.
- **Measure the value of coordination:** Compare a single-model baseline with the proposed coordinated system under the same data splits and evaluation protocol. Include whether coordination improves recall on difficult/rare classes, reduces false alarms, or simply adds latency and complexity.
- **Test unknown and uncertain cases:** Since SEPDNet is a closed-set detector over six known classes, our work could investigate how an inspection system should handle low-confidence detections, unfamiliar defect patterns and cases requiring human review.
- **Prioritize deployment constraints:** The CPU results caution against equating a low parameter count with edge efficiency. Benchmark on the actual target hardware and report latency, throughput, memory use and power where measurable.
- **Strengthen generalization evidence:** Use a strict independent test partition, preferably avoiding leakage between images of the same board or acquisition session where applicable, and test on data collected under different operating conditions if available.

### 10.3 What should not be assumed or copied without verification

- Do not copy the single-head design solely because it performs well in this paper; its justification depends on the paper's target-size distribution.
- Do not claim that SEPDNet establishes the effectiveness of multi-agent systems; it is a single-network detector.
- Do not compare our future results directly with the paper's validation numbers unless the dataset, class definitions, split, input policy, evaluation implementation and metrics are sufficiently aligned.
- Do not describe 204.08 FPS as CPU performance. It is the main comparison's reported FPS; the paper separately reports much lower CPU FPS values.
- Do not treat its reported validation metrics as independent test performance.

### 10.4 Position within our literature survey

This paper is particularly useful as a **lightweight supervised PCB object-detection reference**. It is less directly about anomaly discovery, unknown-defect detection or multi-agent orchestration. Its main value for our project is the design principle that the detector architecture should follow measured dataset characteristics, together with a carefully reported head/neck/backbone ablation and a concrete warning about CPU deployment.

---

## 11. Overall Assessment

SEPDNet makes a focused architectural contribution: rather than extending a baseline detector with additional modules, it tailors the network's downsampling, feature fusion and detection-head design to a PCB dataset dominated by small, similarly sized defects. The reported validation results are strong relative to the listed YOLO baselines, and the 2.05 M parameter count is a notable advantage. The paper is also useful because it includes component ablations, class-wise metrics and CPU speed measurements, allowing a more nuanced reading than relying on its headline GPU-oriented result alone.

Its evidence is nevertheless bounded. The experiment uses one dataset, one training/validation division and no separately reported independent test set. The CPU measurements are materially weaker than those of the compared YOLO models, and the authors acknowledge that the single-head architecture is not automatically transferable to datasets with different defect-size distributions. The limited reporting of annotation, preprocessing and some training details also constrains exact reproduction.

**Overall judgment:** This is a valuable reference for lightweight, dataset-aware PCB defect detection and for designing controlled architectural ablations. It is not evidence that a single compact detector is sufficient for every PCB anomaly-inspection scenario, and it does not address multi-agent coordination. For our research, it should serve as a strong supervised-detection baseline/reference whose assumptions are tested against our own dataset and whose single-model scope can be contrasted with the system-level objectives of a multi-agent framework.

---

## Source Notes and Page Guide

| Article page | Relevant content used in this review |
|---:|---|
| 1 | Title, authors, abstract, motivation and stated contributions |
| 2-3 | Related work, detector context, small-object challenges and design motivation |
| 4 | Dataset source, split counts, classes, example resolutions and defect-size observation |
| 5 | Dataset class-count and target-distribution figures; transition to network design |
| 6-7 | SEPDNet architecture, downsampling, FPN, single head, RepConv and module diagrams; includes figure-caption/cross-reference inconsistencies |
| 8 | RepBottleneck, evaluation metrics, hardware/software environment and training configuration |
| 9 | Head, neck and backbone ablation tables and discussion |
| 10 | Main YOLO comparison, validation training curves and per-class mAP table; Table 5 contains an unexplained YOLOv8s overall-value discrepancy relative to Table 4 |
| 11 | CPU FPS table, confusion matrix and conclusion |
| 12 | Precision-recall plots, author-acknowledged limitations and code availability |
| 13 | Qualitative prediction figure, dataset availability and received/accepted dates |
| 14-15 | References, author contributions, declarations and licence |

### Bibliographic reference

Lang, D., & Lv, Z. (2025). SEPDNet: simple and effective PCB surface defect detection method. *Scientific Reports, 15*, 10919. https://doi.org/10.1038/s41598-024-84859-2
