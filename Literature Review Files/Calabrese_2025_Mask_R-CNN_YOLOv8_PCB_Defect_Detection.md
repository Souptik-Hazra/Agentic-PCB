# Literature Review: Application of Mask R-CNN and YOLOv8 Algorithms for Defect Detection in Printed Circuit Board Manufacturing

## 1. Paper details

| Field | Details |
|---|---|
| Title | Application of Mask R-CNN and YOLOv8 algorithms for defect detection in printed circuit board manufacturing |
| Authors | Maurizio Calabrese, Leonardo Agnusdei, Gianmauro Fontana, Gabriele Papadia and Antonio Del Prete |
| Publication | *Discover Applied Sciences* |
| Year | 2025 |
| Volume / article | 7:257 |
| DOI | [10.1007/s42452-025-06641-x](https://doi.org/10.1007/s42452-025-06641-x) |
| Research area | Automated optical inspection (AOI), PCB manufacturing, object detection and instance segmentation |
| Models investigated | Mask R-CNN and YOLOv8 |
| Main defect categories studied | Missing holes and shorts |

> **Scope note:** This note records the paper's methods, reported experiments, findings and limitations. Statements explicitly identified as critical observations are analytical assessments of what is and is not documented in the paper; they should not be mistaken for limitations explicitly acknowledged by the authors.

## 2. Abstract-level overview and research objective

The paper investigates deep-learning approaches for automated optical inspection in printed circuit board manufacturing, with particular attention to quality control requirements relevant to aerospace applications. It compares Mask R-CNN and YOLOv8 for detecting PCB defects, focusing on missing-hole and short defects. The work considers both defect localization and, through Mask R-CNN, segmentation of the defect region. The authors report that Mask R-CNN performs better than YOLOv8 on the selected tasks, while short defects remain more challenging than missing holes.

The central purpose is to assess whether deep-learning-based inspection can support reliable identification of PCB manufacturing defects and to examine the relative performance of a two-stage instance-segmentation framework and a YOLO-based detector.

## 3. Problem addressed

PCB defects can affect electrical connectivity and product reliability. The paper positions automated optical inspection as a way to identify manufacturing defects from PCB images. The study concentrates on two defect types:

- **Missing hole:** a required hole is absent from its expected location.
- **Short:** an unintended conductive connection or bridging region joins areas that should remain electrically separated.

The original HRIPCB dataset includes six defect categories: missing hole, mouse bite, open circuit, short, spur and spurious copper. However, this paper's experiments focus on missing holes and shorts rather than evaluating all six categories.

## 4. Dataset and image preparation

### 4.1 Dataset selection

The work uses PCB defect images from the HRIPCB dataset and constructs two task-specific datasets.

| Dataset | Defect category | Images | Annotated defect instances |
|---|---:|---:|---:|
| Dataset 1 | Missing holes | 95 | 391 |
| Dataset 2 | Shorts | 96 | 374 |

The paper reports training and validation image partitions as follows:

| Dataset | Training images | Validation images |
|---|---:|---:|
| Missing holes | 80 | 15 |
| Shorts | 81 | 15 |

The paper also reports that PCB 8 and PCB 9 were excluded from both task-specific datasets because of complexity in the labeling phase. In the original dataset table, the source collection contains 693 RGB images across six defect categories and ten PCB samples. The task-specific subsets used in the experiments contain 95 missing-hole images and 96 short images after the stated exclusions.

The paper also reports the distribution of annotated defect instances across the subsets: 338 training and 53 validation instances for missing holes, and 324 training and 50 validation instances for shorts (Figures 12 and 14). These are instance counts, not image counts.

**Important evaluation detail:** The dataset-split description explicitly specifies training and validation partitions (80/15 images and 81/15 images). Elsewhere, the paper refers to “test images” when discussing confusion matrices, but it does not clearly define a distinct third test partition or explain its composition. It is therefore more accurate to say that a separate independent test split is not clearly documented, rather than claiming definitively that no test images were used.

### 4.2 Image acquisition setup

The paper describes an image-acquisition arrangement using a 16-megapixel industrial camera with a CMOS sensor, an adjustable 6–12 mm focal length, an industrial zoom lens, frosted ring LED light sources and a diffuse matting board. The diffuse background is used to help reduce reflections and shadows during image acquisition.

### 4.3 Annotation procedure

LabelMe is used for image annotation, with annotations exported in JSON format. For missing-hole defects, the annotation traces the contour of the hole-pad region. For shorts, the authors report that an initial annotation approach was not satisfactory, so they developed a different H-shaped annotation structure.

The H-shaped short annotation consists of two vertical rectangular regions, referred to as the **wings**, and one horizontal rectangular region, referred to as the **bridge**. The bridge-to-wing length ratio is described as approximately 1.0–1.5. This annotation design is intended to represent the geometry of a short defect more effectively than the initial approach.

## 5. Models and technical methods

### 5.1 Mask R-CNN

Mask R-CNN is used for object detection and instance segmentation. In addition to localizing a defect, it predicts a pixel-level mask for the detected instance. This is useful when the shape and boundary of a defect matter, rather than only its bounding rectangle.

The paper's Mask R-CNN implementation uses:

| Configuration | Reported setting |
|---|---|
| Framework | Detectron2 |
| Backbone | ResNet-50 |
| Initial weights | ImageNet-pretrained weights |
| Training iterations | 600 |
| Learning rate | 0.001 |
| Batch size | 16 |
| Optimizer | Adagrad |
| Rotation augmentation | Not used |
| Weight decay | Not used |
| Class setup | One defect class per model |

The authors train separate models for the two defect categories rather than one unified model for both categories. The loss is described as a combination of classification loss, bounding-box regression loss and mask loss.

### 5.2 YOLOv8

YOLOv8 is used as the comparison algorithm for PCB defect detection. The paper compares its results against Mask R-CNN on the missing-hole and short datasets. The implementation and configuration details reported for YOLOv8 are less extensive than those supplied for the Mask R-CNN setup. The paper states that the same parameters and hyperparameters were adopted for YOLOv8 to make the comparison with Detectron2 easier (Section 4.3). However, it does not provide a separate, fully specified YOLOv8 configuration in the same level of detail as the Mask R-CNN configuration table. This limits reproducibility and makes it difficult to determine exactly how each architecture was configured.

### 5.3 Overall experimental procedure

The reported workflow can be summarized as:

1. Select PCB images for the missing-hole and short-defect tasks from HRIPCB.
2. Exclude PCB 8 and PCB 9 because of annotation complexity.
3. Annotate missing-hole contours and short defects using LabelMe and JSON annotations.
4. Construct separate training and validation subsets for each defect category.
5. Train a ResNet-50-based Mask R-CNN model for missing holes and another for shorts.
6. Train/evaluate YOLOv8 for the corresponding tasks.
7. Compare the models using detection and segmentation metrics, prediction visualizations, confusion matrices and loss analysis.

This sequence describes the paper's experimental organization; it does not imply that the same procedure has already been implemented in our project.

## 6. Evaluation metrics and analysis

The paper uses several measures to evaluate detection and segmentation performance:

- **Intersection over Union (IoU):** measures overlap between a predicted region and its ground-truth region.
- **Precision:** measures the proportion of predicted detections that are correct.
- **Recall:** measures the proportion of ground-truth defects that are detected.
- **Average Precision (AP):** summarizes precision across recall levels under a specified evaluation setting.
- **COCO-style AP / mAP across IoU thresholds and object scales:** evaluates performance under multiple overlap requirements and object-size ranges.
- **Confusion matrices:** provide a view of classification outcomes and errors.
- **Loss curves:** the paper examines classification, box-regression, mask and total losses for Mask R-CNN.

For Mask R-CNN, the loss is discussed as the combination of classification, bounding-box regression and mask losses. This is consistent with the model's joint detection and segmentation objective.

## 7. Experimental results

### 7.1 Main comparison: mAP50–95

The paper reports the following mAP50–95 values in Table 10:

| Defect category | Mask R-CNN | YOLOv8 |
|---|---:|---:|
| Missing hole | 0.798 | 0.261 |
| Short | 0.519 | 0.399 |

On the reported mAP50–95 measure, Mask R-CNN obtains the higher value for both defect categories. The difference is especially pronounced for missing-hole detection. The short-defect task is more difficult for both methods, and the reported values are lower than those for missing holes.

### 7.2 Mask R-CNN detection and segmentation AP

The paper separately reports Mask R-CNN detection and segmentation results in Table 11.

| Defect category | Detection AP | Segmentation AP |
|---|---:|---:|
| Missing hole | 82.20% | 79.30% |
| Short | 55.79% (approximately 55.80% in the table) | 51.88% (approximately 51.90% in the table) |

The paper also reports AP at particular IoU thresholds:

| Defect category | Metric | AP at IoU 0.50 | AP at IoU 0.75 |
|---|---|---:|---:|
| Missing hole | Detection | 100% | 97.6% |
| Missing hole | Segmentation | 100% | 97.6% |
| Short | Detection | 94% | 55.1% |
| Short | Segmentation | 94% | 48.3% |

The marked reduction for shorts at IoU 0.75 indicates that accurately matching the boundaries/locations of these defects is more difficult under the stricter overlap criterion. The results also show that segmentation is more challenging than detection for shorts in the reported evaluation.

### 7.3 Training and inference information

The paper reports Mask R-CNN training times of 405 seconds for Dataset 1 (missing holes) and 379 seconds for Dataset 2 (shorts). Single-image inference with Detectron2 is reported as below one second.

The hardware configuration is reported as an Intel Xeon 2-vCPU environment with 13 GB RAM and an NVIDIA Tesla K80 GPU with 12 GB VRAM. The paper does not provide an equally detailed, directly comparable YOLOv8 inference-time result in the reported comparison. Therefore, the paper does not establish a complete speed-versus-accuracy comparison between the two models.

## 8. Main findings and interpretation

The authors conclude that Mask R-CNN performs better than YOLOv8 for the selected missing-hole and short-defect tasks. Its instance-segmentation capability is useful for representing defect regions and their boundaries. Missing-hole detection achieves stronger results than short-defect detection. Short defects remain difficult, with lower AP values and a substantial decline at the stricter IoU 0.75 threshold.

The custom H-shaped annotation method is a notable part of the work because the authors found their initial short-defect annotation approach unsatisfactory. The paper therefore highlights that annotation design and defect geometry can influence the quality of a PCB inspection pipeline, not just the choice of neural-network architecture.

## 9. Advantages of the paper

The paper provides a direct experimental comparison between Mask R-CNN and YOLOv8 for two PCB defect categories and reports quantitative performance using mAP/AP, IoU, precision and recall-related evaluation, along with visual predictions, confusion matrices and loss analysis. It investigates instance segmentation in addition to detection, which allows defect regions and boundaries to be represented. The authors also describe a task-specific H-shaped annotation strategy for shorts and provide information about the imaging setup, dataset partitions, Mask R-CNN configuration, training duration and inference time.

## 10. Disadvantages, limitations and evaluation gaps

### 10.1 Limitations acknowledged or discussed by the authors

The authors identify short-defect detection as an area requiring further improvement and discuss false positives and false negatives. They propose investigating alternative short-defect annotation strategies. They also identify the limited dataset size as a concern and propose using DG-GAN to generate high-quality, diverse defect images. Future work includes constructing a custom dataset covering all defect types defined by ECSS-Q-ST-70-38C for aerospace use and testing the OpenMMLab segmentation framework.

### 10.2 Additional critical observations from the reported study

The experiments cover only two of the six defect categories present in the original HRIPCB dataset. The task-specific datasets are small, containing 95 missing-hole images and 96 short images, with validation sets of only 15 images each. PCB 8 and PCB 9 are excluded because of annotation complexity, so performance on those complex examples is not established. A separate independent test dataset is not documented, and generalization across unseen PCB designs is not specifically demonstrated. The YOLOv8 configuration and computational comparison are also not described with the same level of detail as Mask R-CNN. The paper does not report variability across repeated independent training runs or a statistical analysis of run-to-run variation. Finally, the experiments do not demonstrate deployment on a live production line or establish real-time throughput under production conditions.

These are observations about the evidence reported in the paper; they should be framed as missing or limited evaluation evidence, not as proof that either model necessarily fails in those settings.

## 11. Relevance to our proposed PCB inspection research

Our project direction is a **multi-agent framework for neural-network-based automated anomaly inspection in PCBs**, with specialized agents. The paper is relevant as a conventional deep-learning PCB inspection baseline because it illustrates how task-specific models, carefully designed annotations and detection/segmentation metrics can be used to inspect PCB defects.

The following lessons can inform our research planning:

1. **Do not restrict evaluation to only two defect types without justification.** The paper's focus on missing holes and shorts leaves the other HRIPCB categories unexamined. Our evaluation should be aligned with the defect categories and dataset actually selected for our project.
2. **Treat difficult defects and complex layouts as explicit evaluation cases.** The exclusion of PCB 8 and PCB 9 highlights the importance of reporting how the method handles complex annotations and difficult PCB samples.
3. **Evaluate localization and defect-region quality separately.** Detection metrics alone may not describe how accurately a model captures defect boundaries. Segmentation or localization quality should be measured when supported by the chosen task and annotation format.
4. **Design annotation rules carefully.** The H-shaped short-defect annotation shows that the representation of a defect can affect training and evaluation. Annotation guidelines should be consistent, reproducible and suitable for each defect category.
5. **Use an independent test set and test generalization.** The paper's documented train/validation setup motivates a clearly separated test set and, where feasible, evaluation on PCB designs not used during training.
6. **Report computational efficiency fairly.** Compare inference latency, throughput, memory use and hardware conditions for all methods under the same measurement protocol.
7. **Make the multi-agent contribution measurable.** Since our research direction includes specialized agents, the evaluation should distinguish the performance of individual components from that of the integrated framework. Any claimed benefit from coordination should be demonstrated through controlled comparisons and ablation experiments.

**Important distinction:** The paper itself does not propose or evaluate a multi-agent architecture. It compares standalone deep-learning inspection algorithms. A multi-agent inspection workflow is therefore a possible direction for our research, not a technique adopted from this paper.

## 12. Research gaps that this paper helps identify

| Research gap suggested by this paper | Why it matters for further work |
|---|---|
| Limited defect-category coverage | Only missing holes and shorts are investigated, leaving the other HRIPCB defect types outside the experiment. |
| Small task-specific datasets | The image counts and validation-set sizes limit the breadth of the reported evaluation. |
| Handling complex PCB examples | Two PCBs are excluded because of annotation complexity, leaving those difficult cases unevaluated. |
| Independent testing and generalization | An independent test set and tests across unseen PCB designs are not documented. |
| Short-defect localization quality | Short-defect AP is lower, especially at IoU 0.75, indicating difficulty with stricter localization/segmentation overlap. |
| Comparable computational benchmarking | Detailed, equivalent inference-time and resource measurements for both models are not provided. |
| Integrated inspection architecture | The study evaluates individual algorithms rather than coordinated specialized inspection agents. |

These gaps can help motivate questions for our own study, but a final research gap must be established by comparing multiple relevant papers rather than relying on this single reference.

## 13. What we can adopt, improve or avoid

| Aspect | Lesson for our project |
|---|---|
| Dataset preparation | Establish clear category definitions, annotation rules and reproducible train/validation/test splits. |
| Annotation | Consider defect-specific annotation geometry where it represents the physical defect more accurately; validate consistency between annotators where applicable. |
| Model evaluation | Report class-wise precision, recall, AP/mAP and localization quality, selecting metrics appropriate to the task. |
| Segmentation | Use segmentation evaluation when pixel-level defect boundaries are part of the intended output and suitable masks are available. |
| Test protocol | Reserve an independent test set and consider a PCB-design-wise split to assess generalization. |
| Difficult samples | Retain and separately report complex samples instead of silently excluding them; explain any unavoidable exclusions. |
| Efficiency | Benchmark all candidate methods with consistent hardware, image size, batch size and timing procedures. |
| Multi-agent design | Evaluate each specialized agent and the integrated system, and quantify whether coordination improves inspection quality or operational efficiency. |

## 14. Overall assessment

This paper is a useful reference for conventional deep-learning-based PCB defect detection and instance segmentation. It provides an applied comparison of Mask R-CNN and YOLOv8, details a custom annotation strategy for shorts and reports that Mask R-CNN achieves higher mAP50–95 values on the two evaluated defect types. Its strongest relevance to our work lies in dataset preparation, annotation design, defect-wise evaluation and the importance of testing difficult cases.

Its experimental scope is limited by the small task-specific image sets, evaluation of only two defect categories, exclusion of two complex PCBs and the absence of a documented independent test set or comprehensive deployment benchmark. It does not study multi-agent inspection. Consequently, it can serve as a baseline/reference for individual detection and segmentation methods, while our proposed multi-agent framework would need its own design, implementation and controlled experimental evidence.

## 15. Quick reference summary

| Item | Summary |
|---|---|
| Main objective | Compare Mask R-CNN and YOLOv8 for PCB defect inspection. |
| Dataset | HRIPCB-derived subsets. |
| Defects evaluated | Missing holes and shorts. |
| Number of images | 95 missing-hole images and 96 short images; 80/15 and 81/15 train/validation image splits, respectively. |
| Annotation tool | LabelMe, JSON masks; reported instance split: 338/53 for missing holes and 324/50 for shorts (train/validation). |
| Notable annotation method | H-shaped annotation for shorts: two wings and one bridge. |
| Mask R-CNN backbone | ResNet-50 with ImageNet-pretrained weights. |
| Mask R-CNN framework | Detectron2. |
| Main reported result | Mask R-CNN mAP50–95: 0.798 for missing holes and 0.519 for shorts; YOLOv8: 0.261 and 0.399, respectively. |
| Main challenge | Short-defect detection/localization. |
| Author-discussed future work | Improve short annotation, DG-GAN data generation, broader custom dataset and OpenMMLab segmentation. |
| Relevance to our research | Baseline reference for detection/segmentation, annotation, evaluation and dataset limitations; not a multi-agent study. |

## 16. Reference

Calabrese et al. (2025). “Application of Mask R-CNN and YOLOv8 algorithms for defect detection in printed circuit board manufacturing.” *Discover Applied Sciences*, 7, 257. https://doi.org/10.1007/s42452-025-06641-x

---

*Prepared as a project literature-review note from the paper and the paper-specific analysis. All numerical results above are reported values from the study; analytical observations and proposed implications for our project are explicitly distinguished from the authors' own claims.*
