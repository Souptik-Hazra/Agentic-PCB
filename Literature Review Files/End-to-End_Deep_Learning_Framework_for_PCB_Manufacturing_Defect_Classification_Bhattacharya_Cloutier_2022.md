# End-to-End Deep Learning Framework for Printed Circuit Board Manufacturing Defect Classification

## 1. Paper Details

| Field | Details |
|---|---|
| **Title** | *End-to-end deep learning framework for printed circuit board manufacturing defect classification* |
| **Authors** | Abhiroop Bhattacharya and Sylvain G. Cloutier |
| **Year** | 2022 |
| **Journal** | *Scientific Reports*, volume 12, article 12559 |
| **Publisher** | Nature Portfolio / Springer Nature |
| **DOI** | [10.1038/s41598-022-16302-3](https://doi.org/10.1038/s41598-022-16302-3) |
| **Received / accepted** | 13 April 2022 / 7 July 2022 |
| **Institution stated** | Department of Electrical Engineering, École de technologie supérieure, Montreal, Canada |
| **Research objective** | To develop an end-to-end, single-stage object-detection framework for detecting, classifying and localising multiple manufacturing defects on bare-board PCBs, with particular emphasis on low-resolution images and a comparatively small model. |

**Scope note.** This review is based on the supplied 13-page article. The authors refer to supplementary information for detailed hyperparameters and an extended analysis of their proposed AIoU loss; that supplementary material was not part of the uploaded PDF. Those details are therefore identified as unavailable rather than reconstructed.

## 2. Problem Statement

PCB fabrication defects can cause immediate electrical failure or latent reliability problems. The paper discusses defects originating in processes such as etching and plating, including excess or missing copper, shorts, spurs, missing holes, open circuits and mouse bites. Tooling faults and process conditions can also introduce defects such as mis-registration, dirt contamination and air bubbles (pp. 1–2).

Conventional PCB inspection creates several operational difficulties:

- **Manual inspection and rework:** visual inspection is labour-intensive, costly and introduces latency into manufacturing.
- **Batch inspection:** inspecting samples in batches can allow defective boards to proceed further through production, which conflicts with the Zero Defect Manufacturing (ZDM) objective.
- **Contact-based testing:** flying-probe techniques can detect electrical shorts and open circuits, but may miss potential defects such as spurious copper or burrs.
- **Increasing circuit complexity:** denser boards make inspection more challenging and expensive.
- **High-resolution equipment costs:** optical inspection can require expensive imaging equipment, limiting adoption by smaller-scale production operations.

The authors therefore seek to improve Automatic Optical Inspection (AOI) using deep learning. Their target is not merely image-level classification: the model must identify multiple defects in one image, predict their defect categories and localise them with bounding boxes. The study also investigates whether this can be accomplished with low-resolution inputs and fewer model parameters than the compared alternatives (pp. 2–4).

## 3. Dataset

### 3.1 Dataset identity and source

The experiments use the public **HRIPCB dataset**, cited in the paper to Huang et al. (2020). The article states that the dataset is available through the PKU-Market-PCB repository:

- Repository URL reported by the paper: http://robotics.pkusz.edu.cn/resources/dataset/
- Dataset citation: Huang, W., Wei, P., Zhang, M. & Liu, H., “Hripcb: A challenging dataset for PCB defects detection and classification,” *Journal of Engineering* (2020), DOI: [10.1049/joe.2019.1183](https://doi.org/10.1049/joe.2019.1183).

### 3.2 Dataset characteristics

| Property | Information reported in the paper |
|---|---|
| Dataset | HRIPCB |
| Total labelled images | 1,386 |
| PCB board images forming the source basis | 10 |
| Defect families | 6 |
| Defect categories | Missing hole, mouse bite, open circuit, short, spur, spurious copper |
| Annotation format supplied | XML |
| Format used by the experimental model | TXT |
| Dataset availability | PKU-Market-PCB repository |

The paper says that the 1,386 labelled images are based on 10 different PCB board images augmented using six defect types. It does **not** provide, in the supplied article, a per-class image count, a per-board image count, an annotation-instance count or a class-frequency distribution. It also does not explain the exact annotation-conversion script or describe a separate manual annotation procedure. Figure 4 (p. 6) shows annotated extracted defect contours (EDCs) from the dataset.

### 3.3 Data split

The authors divide the dataset into three subsets:

| Subset | Proportion | Approximate image count if applied to 1,386 images |
|---|---:|---:|
| Training | 70% | 970 |
| Validation | 20% | 277 |
| Test | 10% | 139 |

The counts in the right-hand column are arithmetic approximations, not counts reported by the authors. The paper gives the split percentages but does not state the exact integer counts or explain whether the split is stratified by defect class or grouped by original PCB board. It is therefore not possible to confirm from this article whether images derived from the same original board are kept within one partition. This is an important reproducibility and potential data-leakage question for a dataset derived from only 10 PCB board images.

### 3.4 Preprocessing and image resolution

The article reports the following processing:

1. The supplied XML defect labels are converted to TXT format to meet the requirements of the experimental implementation.
2. Bicubic sampling/downsampling is used to generate low-resolution images. The authors state that the high-resolution images are also generated using the same method, although the paper does not spell out the exact target dimensions or the complete image-resizing protocol in the main article.
3. The low-resolution and high-resolution conditions are evaluated separately.

The precise pixel dimensions of the high- and low-resolution experimental inputs are not specified in the supplied article text. Figure 1 is an explanatory diagram of a general YOLO network and displays an illustrative 448 × 448 × 3 input; it should **not** be treated as definitive evidence that every experiment in this study used that exact input size.

## 4. Methodology

### 4.1 Overall inspection workflow

The intended AOI deployment pipeline is illustrated in Figure 3 (p. 5):

**Bare-board PCB → AOI camera → image-capture device/card → processing unit running the proposed model → defect detections.**

The processing unit is intended to detect, classify and localise multiple defects in a bare-board PCB. The model produces defect locations, categories and associated probability scores. The paper describes this as a real-time-oriented AOI architecture, but the experiments reported in the article are model experiments on the HRIPCB dataset rather than a documented production-line deployment.

### 4.2 Detection-model background and baselines

The study compares the proposed method with YOLOv3, YOLOv5m, YOLOv5s, RetinaNet and Faster R-CNN configurations.

**YOLO.** The article describes the usual backbone–neck–head structure. The backbone extracts image features, the neck combines features, and the head predicts object classes and bounding-box coordinates. YOLO is a single-stage detector.

**YOLOv5.** The paper describes YOLOv5 as using a Cross Stage Partial (CSP) backbone, a PANet neck and an anchor-based detection head. The head produces class probabilities, object scores and bounding boxes. The article discusses Leaky-ReLU in hidden layers and Sigmoid at the output.

**Faster R-CNN.** This two-stage detector uses a Region Proposal Network (RPN) to propose candidate regions, followed by a detector/classifier and bounding-box regressor. The article describes anchor-based proposals, foreground/background assignment, ROI pooling and bounding-box regression. The main high-resolution comparison uses ResNet50 with a Feature Pyramid Network (FPN). The experiment table also includes a MobileNetv2-backed Faster R-CNN result.

**RetinaNet.** The paper describes a ResNet/FPN-style backbone with separate classification and regression subnetworks and focal loss for classification. The FPN combines bottom-up and top-down feature pathways to represent objects at multiple scales.

These descriptions provide context for the benchmarks. They are not all components of the proposed model.

### 4.3 Proposed network architecture

The proposed network is described as a **variation of YOLOv5 combining convolutional neural networks (CNNs) and Transformers** (pp. 4–5). Figure 2 (p. 5) presents its backbone, neck and head.

- **Backbone:** the diagram shows successive convolutional and C3 stages at progressively reduced spatial scales. The final backbone stages include a **C3TR** block (the C3/Transformer component) and an **SPPF** block. The CNN feature maps encode local geometrical information such as key points, lines and basic patterns.
- **Transformer integration:** the Transformer is incorporated into the backbone feature-extraction path, at the deep end of the backbone before the neck, rather than being described as a separate stand-alone model. The article says it processes feature maps generated by the CNN and supplies multi-level global information to enlarge the effective receptive field and model long-range dependencies.
- **Neck / feature fusion:** Figure 2 shows upsampling, concatenation and C3 processing to combine feature maps from different backbone scales. The authors compare PANet, FPN and BiFPN neck designs. Table 1 reports both PANet and BiFPN results; the discussion prefers PANet despite BiFPN's slightly higher overall mAP, citing the intended deployment trade-off and PANet's better spurious-copper result.
- **Detection head:** three convolutional detection outputs are shown, at feature-map scales labelled 1/8, 1/16 and 1/32 in Figure 2. The head predicts defects at multiple scales.

The paper motivates this hybrid design by the complementary properties of CNNs and Transformers: CNNs represent local structures, while the Transformer module supplies global dependency information. The authors argue this combination helps model long dependencies and learn scale- and shift-invariant local representations, including for difficult defect categories. The main article does not give a complete layer-by-layer tensor specification or all implementation hyperparameters; it directs readers to supplementary information for detailed model comparisons and hyperparameters.

The article does not provide every layer-level implementation detail in the main text. It explicitly directs readers to supplementary information for a comparison of models and detailed hyperparameters.

### 4.4 Backbone, neck and activation experiments

The authors report the following component exploration:

| Component | Configurations or choices examined | Reported outcome |
|---|---|---|
| YOLOv5s backbone | ResNet50, GhostNet and CSP backbone experiments | CSP gave the optimal results |
| Neck | BiFPN, FPN and PANet | BiFPN yielded a small mAP increase; PANet was preferred by the authors for the overall deployment trade-off and better spurious-copper result |
| Activation | ReLU, Leaky-ReLU, Mish and Swish | Swish performed best in the reported comparison |
| Optimizer | SGD, Adam and AdamW | SGD consistently gave the best results |
| Bounding-box regression loss | GIoU, DIoU and CIoU; proposed AIoU also discussed | CIoU significantly outperformed the other plotted losses; AIoU is described but its detailed evaluation is deferred to supplementary information |

There is a minor wording inconsistency in the article: the methodology section says Swish performs better than Mish, ReLU and Leaky-ReLU, while the Figure 8 caption says Mish brings a significant improvement and Swish yields the best improvement. The chart itself shows the best reported result for Swish. This review follows the figure and the overall conclusion that Swish is the best of the compared activations.

### 4.5 Data augmentation

The proposed model uses a combination of:

- HSV augmentation;
- translation;
- rotation;
- MixUp;
- Mosaic.

The paper explains Mosaic as combining four training images into one image, helping the model learn objects at different scales. It also describes CutMix and image occlusion as augmentation techniques in the background discussion, but the explicit list of augmentations used by the proposed model is HSV, translation, rotation, MixUp and Mosaic. CutMix and image occlusion should not be assumed to have been used in the final training configuration.

The authors report that removing all augmentation reduces overall mAP to 84.7% and spur average precision to 73.6%. Removing HSV augmentation reduces spur detection precision by 7%. Removing Mosaic has little impact on overall precision but slightly reduces performance for spur and spurious copper.

### 4.6 Optimisation and training procedure

The paper states:

1. Dataset partitioning uses 70% training, 20% validation and 10% test.
2. Bicubic sampling is used to create low-resolution inputs.
3. SGD is used for most experiments; Adam and AdamW are also tested.
4. Hyperparameters are fine-tuned for each model.
5. A genetic algorithm-based method is used to tune the proposed model's hyperparameters.
6. The proposed model uses the stated image augmentations.
7. Training curves show convergence within 100 epochs for low-resolution images.

The main article does not state the complete numerical learning-rate schedule, batch size, weight decay, optimizer momentum, random seed, exact genetic algorithm search space or exact per-run settings. It says that detailed model hyperparameters are included in supplementary information. Those values should be consulted before attempting exact reproduction.

## 5. Experimental Setup and Evaluation

### 5.1 Environment

| Item | Reported setup |
|---|---|
| GPU | NVIDIA Tesla T4 |
| Deep-learning framework | PyTorch |
| Detection implementation | Ultralytics YOLOv5 implementation |
| Dataset | HRIPCB |
| Image conditions | High-resolution and low-resolution |
| Main optimiser | SGD |
| Proposed model hyperparameter tuning | Genetic algorithm-based approach |

The article does not report the CPU, host RAM, operating system, exact PyTorch version number, CUDA version, training batch size, inference latency, frames per second, power consumption or measured throughput. It consequently does not provide a direct latency benchmark proving a production-line real-time rate. The paper identifies the software as PyTorch and the Ultralytics YOLOv5 implementation, and its reference list identifies the YOLOv5 release as v6.0; however, the main experimental description does not provide a full environment lockfile or exact software build configuration.

### 5.2 Evaluation metrics

The authors use object-detection metrics:

- **Intersection over Union (IoU):** area of overlap divided by area of union between predicted and ground-truth boxes.
- **Precision:** TP / (TP + FP).
- **Recall:** TP / (TP + FN).
- **mAP@0.5:** mean Average Precision at IoU threshold 0.50.
- **mAP@0.5:0.95:** mAP averaged over IoU thresholds from 0.50 through 0.95 in increments of 0.05.

The paper describes mAP as the principal object-detection performance measure. It also includes model parameter counts and training epochs in the benchmark table. It does not report a separate classification accuracy, F1-score, confusion matrix, per-image inference latency or FPS in the supplied article.

### 5.3 Overall benchmark results

**Table 1 values transcribed from page 7:**

| Method | Resolution | Epochs | Parameters (M) | mAP@0.5 (%) | mAP@0.5:0.95 (%) |
|---|---:|---:|---:|---:|---:|
| Faster R-CNN – ResNet FPN | High | 10 | 23.59 | 96.7 | 51.5 |
| Faster R-CNN – MobileNetv2 | High | 10 | 2.26 | 41.8 | 12.4 |
| RetinaNet | High | 10 | 36.4 | 93.1 | 44.7 |
| YOLOv3 | Low | 100 | 61.5 | 92.5 | 44.2 |
| YOLOv5m | Low | 200 | 20.8 | 94.9 | 48.5 |
| YOLOv5s | Low | 100 | 7.02 | 94.5 | 48.1 |
| Proposed model – BiFPN | Low | 100 | 7.06 | **98.3** | **54.1** |
| Proposed model – PANet | High | 100 | 7.02 | 96.8 | 49.5 |
| Proposed model – PANet | Low | 100 | 7.02 | 98.1 | 53.8 |

The paper states that the reported experimental results are averages of multiple experiments. It does not report the number of repetitions, standard deviations or confidence intervals in the main article.

**Interpretation and comparison cautions:** the best low-resolution result in Table 1 is the proposed BiFPN variant at 98.3% mAP@0.5 and 54.1% mAP@0.5:0.95. The proposed PANet variant—the configuration the authors later prefer in the discussion—has 98.1% and 53.8%, respectively. Both outperform the YOLOv5m low-resolution baseline in the table. The article's abstract and conclusion highlight the PANet result of 98.1%, so the two proposed variants must not be conflated. The table also compares models trained for different epoch counts (for example, YOLOv5m: 200; proposed models: 100) and, for some rows, different resolutions. The authors describe the results as averages of multiple experiments and state in the discussion that the 3.2% gain is achieved for the same duration of training, but the main article does not define that duration or report wall-clock training times. Thus, equal epoch counts or equal compute budgets cannot be assumed. The abstract gives 20.08M parameters for YOLOv5m, whereas Table 1 and the discussion give 20.8M; this is an internal numerical inconsistency in the paper. The table value (20.8M) is retained in this review's benchmark transcription.

### 5.4 Per-defect results

**Table 2 values transcribed from page 8; all are mAP at IoU = 0.50:**

| Method | Missing hole (%) | Mouse bite (%) | Open circuit (%) | Short (%) | Spur (%) | Spurious copper (%) |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv3 | 99.1 | 91.2 | 92.1 | 97.3 | 81.4 | 93.8 |
| YOLOv5m | 99.5 | 92.3 | 91.6 | 97.4 | 91.3 | 97.1 |
| YOLOv5s | 98.8 | 95.1 | 97.4 | 96.3 | 88.5 | 90.5 |
| Proposed model – BiFPN | 98.9 | 97.5 | 99.5 | 99.5 | **98.3** | 95.9 |
| Proposed model – PANet | 98.4 | 97.2 | 99.5 | 99.5 | 96.9 | 96.8 |

The PANet model's per-class values are especially strong for open circuit and short (99.5% each), while the BiFPN variant records the highest spur result (98.3%). The proposed PANet result for spurious copper (96.8%) is below YOLOv5m (97.1%) but above YOLOv5s (90.5%). Thus, the proposed model does not win every class against every baseline.

### 5.5 Training and validation behaviour

Figure 5 (p. 7) plots training box loss, object loss and classification loss; validation equivalents; precision; recall; mAP@0.5; and mAP@0.5:0.95 over epochs. The authors state that the training and validation curves behave similarly and interpret this as evidence that the model does not overfit. They report that box and classification losses decrease sharply during approximately the first 50 epochs and then begin to saturate. The curves show convergence within 100 epochs for the low-resolution model.

**Important distinction:** the figure contains training and validation curves, whereas Table 1 presents the paper's benchmark results and the authors describe these as experimental averages. The article identifies the 98.1% result as being on test samples in the abstract, but does not provide a separate detailed per-split results table. The exact test-set count and per-split metrics are not stated.

### 5.6 Qualitative comparison

Figure 6 (p. 8) shows one bare-board PCB example with two spur defects. YOLOv3 fails to detect both spurs; YOLOv5s predicts an additional incorrect defect; and the proposed model identifies the two correct spur defects. This is a qualitative illustration of a difficult defect class, not a substitute for a larger independent field evaluation.

### 5.7 Ablation studies

| Ablation component | Reported observation |
|---|---|
| Remove Mosaic | Little change in overall precision; slight reduction for spur and spurious copper |
| Remove HSV augmentation | Approximately 7% decrease in spur detection precision |
| Remove scale augmentation | Marginal effect on overall precision |
| Remove all augmentation | Overall mAP falls to 84.7%; spur average precision falls to 73.6% |
| Replace PANet with BiFPN | Overall mAP increases by approximately 0.2 percentage points; spur result increases by 1.4 points; slight increase in compute parameters |
| Activation comparison | Swish gives the best reported mAP among ReLU, Leaky-ReLU, Mish and Swish |
| Regression loss comparison | CIoU outperforms GIoU and DIoU in the displayed comparison |
| Remove Transformer | Overall accuracy decreases by around 3.4%; spur mAP decreases by around 9.8% and spurious-copper mAP by around 5.4% relative to the stated YOLOv5s comparison |

Figure 7 (p. 9) is a waterfall chart for the BiFPN model: it starts at YOLOv3 (92.5%), then shows +2.4 for YOLOv5m, −0.5 for YOLOv5s, +2.3 for Transformer model changes, +1.4 for fine-tuning and +0.2 for BiFPN, ending at 98.3%. These are the chart's displayed incremental contributions and should be read as the authors' ablation presentation, not as independent experiments that can automatically be added to every other configuration. Figure 8 (p. 9) shows the activation comparison: ReLU 94.1%, Leaky-ReLU 94.6%, Mish 95.4% and Swish 98.1% mAP@0.5. Its caption says Mish yields a significant improvement but explicitly identifies Swish as the best improvement. Figure 9 (p. 10) compares GIoU, DIoU and CIoU: the plotted mAP@0.5 values are 94.5%, 94.9% and 98.1%, respectively; the corresponding mAP@0.5:0.95 values are 48.1%, 49.1% and 53.8%.

The article also introduces a proposed regression loss called **AIoU**, intended to optimise bounding-box height and width. Its detailed analysis is said to be in supplementary information, so its exact formula and quantitative comparison cannot be established from the supplied PDF.

### 5.8 Model properties comparison

Table 3 (p. 11) presents a qualitative comparison:

| Model | Rapid | Lightweight | Accuracy and diversity | Low resolution |
|---|:---:|:---:|:---:|:---:|
| Proposed model | ✓ | ✓ | ✓ | ✓ |
| YOLOv5m | ✓ | — | ✓ | — |
| YOLOv3 | ✓ | — | — | — |
| Faster R-CNN | — | — | ✓ | — |

These are the authors' qualitative labels. The table does not provide numerical speed or latency measurements.

## 6. Findings and Conclusions

### 6.1 Main findings

1. The proposed CNN–Transformer YOLOv5 variation detects, classifies and localises multiple defects on low-resolution bare-board PCB images.
2. The proposed PANet model reaches 98.1% mAP@0.5 and 53.8% mAP@0.5:0.95, using 7.02 million parameters.
3. The proposed BiFPN variant reaches 98.3% mAP@0.5 and 54.1% mAP@0.5:0.95, using 7.06 million parameters.
4. The PANet configuration improves mAP@0.5 by 3.2 percentage points over YOLOv5m (98.1% versus 94.9%).
5. For spur detection, the proposed PANet model reaches 96.9%, compared with 91.3% for YOLOv5m. The BiFPN variant reaches 98.3%.
6. The model uses substantially fewer parameters than the larger Faster R-CNN–ResNet FPN and YOLOv5m configurations cited by the authors.
7. The ablation studies indicate that the Transformer module, data augmentation, activation choice and bounding-box regression loss contribute materially to performance.

### 6.2 Authors' conclusions

The authors argue that integrating deep-learning models into fully automated AOI tools could improve early PCB defect detection, productivity and manufacturing cost. They connect the framework to Zero Defect Manufacturing: a reliable detection system could support process adjustments and help identify the origin of defects rather than only sending failed boards for manual rework.

The authors explicitly identify two future directions:

- Evaluate the method on **out-of-distribution samples**, because the present approach assumes training and test samples come from the same distribution.
- Extend the approach from **single-layer bare-board PCBs** to **multi-layer PCBs**.

The paper frames productivity gains, cost reductions and in-process adjustments as potential outcomes. It does not report a measured factory deployment or a quantified yield improvement.

## 7. Advantages

The study presents a complete and clearly motivated AOI-oriented object-detection framework that combines CNN-derived local features with Transformer-based global dependencies, while retaining a single-stage detection pipeline. Its key practical strength is the high reported detection performance on low-resolution inputs with approximately 7.02 million parameters, making the approach attractive where imaging and compute resources are constrained. It evaluates multiple established detectors on the same stated dataset, reports both overall and per-defect mAP, and includes useful ablation studies of augmentation, neck design, activation functions, regression losses and the Transformer module. The use of bounding-box localisation, class labels and confidence scores is operationally more informative than an image-level pass/fail label for inspection and rework workflows. The study also makes the HRIPCB dataset and its source repository identifiable, and its figures help communicate both the network design and the intended AOI workflow.

## 8. Disadvantages and Limitations

**Author-acknowledged limitations:** the authors state that the model assumes training and test data are drawn from the same distribution, and they identify out-of-distribution performance as future work. Their experiments cover only single-layer bare-board PCBs; multi-layer boards are left for future investigation. **Critical observations from the supplied article:** the dataset is based on only 10 original PCB board images, although the authors use 1,386 labelled images after augmentation; without a stated board-wise split protocol, it is unclear whether near-related images can occur across training, validation and test partitions. The paper does not give exact per-class image counts, exact image resolutions, full training hyperparameters in the main article, split counts, repeated-run variance or confidence intervals. The reported 98% range mAP values therefore need cautious interpretation until the split strategy and run variability can be independently verified. The benchmark table uses different epoch counts and image resolutions across methods, which complicates perfectly controlled comparison. The article does not report FPS, per-image inference latency, memory use or an actual production-line trial, despite discussing real-time and high-speed manufacturing use. It also does not quantify yield improvement, false-reject cost, missed-defect cost or manufacturing return on investment. Finally, the proposed AIoU loss is not fully inspectable from the uploaded article because its details are deferred to supplementary material.

## 9. Research Gaps

The following gaps are either explicitly acknowledged in the article or arise as bounded critical observations from its experimental design.

### 9.1 Explicitly identified by the authors

- **Distribution shift and generalisation:** test performance under changes in imaging conditions, board types, production lines or other data distributions is not established.
- **Multi-layer PCB inspection:** the experiments only cover single-layer bare-board PCBs.
- **Manufacturing process feedback:** the paper discusses the possibility of identifying defect origins and adjusting process conditions, but does not experimentally demonstrate a complete causal/process-diagnosis feedback loop.

### 9.2 Additional gaps suggested by the reported study

- **Board-independent evaluation:** the dataset is based on 10 original boards. A board-wise or source-board-wise held-out test would better establish generalisation to previously unseen PCB layouts.
- **Broader external validation:** results on another independently collected PCB dataset and real AOI camera data would strengthen evidence beyond HRIPCB.
- **Rare and difficult defects:** class-wise performance varies, and spurious copper is not the best-performing class for the PANet model. More diverse samples and targeted evaluation of difficult defects are warranted.
- **Unknown and novel anomalies:** the proposed supervised detector predicts six known categories. The paper does not evaluate how it handles previously unseen defect types or unusual non-defect variations.
- **Uncertainty and calibration:** probability scores are mentioned, but calibration, confidence reliability and threshold selection are not evaluated.
- **Quantified deployment performance:** no FPS, latency, throughput, resource profile or industrial validation is reported in the article.
- **Human-in-the-loop review:** the paper discusses the usefulness of outputs to rework technicians but does not test technician interaction, review decisions or feedback-based model improvement.
- **Decision support and process diagnosis:** defect detection is demonstrated, but mapping detections to manufacturing causes, severity, repair recommendations or process-control actions remains open.
- **Reproducibility:** exact split indices, board-level grouping, per-class sample counts, complete hyperparameters and run-to-run uncertainty are not provided in the main paper.

These gaps are research opportunities, not claims that the authors attempted and failed to solve each problem.

## 10. Relevance to Our Project

**Project direction:** *A Multi-Agent Framework for Neural Network-Based Automated Anomaly Inspection in Printed Circuit Boards (PCBs).* The following points are possible design considerations informed by this paper; they do not prescribe a final architecture.

### 10.1 What can be adopted or investigated

- **Detection and localisation as a core capability:** the paper demonstrates the usefulness of producing defect class, bounding box and confidence score together. These outputs could serve as structured evidence for later analysis or coordination.
- **Hybrid local/global feature modelling:** the reported CNN–Transformer combination is a candidate to study for defects where local copper geometry and broader board context both matter.
- **Multi-scale feature fusion:** the PANet/BiFPN comparison suggests that neck design affects both overall and class-specific performance. Both may be candidates for controlled comparison rather than assuming one is universally superior.
- **Low-resolution robustness:** low-resolution performance is a useful experimental objective where acquisition cost and inference constraints matter.
- **Ablation-driven validation:** the paper's component ablations provide a useful model for evaluating whether a proposed component genuinely improves defect detection.
- **Class-wise reporting:** the six defect categories and per-class mAP table offer a reference for reporting performance beyond a single overall score.
- **Inspection-oriented outputs:** defect coordinates, category and confidence can be represented as evidence records that a larger system can inspect, aggregate or present.

### 10.2 What our project could improve or investigate

- **Generalisation protocol:** use explicitly documented board-wise partitions where possible, so related captures or augmentations of one original board do not leak across splits. Include an independent board-level or external test set if data availability permits.
- **Novel anomaly handling:** evaluate the gap between known-class supervised detection and anomaly inspection when the defect is not one of the training labels. This could be studied as a complementary capability rather than assuming a six-class detector solves open-set anomaly detection.
- **Multi-agent coordination:** investigate whether separate responsibilities—such as image-level quality checks, detector execution, evidence verification, anomaly triage, explanation generation or escalation—actually improve reliability compared with a single-model pipeline. The paper itself is not multi-agent and does not validate such coordination.
- **Evidence-grounded explanations:** ensure any generated interpretation is tied to model detections, image regions and confidence values, rather than allowing a language-based component to invent defect findings.
- **Human review and auditability:** allow uncertain or conflicting cases to be flagged for manual inspection, and retain a traceable record of detections and downstream decisions.
- **Deployment measurements:** measure latency, throughput, memory and hardware requirements under realistic capture conditions instead of inferring real-time readiness from parameter count.
- **Process-level reasoning:** explore whether repeated defect patterns, board context and verified production metadata can support root-cause hypotheses. Such hypotheses would need separate validation; this paper does not demonstrate root-cause inference.

### 10.3 What should not be assumed from this paper

- It does not propose a multi-agent system, LLM-based reasoning, autonomous agents or agent communication.
- It does not establish that a Transformer-based detector will necessarily outperform other architectures on our dataset.
- It does not demonstrate open-set anomaly detection or detection of arbitrary unseen defect types.
- It does not validate multi-layer PCB inspection.
- It does not provide measured factory throughput or prove that the model is production-ready.

The strongest use of this paper for our work is as a reference for supervised PCB defect detection and localisation, hybrid CNN–Transformer modelling, low-resolution evaluation and disciplined ablation. The agentic layer, open-set handling, process reasoning and multi-agent orchestration remain separate research questions for our project.

## 11. Overall Assessment

This is a useful and technically relevant reference for supervised manufacturing-defect detection on bare-board PCBs. Its main contribution is an end-to-end YOLOv5-derived detector that combines convolutional features with a Transformer module and reports strong HRIPCB results on low-resolution images. The paper is particularly valuable because it reports per-class results and ablations, not just a headline metric, and it considers model size alongside detection accuracy.

Its empirical scope is narrower than its industrial motivation: the dataset is derived from 10 original board images, the split protocol is not described at board level, external distribution shift is not tested, and real-time production performance is not measured. The 98.1% PANet and 98.3% BiFPN mAP@0.5 results should therefore be treated as dataset-specific experimental results rather than proof of general industrial readiness.

For the proposed MCA research, the paper is a strong baseline/reference for the **neural inspection component**, but it does not address the distinctive multi-agent contribution. A defensible extension would test whether an orchestrated system can improve verification, uncertainty handling, anomaly triage, explainability or process-level decision support while retaining rigorous board-independent evaluation of the underlying inspection models.

## Source and page traceability

| Review content | Main article location |
|---|---|
| Title, authors, objective and headline performance | p. 1 |
| Manufacturing motivation, defect origins and inspection methods | pp. 1–2 |
| Related work and rationale for object detection | pp. 2–3 |
| YOLOv5, Faster R-CNN, RetinaNet and proposed hybrid architecture | pp. 3–4 |
| Proposed architecture diagram, AOI workflow and HRIPCB description | p. 5 |
| Metrics, split, bicubic sampling, optimisers and augmentation | p. 6 |
| Training/validation curves and overall benchmark table | p. 7 |
| Per-class benchmark, qualitative detections and augmentation/neck ablations | p. 8 |
| Architecture/activation ablations and regression-loss discussion | p. 9 |
| Transformer ablation and industrial discussion | p. 10 |
| Comparative property table, conclusion, limitations and data availability | p. 11 |
| Dataset citation and related references | p. 12 |
| Remaining references, author contributions and publication/licence details | p. 13 |

## Reference

Bhattacharya, A. & Cloutier, S. G. (2022). End-to-end deep learning framework for printed circuit board manufacturing defect classification. *Scientific Reports*, 12, 12559. https://doi.org/10.1038/s41598-022-16302-3

---

*Review prepared from the supplied 13-page PDF. Page numbers refer to the journal article's printed pagination. Values and descriptions are transcribed or paraphrased from that article; derived approximate split counts are explicitly labelled. Supplementary information was not included in the supplied source.*
