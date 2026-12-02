# Literature Review: Automated Defect Identification System in Printed Circuit Boards Using Region-Based Convolutional Neural Networks

## 1. Paper Details

| Field | Details |
|---|---|
| **Title** | Automated Defect Identification System in Printed Circuit Boards Using Region-Based Convolutional Neural Networks |
| **Authors** | Kavindu Denuwan Weerakkody, Rebecca Balasundaram, Efosa Osagie, and Jabir Alshehabi Al-Ani |
| **Publication year** | 2025 |
| **Journal** | *Electronics*, Volume 14, Article 1542 |
| **Publisher** | MDPI |
| **Publication date** | 10 April 2025 |
| **DOI** | [10.3390/electronics14081542](https://doi.org/10.3390/electronics14081542) |
| **Institution** | York St John University, UK |
| **Primary model** | Faster Region-Based Convolutional Neural Network (Faster R-CNN) with a ResNet-50 backbone |
| **Research objective** | To develop an automated PCB defect identification system that detects, localizes and classifies six specified PCB surface-defect categories using deep learning. |

### Research objective

The paper aims to reduce the time and inefficiency associated with manual PCB inspection and conventional automated optical inspection. It proposes a two-stage object-detection approach based on Faster R-CNN and ResNet-50, fine-tuned to identify six PCB defect categories. The intended output includes defect class labels, bounding boxes and confidence scores. The authors also describe a graphical application and a camera-based inspection setup to demonstrate a possible practical deployment workflow.

The paper's stated contributions are:
1. Implementation and fine-tuning of Faster R-CNN with a ResNet-50 backbone for six PCB defect classes.
2. Evaluation using accuracy, precision, recall and localization-related metrics, with comparison against Inception and ConvNeXt backbones.
3. Development of an automated inspection application and a deployment arrangement involving a Raspberry Pi and a remote server.

---

## 2. Problem Statement

PCB manufacturing requires accurate inspection because defects in conductive tracks, holes and copper regions can affect electrical connectivity and the reliability of the finished board. As PCB designs have evolved from simple single-layer boards to more complex multilayer structures, inspection has become more demanding. Manual inspection can be time-consuming and dependent on operator expertise, while conventional automated inspection approaches may be insufficient for consistently identifying and localizing defects.

The study focuses on six predefined PCB surface defects: Missing Holes, Mouse Bites, Open Circuits, Shorts, Spurs and Spurious Copper. The central technical problem is to identify the presence and category of these defects and localize them within PCB images.

The authors select a region-based object detector because defect identification requires both classification and spatial localization. Faster R-CNN uses a Region Proposal Network (RPN) to generate candidate regions and a second stage to classify the regions and refine their bounding boxes. ResNet-50 is used for hierarchical feature extraction.

An important scope distinction is that this is a **supervised, closed-set defect-detection system**. It is trained to recognize six known categories. The paper itself acknowledges that unknown anomalies outside those labels may not be recognized. It also notes that certain manufacturing problems, including misalignment and warping, may require geometric analysis, while some soldering defects are difficult to detect because of their small size, reflectivity and insufficient training data.

---

## 3. Dataset

### 3.1 Dataset source

The authors use the PCB defect dataset published on Kaggle:

- **Dataset:** PCB Dataset for Defects Detection and Classification
- **Kaggle source:** [akhatova/pcb-defects](https://www.kaggle.com/datasets/akhatova/pcb-defects)
- **Dataset reference cited by the paper:** Huang and Wei (2019)
- **Total images reported:** 1,386 PCB images

The paper states that images are associated with XML annotation files containing defect labels and bounding-box coordinates.

### 3.2 Defect classes and reported image counts

| No. | Defect class | Abbreviation | Images reported |
|---:|---|---|---:|
| 1 | Missing Holes | MH | 115 |
| 2 | Mouse Bites | MB | 115 |
| 3 | Open Circuits | OC | 116 |
| 4 | Shorts | — | 116 |
| 5 | Spurs | — | 115 |
| 6 | Spurious Copper | SC | 116 |
| | **Sum of the six counts listed in the paper** | | **693** |

**Important dataset-count qualification:** Although the paper reports a dataset containing 1,386 images, the six class counts explicitly listed in the methodology sum to 693. The article does not clearly reconcile the remaining 693 images with the six reported counts. The review therefore does not assume that the six listed counts represent the complete image inventory or infer an undocumented duplication arrangement.

### 3.3 Annotation format

Each image is associated with an XML annotation file. The annotations contain:
- Image/file information.
- Defect class labels, such as `Missing_hole` and `Mouse_bite`.
- Bounding-box coordinates: `xmin`, `ymin`, `xmax`, and `ymax`.

The paper represents a defect bounding box as:

```
B_i = (x_min, y_min, x_max, y_max, C)
```

where the four coordinate values define the top-left and bottom-right corners, and (C) is the class label.

### 3.4 Preprocessing and annotation handling

The described processing steps are:

1. Read the image and its corresponding XML annotation.
2. Extract defect labels and bounding-box coordinates.
3. Extract image width and height.
4. Normalize bounding-box coordinates relative to image dimensions.
5. Convert bounding boxes into tensor representations.
6. Map categorical defect labels to integer representations.
7. Handle annotation edge cases such as missing bounding boxes or coordinates outside the image boundary.
8. Convert images into PyTorch tensors, with pixel values scaled to the range [0, 1].

The paper gives the normalized coordinate representation as:

```
x_min_norm = x_min / W
y_min_norm = y_min / H
x_max_norm = x_max / W
y_max_norm = y_max / H
```

Here, (W) and (H) are the image width and height. The purpose described by the authors is to make box coordinates independent of the absolute image resolution.

### 3.5 Dataset split

The methodology states an **80:20 split**, assigning 80% of the images to training and 20% to testing. However, Algorithm 2 labels the 20% portion as a validation dataset. The results section separately reports an overall test set of 50 samples.

| Dataset portion | Reported allocation | Qualification |
|---|---:|---|
| Training | 80% | Stated in the methodology and training algorithm |
| Test or validation | 20% | The paper uses both terms for the 20% portion |
| Reported results test set | 50 samples | Explicitly stated in the Results and Discussion section |

The article does not give a fully reconciled split manifest, exact train/validation/test image counts, random seed, stratification procedure or an unambiguous explanation of how the 50-sample evaluation set relates to the stated 20% split. A separate validation set and independent test set are therefore **not established clearly by the report**.

### 3.6 Dataset limitations

The dataset description indicates relatively small per-class counts in the six categories listed. The article also identifies insufficient data and class imbalance as possible reasons for weak class-level performance. The paper does not provide a complete class-wise image inventory for all 1,386 images, nor does it document a separate external PCB dataset used for independent validation.

---

## 4. Methodology

### 4.1 Overall workflow

The overall workflow is illustrated in **Figure 2 (page 6)**. It contains a data-preprocessing stage, a model-training stage and an application/deployment stage.

The principal pipeline is:

1. Dataset acquisition.
2. Annotation parsing.
3. Data-frame/target preparation.
4. Dataset splitting.
5. Data augmentation and image transformation.
6. Faster R-CNN model initialization.
7. ResNet-50 feature extraction.
8. Region Proposal Network processing.
9. ROI feature processing, classification and bounding-box refinement.
10. Model evaluation using IoU and mAP, alongside classification metrics.
11. Integration with a graphical user interface and a camera/remote-server deployment arrangement.

The paper also presents a higher-level conceptual workflow in **Figure 1 (page 3)**, moving from manual inspection and traditional methods to an AI-driven PCB defect-detection system.

### 4.2 Model architecture: Faster R-CNN with ResNet-50

The principal detector is Faster R-CNN, a two-stage object-detection architecture.

**Stage 1 — Feature extraction and region proposals**

- The input PCB image is processed through the ResNet-50 backbone.
- ResNet-50 extracts hierarchical feature representations.
- Lower-level features represent edges, textures and basic shapes.
- Higher-level features represent more complex patterns.
- A Region Proposal Network (RPN) uses the feature maps to generate candidate regions likely to contain defects.
- Anchor classification and bounding-box regression are used in region proposal generation.

**Stage 2 — Region classification and localization refinement**

- Candidate regions are processed into fixed-size ROI features.
- The ROI head classifies a proposal into a defect category or background.
- Bounding-box regression refines the predicted spatial coordinates.
- The system produces class predictions, bounding boxes and confidence scores.

**Figure 4 (page 10)** illustrates the region-based detector structure, including the backbone, ROI processing, fully connected layers, object classification and bounding-box regression. The figure's region-proposal illustration uses the term selective search, whereas the proposed Faster R-CNN description identifies the RPN as the proposal mechanism. The paper's general Faster R-CNN explanation should be distinguished from the older R-CNN illustration embedded in that figure.

### 4.3 Backbone and initialization

The chosen backbone is ResNet-50, described as a 50-layer residual network. Its hierarchical features are used to represent PCB surface patterns and defects. The article describes initialization from pretrained weights and transfer of learned visual features to the PCB task. Table 2 identifies ImageNet as the pretraining source.

The output feature map is represented conceptually as:

```
F = f(I, θ)
```

where (I) is the input image, (	heta) represents learned network weights and (f) represents the convolutional feature-extraction operation.

The final detector is customized for the six PCB defect categories.

### 4.4 Annotation parsing and label preparation

The authors parse the XML files associated with PCB images. The coordinates are extracted and converted into bounding-box tensors. Labels are converted into integer class IDs. The paper describes handling incomplete or inaccurate annotation cases, including missing boxes and out-of-bound coordinates.

The annotation structure is represented as a set of class labels and bounding-box coordinates for each image. A particular image may contain multiple annotated defects.

### 4.5 Data augmentation and transformations

The paper presents the augmentation procedure in **Algorithm 1 (page 10)**. The described transformations are:

| Transformation | Description |
|---|---|
| Random rotation | Rotate the image by an angle and update the associated bounding-box coordinates |
| Horizontal/vertical flipping | Flip the image and modify the corresponding box coordinates |
| Scaling/resizing | Resize the image and proportionally adjust box positions |
| Visualization augmentation | Listed as a pipeline step; the exact operation is not specified in detail |
| Label encoding | Convert categorical defect labels to numerical representations using a LabelEncoder |

The methodology also discusses translation as a geometric transformation, using coordinate offsets ((Delta x, Delta y)). The augmentation section explains that these transformations are intended to increase variation in the training data and reduce overfitting.

The paper does not give exact probabilities, ranges, degrees, scaling limits or a complete reproducible augmentation configuration.

### 4.6 Training procedure

The training process is described in **Algorithm 2 (page 11)**.

| Configuration | Reported value |
|---|---|
| Detector | Faster R-CNN |
| Backbone | ResNet-50 |
| Learning rate | 0.0001 |
| Batch size | 8 in the cloud-GPU training algorithm |
| Optimizer | Adam |
| Weight decay | 0.0005 |
| Scheduler | StepLR |
| Step size | 3 |
| Gamma | 0.1 |
| Epochs | (N); exact number not clearly specified in Algorithm 2 |
| Training device | NVIDIA Tesla T4 GPU, or CPU if a GPU is unavailable |
| Framework | PyTorch 1.12.1 is specified for annotation/model data preparation |
| Model checkpointing | Save the model when validation loss improves |

The algorithm performs the following operations in each epoch:
1. Switch the model to training mode.
2. Load a batch of images and targets.
3. Move data to the allocated device.
4. Perform a forward pass and compute the detector loss.
5. Clear gradients.
6. Backpropagate the loss.
7. Update model parameters with Adam.
8. Switch the model to evaluation mode.
9. Compute IoU and mAP on the validation portion.
10. Update the StepLR scheduler.
11. Save the model when validation loss improves.

The text describes the total Faster R-CNN loss as the combination of objectness, RPN regression, ROI classification and ROI regression losses:

```
L_total = L_objectness + L_RPN-reg + L_ROI-class + L_ROI-reg
```

The paper identifies binary objectness/classification loss, Smooth L1 bounding-box regression loss and ROI classification cross-entropy as components of the training objective.

### 4.7 Inference and application

The paper describes an application built using Python 3.11 and PyQt5. Its interface supports:
- Uploading PCB images.
- Loading images for inference.
- Processing video input.
- Displaying predicted defect bounding boxes.
- Showing defect labels and confidence scores.
- Using colour-coded overlays to distinguish defect categories.
- Zooming and panning to inspect detected regions.
- Saving output images with prediction overlays.

Figures 7–10 (pages 14–17) illustrate bounding-box output, defect visualization and the user interface. Figure 15 (page 22) presents example predicted defects with confidence scores. Figure 16 (page 23) shows a rotated-image detection sample.

### 4.8 Hardware and deployment approach

The authors describe two hardware arrangements:

1. **Cloud GPU setup:** Google Colab Pro with an NVIDIA Tesla T4 GPU and 16 GB VRAM, using batch size 8. Table 4 reports approximately 6 hours of training.
2. **Local/remote setup:** Raspberry Pi 400 with an ARM Cortex-A72 quad-core CPU at 1.8 GHz and 4 GB LPDDR4 RAM, connected to a remote server. Table 4 lists batch size 2 and states that training was not feasible locally and was offloaded to the server. The paper is internally inconsistent about inference location: the prose in Section 3.6 says inference was performed on the Raspberry Pi, whereas Table 4 says inference was performed on a remote server. The article does not resolve this discrepancy.

The camera setup includes a Full HD 1080P camera module and an HDTV video-capture device. Table 5 discusses the trade-off between HD and 4K acquisition: higher resolution may help reveal small defects but increases computational load and processing time. Optical zoom may capture small regions more clearly but reduces the field of view.

**Deployment qualification:** The paper does not provide a consistent account of where inference actually runs: Section 3.6 says inference is on the Raspberry Pi, while Table 4 says it is on the remote server. It also does not supply a complete quantified edge-deployment benchmark (for example, per-image latency, sustained frames per second, CPU utilization, power use or memory use). Its real-time/near-real-time positioning should therefore be treated as an intended application claim rather than a reproducible throughput result.

---

## 5. Experimental Setup and Evaluation

### 5.1 Hardware and software

| Component | Setup reported in the paper |
|---|---|
| Cloud training environment | Google Colab Pro |
| GPU | NVIDIA Tesla T4 |
| GPU memory | 16 GB |
| Cloud training batch size | 8 |
| Local device | Raspberry Pi 400 |
| Local CPU | ARM Cortex-A72, quad-core, 1.8 GHz |
| Local RAM | 4 GB LPDDR4 |
| Raspberry Pi-side batch size | 2 |
| Camera | Full HD 1080P camera module |
| Video capture | HDTV video-capture device |
| Framework | PyTorch; version 1.12.1 is specified in the annotation/model implementation discussion |
| GUI | PyQt5 |
| Application language | Python 3.11 |

The hardware table reports approximately 6 hours of training for the cloud-GPU setup. It does not provide a corresponding completed training time for the Raspberry Pi arrangement because full on-device training was not feasible.

### 5.2 Evaluation metrics

The paper describes the following evaluation measures:

- **Accuracy:** Overall proportion of correctly classified samples.
- **Precision:** Proportion of predicted positives for a class that are correct.
- **Recall:** Proportion of actual samples for a class that are correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Mean Average Precision (mAP):** Detection performance aggregated across classes.
- **Intersection over Union (IoU):** Overlap between the predicted and ground-truth bounding boxes.
- **ROC/AUC:** Class-wise discrimination performance shown in the ROC plots.
- **Precision–Recall curves:** Class-wise precision/recall behaviour.

The authors describe IoU as:

```
IoU = Area(predicted box ∩ ground-truth box)
      / Area(predicted box ∪ ground-truth box)
```

### 5.3 Headline results

The abstract reports the following headline values for the proposed CNN–ResNet-50 system:

| Metric | Reported value | Context |
|---|---:|---|
| Precision–recall value | 87% | Abstract-level combined statement; the exact averaging definition is not clarified there |
| Mean Average Precision (mAP) | 88% | Reported in the abstract |
| Intersection over Union (IoU) | 72% | Abstract-level rounded value |
| Mean IoU | 0.722 (72.2%) | Reported in the methodology/evaluation discussion |
| Overall accuracy | 87% | Reported for a 50-sample test set in the results section |

The abstract's mAP and IoU values should not be confused with the classification report's macro precision, recall and F1-score.

### 5.4 Classification report

The paper reports the following aggregate metrics:

| Metric | Macro average | Weighted average |
|---|---:|---:|
| Precision | 0.88 | 0.89 |
| Recall | 0.87 | 0.87 |
| F1-score | 0.87 | 0.87 |

The reported test accuracy is 0.87 (87%). These values are presented in the Results and Discussion section.

### 5.5 Confusion matrix

Table 6 (page 20) gives the following confusion matrix. Rows are actual classes and columns are predicted classes.

| Actual  Predicted | Missing Holes | Open Circuits | Mouse Bite | Short | Spur | Spurious Copper |
|---|---:|---:|---:|---:|---:|---:|
| Missing Holes | 9 | 0 | 0 | 0 | 1 | 0 |
| Open Circuits | 0 | 9 | 0 | 0 | 2 | 0 |
| Mouse Bite | 0 | 0 | 7 | 0 | 2 | 0 |
| Short | 0 | 0 | 0 | 10 | 0 | 1 |
| Spur | 0 | 0 | 1 | 0 | 9 | 0 |
| Spurious Copper | 1 | 0 | 0 | 0 | 0 | 8 |

The matrix contains 60 observations in total. Its diagonal contains 52 correct predictions, which corresponds to 86.7% accuracy (approximately 87%). This is consistent with the rounded 87% accuracy reported by the paper, but the matrix total of 60 differs from the prose statement that the test set contains 50 samples.

**Critical reporting inconsistency:** The prose in Section 4.2 says that the model failed to identify any Missing Hole samples. However, Table 6 shows 9 correct Missing Hole predictions out of 10 actual samples. The matrix therefore contradicts that sentence. The review retains the numerical matrix as printed and flags the contradiction; it does not silently choose one account as definitively correct.

The matrix also shows errors between Open Circuits and Spur, Mouse Bite and Spur, Spur and Mouse Bite, Short and Spurious Copper, and Spurious Copper and Missing Holes. There are additional inconsistencies between the narrative immediately preceding Table 6 and the matrix: the prose describes class 4 errors into classes 0, 1 and 2, and class 5 being predicted once as class 3; the matrix instead shows one class-4 (Spur) error into class 2 and one class-5 (Spurious Copper) error into class 0. The matrix should therefore be treated as the paper's displayed numerical record, while its accompanying narrative is not fully consistent with it.

### 5.6 ROC and precision–recall results

The discussion of Figure 12 (page 21) reports ROC AUC values ranging from 0.88 to 0.95 across classes. It states that class 2 and class 4 show relatively lower performance in the plotted curves.

The paper does not provide a clean numerical table of every class-wise AUC value in the accessible text. Therefore, only the reported range is reproduced here.

### 5.7 Backbone comparison: Inception, ResNet-50 and ConvNeXt

Table 7 (page 21) compares the classification metrics of three backbones.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted precision | Weighted recall | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Inception | 0.17 | 0.06 | 0.17 | 0.08 | 0.06 | 0.17 | 0.08 |
| **ResNet-50** | **0.87** | **0.88** | **0.87** | **0.87** | **0.89** | **0.87** | **0.87** |
| ConvNeXt | 0.17 | 0.03 | 0.17 | 0.05 | 0.03 | 0.17 | 0.05 |

According to the authors, ResNet-50 performs substantially better than Inception and ConvNeXt in this experiment. They describe Inception and ConvNeXt performance as poor and suggest that further hyperparameter tuning, architectural adjustments or additional training would be needed.

**Comparison qualification:** The paper does not sufficiently document whether all three backbone experiments used exactly identical initialization, training budgets, hyperparameters, data splits and stopping criteria. The table is therefore reported as published, but it should not be treated as a fully controlled benchmark without additional experimental details.

### 5.8 Training and independent test results

The paper discusses training/validation curves and describes validation evaluation, but the split terminology is inconsistent. It does not provide a clearly separated set of numerical training metrics, validation metrics and independent test metrics in a single reproducible report.

The 87% accuracy is associated with the results section's test set, while the IoU discussion refers to mean IoU computed during the validation phase. The abstract reports mAP of 88%, but the paper does not clearly identify in one place whether this is a final independent-test mAP or a validation result.

Accordingly:
- **Training:** Training procedure and hyperparameters are documented; a consolidated final training metric table is not reported.
- **Validation:** The paper reports a mean IoU of 0.722 across epochs and describes validation mAP calculation, but does not clearly separate all final validation scores.
- **Independent test:** The paper reports 87% accuracy and a confusion matrix, but the test-set size is inconsistent (50 in prose versus 60 entries in the matrix).
- **mAP:** 88% is reported in the abstract, without a sufficiently explicit split-specific designation in the reporting reviewed.

---

## 6. Findings and Conclusions

The authors conclude that Faster R-CNN with a ResNet-50 backbone can detect and classify the six trained PCB defect categories and can support a graphical inspection workflow. The reported overall accuracy is 87%, macro precision is 0.88, macro recall is 0.87 and macro F1-score is 0.87. The abstract reports mAP of 88% and IoU of 72%; the methodology reports mean IoU of 0.722 across validation epochs. The paper does not clearly tie the abstract mAP value to a separately identified independent test split.

The authors' conclusion claims perfect classification for Mouse Bites, Open Circuits, Spurs and Spurious Copper, and says Missing Holes performance needs improvement. This claim is not supported by the displayed confusion matrix, which contains off-diagonal errors for Mouse Bite, Open Circuits, Spur and Spurious Copper. The matrix also contradicts the prose in Section 4.2, which says no Missing Hole samples were identified. These conflicting statements should be cited as reporting inconsistencies rather than reconciled by assumption.

The paper's practical contribution includes an image/video-oriented GUI, bounding-box overlays, confidence-score visualization and a Raspberry Pi/remote-server deployment concept. The hardware discussion shows that the Raspberry Pi 400 is resource constrained and that full training is offloaded rather than conducted locally.

The conclusion identifies several directions for future work:
- Investigating attention mechanisms to improve small-defect detection.
- Exploring few-shot learning for rare defect categories.
- Integrating multimodal data, including thermal and X-ray imaging.
- Optimizing inference speed for high-throughput production lines.

Earlier in the paper, the authors also suggest anomaly-detection approaches such as autoencoders and GANs to address unknown defects, and multimodal analysis involving RGB imaging with infrared or X-ray scanning.

---

## 7. Advantages

The study presents a complete supervised PCB defect-detection workflow, extending beyond image classification to localization through bounding boxes and defect labels. Faster R-CNN with ResNet-50 provides a region-proposal-based detector, and the use of XML bounding-box annotations allows the system to learn both defect categories and spatial locations. The methodology describes annotation parsing, coordinate normalization, label encoding, geometric augmentation and a defined Adam/StepLR training configuration. The reported results include classification metrics, a confusion matrix, ROC/PR curves, mAP and IoU rather than relying on accuracy alone. The paper also demonstrates a PyQt5 interface with image/video input, confidence scores, colour-coded bounding boxes, zooming and export functionality. Finally, it considers a deployment arrangement involving a Raspberry Pi 400 and remote server, and discusses practical imaging constraints such as camera resolution, focus and optical zoom.

---

## 8. Disadvantages and Limitations

### 8.1 Limitations acknowledged by the authors

The authors acknowledge that the detector is limited to predefined labels and may not generalize to unknown anomalies outside its training classes. They state that complex defects such as misalignment and warping require geometric analysis that the Faster R-CNN approach described does not provide. Some soldering defects are difficult to detect because of their small size, reflectivity and lack of training data. The authors also identify weaker Missing Hole performance and class-imbalance concerns, and note that the Raspberry Pi's memory and computational capacity prevent full on-device training. They further recognize that high-resolution imaging increases computational cost, while optical zoom reduces the field of view. Their proposed future directions include attention mechanisms, few-shot learning, anomaly detection, multimodal thermal/X-ray data and inference-speed optimization.

### 8.2 Critical observations based on the paper

The experimental reporting has several reproducibility and evaluation weaknesses. First, the six class counts listed in the methodology total 693, although the dataset is reported to contain 1,386 images; the paper does not reconcile this difference. Second, the dataset split is variously described as 80/20 training/testing and 80/20 training/validation, without a clear independent validation and test protocol. Third, the results prose reports 50 test samples, whereas the published confusion matrix contains 60 observations. Fourth, the discussion says that no Missing Hole samples were identified, while the confusion matrix reports 9 correct predictions out of 10. Fifth, the abstract-level 88% mAP is not explicitly tied to a clearly identified independent test split. The backbone comparison is also difficult to reproduce because identical training conditions and hyperparameters are not fully documented. The paper does not report a complete set of inference latency, frames-per-second, memory, power or edge-device utilization measurements to substantiate real-time deployment quantitatively. Exact augmentation ranges, random seed, epoch count and complete model configuration are also insufficiently specified. These issues do not invalidate the proposed workflow, but they reduce confidence in the comparability and reproducibility of the reported performance.

---

## 9. Research Gaps

The following gaps are supported by limitations or omissions identified in the paper. They are potential research opportunities, not claims that the article itself implemented these solutions.

### 9.1 Closed-set recognition versus unknown anomaly detection

The detector is trained on six known defect categories and depends on predefined labels. The authors explicitly acknowledge that it may not identify unseen defect types. A system that combines known-class detection with an anomaly-detection mechanism could address this limitation.

### 9.2 Limited generalization evidence

The evaluation is based on a single Kaggle dataset, and the paper does not report testing on a separate external PCB dataset or on a different manufacturing environment. Cross-dataset and cross-domain evaluation would provide stronger evidence of generalization.

### 9.3 Small and incompletely reconciled dataset description

The six class counts listed add up to 693, not the reported 1,386 total images. The article does not clarify this discrepancy or fully document the image inventory. A follow-up study should provide a verified dataset manifest, clear class distribution and reproducible split files.

### 9.4 Class-wise reliability and rare-defect handling

The reported confusion matrix contains class-level errors, and the authors identify Missing Holes and rare defect categories as areas for improvement. Class-balanced sampling, class-aware augmentation and few-shot learning are possible directions; the paper itself specifically proposes few-shot learning.

### 9.5 Small-defect localization

The paper discusses the difficulty of detecting small defects and proposes attention mechanisms as future work. It does not provide a dedicated small-object benchmark, size-stratified AP or a detailed localization analysis by defect dimensions. Such evaluation could reveal whether improvements actually benefit microscopic defects.

### 9.6 Geometric and structural defect coverage

Misalignment and warping are identified as defects requiring geometric analysis. A broader inspection system could include geometric or structural analysis in addition to region-based object detection.

### 9.7 Multimodal inspection

The authors suggest combining RGB data with thermal or X-ray imaging. This creates an opportunity to evaluate whether additional sensing modalities improve detection of defects that are difficult to identify from visible surface images alone.

### 9.8 Deployment and throughput validation

The Raspberry Pi arrangement is described, but detailed latency, frame-rate, memory, energy and sustained-throughput measurements are not reported. A deployment-focused study should measure these quantities under realistic production conditions and distinguish local inference from server-side inference.

### 9.9 Multi-agent coordination and task specialization

The paper uses a single Faster R-CNN-based detection pipeline and does not describe autonomous agents, specialized inspection roles, inter-agent communication, evidence aggregation or coordinated decision-making. A multi-agent framework is therefore a possible architectural research direction beyond the scope of this study. Specialized components could be investigated for known-defect detection, unknown-anomaly screening, geometric inspection, multimodal evidence analysis and result verification, with their contribution evaluated against a single-model baseline.

### 9.10 Stronger and more reproducible evaluation

The inconsistencies in the reported dataset counts, split terminology, test-set size and Missing Hole interpretation demonstrate the need for a rigorously documented evaluation protocol. Repeated runs, fixed split manifests, class-wise metrics, confidence intervals and an independent test set would strengthen the reliability of future comparisons.

---

## 10. Relevance to Our Project

**Proposed project direction:** *A Multi-Agent Framework for Neural Network-Based Automated Anomaly Inspection in Printed Circuit Boards (PCBs).*

This paper is relevant as a supervised PCB defect-localization baseline and as a practical reference for the image acquisition, annotation, detection and visualization portions of the proposed research. It should inform design decisions without being treated as a template that dictates the final multi-agent architecture.

### 10.1 What can be adopted

| Paper component | Potential use in our project |
|---|---|
| XML annotation parsing | Reuse the principle of loading class labels and bounding boxes from structured annotations |
| Coordinate normalization | Apply consistent image-coordinate and bounding-box transformations |
| Data augmentation | Use rotations, flips, scaling and translation where they preserve the physical meaning of PCB defects |
| Faster R-CNN detection | Consider as a supervised known-defect detection baseline |
| ResNet-50 feature extraction | Use as a comparison backbone or baseline feature extractor |
| Classification and localization metrics | Evaluate class predictions and bounding-box localization separately |
| Confidence scores and visual overlays | Provide interpretable inspection evidence for users or downstream components |
| Image/video input workflow | Use as a reference for practical inspection input and application design |

### 10.2 What can be improved

1. **Open-set capability:** Add a mechanism to identify observations that do not confidently match known defect categories. This directly addresses the paper's acknowledged closed-set limitation.
2. **Small-defect performance:** Investigate attention or multi-scale feature approaches and report metrics stratified by defect size.
3. **Class imbalance:** Establish a verified class distribution and use controlled class-aware training strategies. Evaluate rare categories independently.
4. **Geometric analysis:** Include a dedicated analysis path for structural or geometric issues such as misalignment and warping, which the paper says are not handled by its detector.
5. **Multimodal evidence:** Evaluate the value of combining RGB images with other sensing modalities where suitable data and hardware are available.
6. **Reliable benchmarking:** Resolve the dataset inventory and split protocol before comparing models. Keep validation separate from an untouched test set and report per-class metrics.
7. **Deployment evaluation:** Measure actual inference latency, throughput, memory consumption and hardware utilization instead of relying on qualitative real-time claims.

### 10.3 What can be explored in a multi-agent framework

The paper does not propose a multi-agent system. Nevertheless, its limitations suggest several possible responsibilities that could be investigated as specialized agents or coordinated modules:

- **Known-defect inspection:** Detect and localize the predefined defect classes using a supervised detector.
- **Unknown-anomaly inspection:** Examine regions that do not fit known classes and identify potentially unseen anomalies.
- **Geometric inspection:** Analyze alignment, warping or structural deviations.
- **Evidence verification:** Check the consistency of labels, confidence scores, localization and other component outputs.
- **Multimodal inspection:** Combine visible-image findings with additional sensor evidence if the project adopts such modalities.
- **Inspection orchestration:** Coordinate inspection stages, consolidate results and produce a traceable final inspection outcome.

These are design possibilities derived from the gaps in the paper, not components claimed by its authors. The final project architecture should be selected only after feasibility and comparative evaluation.

### 10.4 What should not be adopted uncritically

- Do not treat the reported 87% accuracy as a directly comparable benchmark without resolving the 50-versus-60 test-sample discrepancy.
- Do not assume the six listed image counts explain all 1,386 images.
- Do not merge validation and independent-test reporting.
- Do not interpret the Raspberry Pi discussion as proof of fully on-device training or quantified real-time performance; the paper also gives conflicting descriptions of whether inference is performed on the Pi or the remote server.
- Do not assume that a six-class supervised detector can identify arbitrary unseen anomalies.
- Do not infer that ResNet-50 is universally superior to Inception or ConvNeXt from this single comparison without verified identical experimental conditions.

---

## 11. Overall Assessment

This paper provides a useful applied reference for conventional supervised PCB defect detection using a region-based detector. Its main contribution is the integration of Faster R-CNN and ResNet-50 for six known PCB defect classes, accompanied by an image annotation pipeline, augmentation, classification/localization evaluation, a PyQt5 interface and a proposed camera/remote-server deployment arrangement. Its discussion of unknown anomalies, small defects, geometric defects and multimodal inspection is particularly relevant when identifying the boundaries of a conventional closed-set detector.

However, the paper's numerical results require cautious interpretation. The dataset class counts do not reconcile with the stated total; the train/validation/test terminology is inconsistent; the prose test-set size differs from the confusion-matrix total; and the Missing Hole interpretation conflicts with the matrix. The reported mAP and IoU are useful reference figures, but the split-specific provenance of every metric is not documented clearly enough to establish a strong independent benchmark. Deployment is discussed, but quantitative throughput and resource measurements are incomplete.

For our research, this paper is best treated as a **baseline and gap-identification reference**, rather than evidence that a single supervised object detector solves comprehensive PCB anomaly inspection. Its strongest relevance is the known-defect localization pipeline and its explicit acknowledgment of limitations in unknown-defect recognition, geometric inspection, rare classes, small defects and multimodal sensing. A multi-agent framework could investigate these limitations through specialized and coordinated inspection responsibilities, provided the proposed system is compared against reproducible single-model baselines.

---

## Source and Review Notes

- **Primary source:** Weerakkody, K. D., Balasundaram, R., Osagie, E., & Alshehabi Al-Ani, J. (2025). “Automated Defect Identification System in Printed Circuit Boards Using Region-Based Convolutional Neural Networks.” *Electronics*, 14, 1542. https://doi.org/10.3390/electronics14081542
- **Dataset source cited by the paper:** https://www.kaggle.com/datasets/akhatova/pcb-defects
- **Page references used in this review:** Figure 1 (p. 3); Figure 2 (p. 6); dataset and defect examples (pp. 6–8); augmentation and training algorithms (pp. 10–11); model/loss description (pp. 9, 12–14); application and hardware (pp. 15–19); confusion matrix and backbone comparison (pp. 20–21); sample predictions and conclusions (pp. 22–24).
- **Scope:** This review is based on the uploaded paper. Interpretations and proposed project directions are explicitly identified as critical observations or potential research directions rather than as claims made by the authors.
