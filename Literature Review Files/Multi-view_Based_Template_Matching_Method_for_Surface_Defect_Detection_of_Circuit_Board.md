# Literature Review: Multi-view Based Template Matching Method for Surface Defect Detection of Circuit Board

> **Source:** Junyu Zhou, Yaowen Liu, Xueliang Zhang and Zhiming Yang, “Multi-view based template matching method for surface defect detection of circuit board,” *Journal of Physics: Conference Series*, 1983 (2021), 012063. DOI: [10.1088/1742-6596/1983/1/012063](https://doi.org/10.1088/1742-6596/1983/1/012063).
>
> **Review basis:** The complete six-page PDF supplied for this review, including its figures, equations, and Table 1. Page references below refer to the printed article pages (1–5); the PDF cover/advertisement page is not part of the article pagination.

## 1. Paper Details

| Field | Details |
|---|---|
| Title | Multi-view based template matching method for surface defect detection of circuit board |
| Authors | Junyu Zhou, Yaowen Liu, Xueliang Zhang and Zhiming Yang |
| Year | 2021 |
| Publication | *Journal of Physics: Conference Series*, volume 1983, article 012063 |
| Conference/event label | MEIE 2021 is printed in the article header. The paper does not expand this acronym in the supplied PDF. |
| Publisher | IOP Publishing Ltd. |
| DOI | 10.1088/1742-6596/1983/1/012063 |
| Affiliation | Nanjing Research Institute of Electronics Technology, Nanjing 210013, China |
| Research objective | To propose and experimentally investigate a non-contact PCB surface-defect detection approach based on template matching across multiple image views, using a combined defect index to detect defects while reducing false alarms and avoiding the need for a large database. |

The abstract states that the experiment investigates two surface defects on one circuit board: a lack of component installation and an incorrectly installed component. It reports that both were detected without false alarms using the proposed multi-view approach (article p. 1; PDF p. 2).

## 2. Problem Statement and Motivation

The authors motivate the work by the increasing density of components on circuit boards as electronic instruments become smaller. Manufacturing defects identified in the introduction include missing installation, wrong installation, physical damage, and corrosion. Such defects can threaten the reliability of electronic products (article p. 1).

The introduction discusses limitations of approaches described in the cited literature:

- Infrared thermal imaging followed by support-vector-machine classification is described as generally requiring the PCB to be powered on, limiting its use during production and debugging when the board may not be powered.
- The cited artificial-neural-network approach is described as requiring a large database for high recognition accuracy. The authors argue that multi-type, small-batch PCB production may not provide enough valid samples.
- A previously described component-library template-matching system is said to face difficulty ensuring that every component image on the inspected board is completely consistent with the corresponding library template.

The paper therefore seeks a non-destructive method that does not require a large database and is more robust than single-view template matching. Its specific technical problem is that sampling-condition differences between an intact template image and an inspected image can reduce the matching correlation even in normal regions. This raises the defect index and creates false alarms. Raising the defect threshold can reduce those false alarms, but may also cause actual defects to be missed. The proposed response is to combine defect-index values from multiple views (article pp. 1–3).

## 3. Dataset and Experimental Images

### 3.1 Source and contents

The paper does **not** identify a named public dataset or provide a downloadable dataset source. The experiment uses a physical **Ultrasonic Ranging Module-KS 103** circuit board, described as 42 mm long and 20 mm wide. It uses an intact board as the template and a second board containing two introduced surface/component defects as the inspected board (article p. 3; Figure 2).

The two defects are:

1. **Wrong installation of R10**, with package size 1206.
2. **Lack of installation of C6**, with package size 1206.

Figure 2 visually compares the intact and damaged boards and labels the two defect locations (article p. 3).

### 3.2 Image acquisition and view cases

The authors acquire four groups of images, named **case1 to case4**, from different views. The camera is described as a fixed CMOS image sensor positioned opposite the two boards, with a maximum resolution of **4032 × 3024 pixels**. Images are acquired in four cases, with a **90-degree clockwise rotation in each case**. Acquired images are resized to **1200 × 600 pixels** (article p. 3).

The description does not specify the camera make/model, lens, working distance, exposure, illumination hardware, image file format, colour-space conversion, or whether the four cases are exactly four orientations of each board beyond the stated sequence of 90-degree clockwise rotations.

### 3.3 Counts, labels, splits, and preprocessing

| Dataset characteristic | What the paper reports |
|---|---|
| Named dataset | None; a physical KS 103 module setup is used |
| Boards | One intact template board and one damaged/inspected board are shown/described |
| Defect categories | Wrong installation of R10; missing installation of C6 |
| Acquisitions/views | Four cases (case1–case4) |
| Original image resolution | Up to 4032 × 3024 pixels from the CMOS sensor |
| Processed image size | 1200 × 600 pixels |
| Training/validation/test split | Not applicable/reported; no supervised model-training dataset or split is described |
| Per-class image count | Not reported |
| Total image count | Not explicitly tabulated. Four cases are stated, but the paper does not provide a complete image inventory or sample count by board/view. |
| Annotation process | No annotation protocol or annotation tool is reported. The two introduced defect locations are indicated in Figure 2. |
| Preprocessing | The intact template and inspected image are made to have the same pixel dimensions; the acquired images are adjusted to 1200 × 600 pixels. They are then divided into corresponding same-size sub-regions. |

The paper states that the side length of the sub-regions is assumed to be 1 in the description of the method, but does not provide a physical-unit mapping or a complete implementation specification for that partitioning. In the single-view result visualization, red boxes of **40 × 40 pixels** are described as close to component size (article pp. 2 and 4; Figure 3). The paper does not state that this 40 × 40 box size is the same as the unit-side partition used in the mathematical description; these should not be conflated.

## 4. Methodology

### 4.1 Overall workflow

The method uses an image of an intact circuit board as the reference template and images of a board under inspection. Both are captured from corresponding views. For each view, the images are aligned in size, partitioned into corresponding local regions, and compared using standardized-correlation template matching. A defect index is calculated for each region in each view. The defect-index maps from the multiple views are summed region by region. Regions whose integrated index exceeds a threshold are judged to be defect regions (article pp. 2–3).

**Workflow, as described by the authors:**

1. Select an image of an intact PCB as template image **T**.
2. Obtain the image **S** of the PCB to be inspected, with corresponding views of the template and inspected board.
3. Preprocess the images so that they have the same pixel dimensions.
4. Divide the images into corresponding sub-regions **Tᵢⱼ** and **Sᵢⱼ**.
5. Match each template sub-region only with the inspected-image sub-region at the same spatial location.
6. Calculate standardized correlation coefficient **R(i,j)** for the corresponding regions.
7. Calculate local defect index **DI(i,j) = 1 − R(i,j)**.
8. Sum the corresponding local defect indices from all views.
9. Apply a judgment threshold to the integrated defect-index map and mark regions above the threshold as defects.

### 4.2 Template matching principle

The inspected image is denoted by **S** and the template image by **T**. The method starts with the template at the upper-left of the inspected image and compares grey values of corresponding pixels in the template and candidate sub-region. The template is translated over the inspected image and the correlation is calculated for candidate sub-regions. The region with the largest correlation coefficient is the most similar to the template (article p. 2; Figure 1).

The paper identifies the matching measure as **standardized correlation matching** and cites reference [8]. Equation (1) gives the coefficient as:

\\[
R(i,j)=\\frac{\\sum_{x',y'} T(x',y')\\,S(x+x',y+y')}{\\sqrt{\\left(\\sum_{x',y'}T(x',y')^2\\right)\\left(\\sum_{x',y'}S(x+x',y+y')^2\\right)}}
\\]

This is the expression printed in the paper (article p. 2, Equation 1): the numerator is the sum of the products of corresponding template and inspected-region grey values, and the denominator is the square root of the product of their sums of squared values. The displayed expression does not show mean subtraction. The paper does not provide implementation code or further parameter-level details.

There is an important difference between the general matching description and the local defect-index implementation. Section 2.1 describes translating the template through sub-regions to locate the greatest similarity. Section 2.2 then states that, for simplicity, each template region **Tᵢⱼ** is matched only to **Sᵢⱼ** at the same image location. The latter is the stated local comparison used to construct the defect index.

### 4.3 Defect index

The intact image is the template **T**, and the inspected board image is **S**. After making their pixel dimensions equal, both are divided into same-size regions **Tᵢⱼ** and **Sᵢⱼ**. Each template region is compared with the inspected region at the same location.

The defect index is defined in Equation (2):

\[
DI(i,j) = 1 - R(i,j)
\]

where **R(i,j)** is the correlation coefficient of the corresponding image regions. A larger difference between the intact template region and the inspected region produces a lower correlation and therefore a larger defect index. If the defect index of a region exceeds a preset threshold, that region is classified as a defect region (article p. 2).

### 4.4 Multi-view integration

The authors explain that sampling conditions can prevent an intact region from matching accurately to its corresponding template region, creating a large defect index even when no physical defect is present. With a single view, choosing a high threshold reduces such false alarms but risks missing real defects.

Their multi-view assumption is that the effects of sampling conditions on matching results from different views are not relevant (i.e., do not systematically coincide). They therefore add the defect indices for each corresponding region across views. Equation (3) expresses the integrated index as:

\[
DI_t(i,j) = \sum_{l=1}^{n} DI_l(i,j)
\]

where **DIₗ(i,j)** is the defect index from the l-th view and **n** is the number of views. The integrated index is intended to strengthen the contribution of a real defect while reducing the relative effect of view-specific sampling errors (article p. 3).

The experiment uses four views and increases the final judgment threshold from the single-view threshold of 0.15 to **0.6** after summation (article p. 4; Figure 4). These thresholds are specific to the reported experiment; the paper does not establish a general threshold-selection method for other boards, cameras, or acquisition setups.

### 4.5 Model architecture, annotation, and training

This is a conventional image-processing/template-matching method, not a neural-network method. The paper does **not** describe a neural-network architecture, feature extractor, learned parameters, loss function, optimizer, epochs, batch size, learning-rate schedule, training procedure, validation procedure, or model checkpoint. It also does not report a manual annotation workflow, annotation software, annotator agreement, or bounding-box/mask ground-truth protocol. Consequently, neural-network training configurations and annotation details are **not reported and are not applicable to the described algorithm**.

## 5. Experimental Setup and Evaluation

### 5.1 Setup

| Item | Reported configuration |
|---|---|
| Test object | Ultrasonic Ranging Module-KS 103 PCB |
| Board dimensions | 42 mm × 20 mm |
| Reference | Intact PCB image |
| Inspected sample | PCB with wrong R10 installation and missing C6 |
| Camera | CMOS image sensor |
| Maximum sensor resolution | 4032 × 3024 pixels |
| Camera position | Fixed and facing the two boards |
| View cases | Four; rotated 90 degrees clockwise in each case |
| Image dimensions used | 1200 × 600 pixels |
| Single-view region marking | Red boxes of 40 × 40 pixels, stated to be close to component size |
| Single-view judgment threshold selected | 0.15 |
| Multi-view integrated threshold | 0.6 |
| Hardware platform / CPU / GPU / RAM | Not reported |
| Software, programming language, libraries | Not reported |
| Runtime / throughput | Not reported |

### 5.2 Single-view threshold results

Table 1 of the paper reports the number of false alarms and missing identifications for each of four cases at eight judgment thresholds. These counts are reproduced below.

| Case | Measure | 0.12 | 0.14 | 0.15 | 0.16 | 0.18 | 0.20 | 0.22 | 0.25 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Case 1 | False alarms | 22 | 18 | 15 | 14 | 8 | 5 | 2 | 1 |
| Case 1 | Missing identifications | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| Case 2 | False alarms | 33 | 20 | 17 | 13 | 9 | 7 | 5 | 2 |
| Case 2 | Missing identifications | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 |
| Case 3 | False alarms | 29 | 18 | 13 | 10 | 8 | 5 | 2 | 0 |
| Case 3 | Missing identifications | 0 | 0 | 0 | 1 | 1 | 1 | 2 | 2 |
| Case 4 | False alarms | 31 | 25 | 22 | 17 | 11 | 7 | 4 | 1 |
| Case 4 | Missing identifications | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 2 |

The authors choose **0.15** as the single-view threshold because a missing identification first appears at threshold **0.16** in case 3. At 0.15, all four cases show zero missing identifications, but false alarms remain: 15, 17, 13, and 22 for cases 1–4 respectively. In case 1, Figure 3 visually shows that the two defect types are found but 15 false alarms are also produced (article pp. 3–4; Table 1; Figure 3).

### 5.3 Multi-view result

The paper integrates the defect-index values for corresponding regions across the four cases and uses a judgment threshold of **0.6**. Figure 4 shows the resulting detection map. The authors report that both defect regions are accurately detected with **no false alarm** after four-view integration (article p. 4; Figure 4).

| Evaluation condition | Views combined | Judgment threshold | Reported result |
|---|---:|---:|---|
| Single-view example, case 1 | 1 | 0.15 | Both defect types detected; 15 false alarms |
| Multi-view experiment | 4 | 0.6 | Both defect regions detected; no false alarm |

The paper does not provide a full multi-view confusion matrix, per-case sensitivity/specificity, precision, recall, F1-score, accuracy, ROC/PR curve, confidence intervals, repeated-trial statistics, or a separate independent test set. The phrase “without any false alarm” is the authors' report for the illustrated four-view experiment, not evidence of a statistically established zero-false-positive rate over a large independent dataset.

### 5.4 Evaluation interpretation

The reported data demonstrate the threshold trade-off in single-view matching: increasing the threshold generally decreases false alarms but eventually causes missing identifications. At threshold 0.15, the four individual cases have a total of **67 false alarms** (15 + 17 + 13 + 22) and no missing identifications. This sum is a simple arithmetic aggregation of Table 1's case counts, not a separately reported overall metric. The multi-view example reports both target defects with zero false alarms at threshold 0.6. Because the paper does not provide a dataset-level independent test protocol or standardized metrics, the result should be interpreted as a promising proof-of-concept demonstration rather than a broad quantitative benchmark.

## 6. Findings and Conclusions

The authors conclude that integrating defect indices from different views improves PCB surface-defect recognition compared with traditional single-view template matching. They report that single-view matching produces a high rate of false alarms, whereas multi-view integration substantially improves the result. They emphasize that the method is non-destructive and does not require a large database. They also state that using more views improves recognition accuracy and that at least **two views** are required by the proposed method (article p. 5).

The experimentally demonstrated findings are narrower:

- The test uses one KS 103 module board configuration with two introduced component-placement/installation faults.
- Single-view threshold 0.15 detects both defects in each case but produces false alarms in all four cases.
- Four-view summation with threshold 0.6 detects the two defects with no false alarms in the illustrated result.
- The paper attributes the improvement to view-specific errors from illumination, offset, and other sampling conditions being less correlated across views, while the defect contribution is strengthened by summation.

The paper does not report evaluation across multiple PCB designs, manufacturing lots, defect types beyond the two tested, or independent acquisition environments.

## 7. Advantages

The paper presents a conceptually straightforward and non-contact approach that does not require a large labelled training database or neural-network training. It uses an intact board as a reference and a standardized correlation measure to quantify local differences, making the defect index interpretable as one minus the matching correlation. Its central contribution is to integrate corresponding defect-index maps from multiple views, which in the demonstrated setup reduces false alarms while preserving detection of the two introduced defects. The method is computationally described using image matching and summation rather than a learned model, and the authors argue that adding more than the minimum two views can further improve recognition. The method is also potentially useful in low-volume or multi-type PCB contexts where collecting sufficient training examples may be difficult (authors' motivation and conclusion, article pp. 1–5).

## 8. Disadvantages and Limitations

**Author-acknowledged limitations:** The authors explicitly identify the sensitivity of single-view template matching to sampling conditions: illumination, offset, and other acquisition effects can cause large defect-index values and false alarms. They also acknowledge that increasing the single-view threshold can make real defects go undetected. Their proposed remedy requires multiple views (at least two, according to the conclusion), and they state that more views improve recognition accuracy (article pp. 3–5). **Critical observations from this review:** The experimental validation is very limited in scope: it describes one PCB model and two deliberately introduced component-installation defects, without a public dataset, multi-board sample count, production-line trial, or independent test set. The paper does not report hardware/software details, runtime, throughput, camera optics or lighting configuration, image-registration tolerances, robustness to board-to-board manufacturing variation, or a reproducible threshold-calibration procedure. It does not report standard classification/detection metrics or uncertainty estimates. The method compares corresponding regions at the same image locations, so practical performance may depend on consistent positioning, scale, orientation, and alignment; the paper does not quantify tolerance to these variables. A simple sum of defect indices may also scale with the number of views, meaning the threshold may need recalibration when the number of views changes; the paper does not provide a normalization or adaptive-threshold strategy. Finally, the article does not test scratches, corrosion, physical damage, dust, or static-electricity-related defects despite mentioning some of these in its motivation/abstract. These are critical gaps inferred from the reported experimental design, not limitations explicitly enumerated by the authors.

## 9. Research Gaps Supported by the Paper

The following are potential research gaps indicated by what the paper does and does not evaluate. They are not claims that the authors themselves proposed these as future work.

1. **Broader PCB and defect coverage:** Evaluate the method across multiple PCB layouts, board sizes, component densities, manufacturers, and manufacturing lots. The reported experiment is limited to one KS 103 module and two defects.
2. **Larger and independently evaluated dataset:** Create a documented dataset with explicit image counts, class distributions, board-level splits, and independent test data. The paper provides no public dataset or train/validation/test split.
3. **More defect categories:** Test missing/wrong components alongside physical damage, scratches, corrosion, solder-related faults, and other surface anomalies. The experiment only demonstrates wrong R10 installation and missing C6 installation.
4. **Acquisition robustness:** Quantify sensitivity to illumination changes, camera offsets, focus, scale, rotation, reflections, occlusion, and other sampling variations. These are central to the paper's motivation for multi-view integration but are not systematically benchmarked.
5. **Image registration and localization:** Specify and evaluate alignment procedures and tolerance to imperfect alignment, particularly because the described defect-index method compares same-location sub-regions.
6. **Threshold selection and view-count normalization:** Establish a reproducible threshold-selection method and examine how the integrated defect-index distribution changes with different numbers of views. The paper reports thresholds of 0.15 and 0.6 for its experiment but does not give a general calibration method.
7. **Standardized evaluation:** Report precision, recall, F1-score, false-positive rate, false-negative rate, localization quality, and statistical variation on independent samples. The article mainly provides false-alarm and missing-identification counts for single-view threshold sweeps and a qualitative multi-view result.
8. **Operational performance:** Measure inference time, image-acquisition time, throughput, hardware requirements, and suitability for inline inspection. Such deployment measurements are not reported.
9. **Comparative benchmarking:** Compare multi-view matching with other suitable conventional inspection techniques and learned approaches under the same dataset, split, and evaluation protocol. The paper's experimental section does not provide a controlled comparison with alternative methods.
10. **Complementary inspection strategies:** Investigate whether a reference-based template-matching signal can be combined with learned anomaly representations or other evidence sources to handle cases where a precise intact template is unavailable or normal production variation is high. This is a proposed research direction, not something tested in the paper.

## 10. Relevance to Our Project

**Project direction:** *A Multi-Agent Framework for Neural Network-Based Automated Anomaly Inspection in Printed Circuit Boards (PCBs).* The paper is relevant as a reference for reference-based PCB inspection and multi-view evidence aggregation, but it does not itself propose a multi-agent system or use neural networks. The following implications should therefore be treated as possible design considerations rather than a predetermined architecture.

### What could be adopted

- **Reference-based comparison as an evidence source:** The intact-board template and local comparison provide a simple baseline signal that could complement neural-network predictions in a larger inspection framework.
- **Multi-view acquisition and evidence aggregation:** The study provides a concrete reason to consider complementary views when acquisition effects create false positives. Its region-wise summation idea could inform an evidence-fusion experiment, subject to validation and potentially normalization across view counts.
- **Interpretable local defect signal:** The defect index, defined as one minus correlation, offers a transparent signal that can be inspected alongside any learned model output.
- **A useful baseline experiment:** Reproduce the single-view and multi-view template-matching procedure on a controlled PCB sample to establish a baseline against which a neural-network-based approach can be compared.

### What could be improved or investigated

- Evaluate on the project's broader PCB dataset and multiple physical boards rather than relying on one board instance and two defects.
- Separate board identities between training, validation, and test sets if using learned models, to reduce the risk of leakage from near-duplicate views of the same physical board.
- Measure both region-level defect localization and board-level decisions using standard metrics, with clearly defined ground truth.
- Examine view alignment, inconsistent lighting, orientation, scale, and the influence of missing or low-quality views.
- Investigate adaptive or normalized multi-view fusion rather than assuming the unnormalized sum and its threshold transfer unchanged to a different number of views or a different board.
- Consider a design in which independent processing components assess image quality, detect/localize anomalies, compare against a reference, and consolidate evidence, while ensuring the final architecture is established only after experiments justify it. These are candidate responsibilities for study, not agents specified by Zhou et al.

### What should not be assumed or copied uncritically

- Do not describe this paper as a neural-network, deep-learning, transformer, or multi-agent approach; it is standardized-correlation template matching with arithmetic DI integration.
- Do not treat the reported zero-false-alarm result as proof of generalization to different PCB types or industrial production lines.
- Do not directly reuse 0.15 or 0.6 as universal thresholds. They are experiment-specific values.
- Do not assume that four rotated views are always available or that simply increasing view count guarantees better results under all acquisition conditions.
- Do not infer a training pipeline, annotation scheme, hardware setup, or runtime from this paper; those details are not reported.

Overall, this work can support the project's motivation for multi-view inspection and multi-source evidence integration, while highlighting the need for stronger dataset design, robust alignment, quantitative benchmarking, and careful generalization testing.

## 11. Overall Assessment

This paper contributes a simple and interpretable multi-view template-matching strategy for PCB surface-defect inspection. Its principal insight is to combine local defect-index values across views so that defect-related differences are reinforced relative to view-specific sampling errors. In the small experiment presented, the approach detects the two introduced component-installation defects without false alarms, whereas a single-view example produces 15 false alarms and the four single-view cases at the selected threshold produce false alarms in every case.

As a research reference, it is useful for explaining why single-view reference matching can be sensitive to acquisition variation and how multi-view evidence aggregation may mitigate that problem without requiring a large training database. However, the limited experimental scope, absence of a public dataset and independent test protocol, lack of standard performance metrics, and missing implementation/deployment details constrain the strength of its general claims. For the proposed MCA project, the paper is best treated as a **baseline and methodological inspiration for multi-view reference comparison**, not as evidence that a neural-network or multi-agent framework has already been validated.

## Bibliographic Reference

Zhou, J., Liu, Y., Zhang, X., & Yang, Z. (2021). Multi-view based template matching method for surface defect detection of circuit board. *Journal of Physics: Conference Series, 1983*, 012063. https://doi.org/10.1088/1742-6596/1983/1/012063

---

## Verification Notes

- **PDF pages reviewed:** all six pages, including the journal title/citation page, article pages 1–5, Figures 1–4, Equations (1)–(3), Table 1, conclusion, and references.
- **Numerical transcription:** Table 1 values were checked against the rendered page image (article p. 4) rather than relying only on extracted text.
- **Terminology:** The article's terms “template matching,” “standardized correlation matching,” “defect index (DI),” “false alarms,” and “missing identifications” are retained.
- **Unreported details:** Hardware platform, software stack, runtime, dataset splits, detailed image inventory, full annotation protocol, and standard detection metrics are marked as not reported rather than inferred.
- **Scope caution:** Author claims are distinguished from critical observations and project-oriented recommendations.
