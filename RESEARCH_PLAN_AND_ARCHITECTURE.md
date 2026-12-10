# Research Plan and System Architecture

## Project title

**Swin Transformer Based Specialised Agent Framework for Area-Specific Circuit Board Layout Analysis**

> **Document status:** Research and implementation blueprint. The proposed methods and expected outcomes below are plans, not experimentally established results. Novelty must be confirmed through a focused literature review and feasibility study before it is claimed.

---

## 1. Project overview

The project aims to develop a PCB inspection framework that goes beyond locating and classifying visible defects. It proposes a known-defect pathway and, subject to normal-data feasibility, an unsupervised pathway for highlighting previously unseen visual irregularities. Each candidate region is then examined in the context of nearby PCB structures.

The central research direction is **Region-Conditioned Structural Impact Analysis (RCSIA)**. Instead of treating a defect crop in isolation, RCSIA will build a local structural context around the region—such as nearby traces, copper regions, pads and holes—and estimate what structural properties may be affected.

A multi-agent system will perform specialised area analysis. Its outputs will be evidence-based and consolidated into a board-level inspection result. An LLM may explain the verified findings, but it must not invent measurements, connectivity, defect labels or engineering conclusions.

### 1.1 Main research question

Can a PCB defect or anomalous region be assessed more meaningfully by analysing its surrounding layout structures and their spatial relationships, rather than relying only on its visual class and bounding box?

### 1.2 Supporting questions

1. How reliably can the known-defect pathway localise the defect classes represented in the labelled dataset?
2. Can an unsupervised pathway identify irregularities that are not represented by the known-defect detector's training labels?
3. Can region-level cross-verification distinguish consistent evidence from uncertain or conflicting predictions?
4. Can local structural measurements and relationships provide useful evidence about the potential impact of a flagged region?
5. Does specialist routing improve analysis quality, efficiency or traceability compared with sending every region to every agent?
6. Can the final report remain traceable to image regions and measured evidence?

---

## 2. Research contribution and scope

### 2.1 Central proposed contribution: RCSIA

**Region-Conditioned Structural Impact Analysis** is the intended central research contribution.

For each candidate region, the framework should:

- retain the original region coordinates and source image;
- extract a context window larger than the defect crop;
- identify or estimate relevant surrounding structures;
- compute measurable local properties and spatial relationships;
- determine which structural observations are supported by image evidence;
- produce a region-level structural assessment with evidence and uncertainty.

The key distinction is between **defect recognition** and **structural impact assessment**:

- Defect recognition asks: *What visual defect is present and where is it?*
- Structural impact assessment asks: *What PCB structures are near or intersect this region, what measurable properties appear altered, and what potential consequence is supported by the available evidence?*

For example, two regions with the same predicted defect class may have different surrounding trace widths, clearances, pad proximity or copper geometry. Their structural assessments should therefore not automatically be identical.

### 2.2 Supporting mechanisms

- **Known-defect detection:** Swin Transformer + FPN + Faster R-CNN.
- **Unknown-anomaly detection:** An unsupervised anomaly detection pathway trained or fitted using suitable normal PCB examples.
- **CGCV:** Confidence-Gated Cross-Verification to align and assess region-level evidence from the two pathways.
- **Specialist agents:** Trace and connectivity, copper geometry, and pad and hole integrity.
- **Evidence fusion:** Consolidates region findings into a board-level decision.
- **LLM reporting:** Converts structured evidence into a readable report under strict evidence constraints.

These supporting mechanisms are not, by themselves, claimed as novel. The research contribution must be demonstrated through the design, formalisation and evaluation of RCSIA.

### 2.3 Important scope boundary

A PCB photograph does not necessarily reveal true electrical net connectivity. Unless a schematic, Gerber/ODB++ layout, netlist, or sufficiently reliable connectivity reconstruction is available, the system must report **image-observed trace continuity or apparent geometric relationships**, not verified electrical connectivity.

Likewise, an image-based system should describe potential structural impact, not claim electrical failure or functional failure without supporting evidence.

---

## 3. Proposed system architecture

### 3.1 High-level architecture

```mermaid
flowchart TD
    A[PCB Image Input] --> B[Image Validation and Preprocessing]
    B --> C[Known Defect Detection<br/>Swin Transformer + FPN + Faster R-CNN]
    B --> D[Unknown Anomaly Detection<br/>Unsupervised Pathway]
    C --> E[CGCV<br/>Region-Level Cross-Verification]
    D --> E
    E --> F[Region-Conditioned Structural Impact Analysis]
    F --> G[Adaptive Specialist Agent Analysis]
    G --> G1[Trace and Connectivity Agent]
    G --> G2[Copper Geometry Agent]
    G --> G3[Pad and Hole Integrity Agent]
    G1 --> H[Evidence Fusion and Board Decision]
    G2 --> H
    G3 --> H
    H --> I[LLM-Based Structured Inspection Report]
```

This diagram shows only the major functional blocks. Internal operations such as coordinate alignment, feature extraction, confidence calibration and agent routing belong inside their respective blocks rather than becoming separate architecture layers.

### 3.2 End-to-end processing sequence

1. Receive and validate a PCB image.
2. Apply consistent preprocessing while preserving a mapping to original image coordinates.
3. Run known-defect detection and unknown-anomaly detection as parallel pathways.
4. Convert their outputs into a common region representation.
5. Apply CGCV independently to each candidate region.
6. Construct a context representation for each region.
7. Route each region to the relevant specialist agent or agents.
8. Collect structured measurements, observations, evidence images and uncertainty.
9. Fuse all region findings into a board-level inspection decision.
10. Generate a structured report from the fused evidence.

### 3.3 Multiple defects in one image

One PCB image may contain many defect or anomaly regions. Each region must have its own stable identifier, coordinates, pathway outputs, verification result, structural context, agent findings and final status.

A single specialist agent can process a batch of regions. The system should not create a separate agent instance for every defect. Several specialist agents may also process the same region when its context requires more than one type of analysis.

The final board-level decision is an aggregation of region-level findings; it must not erase the independent evidence associated with each region.

---

## 4. Functional module specifications

### 4.1 PCB image input and preprocessing

**Purpose:** Establish a reliable image representation and coordinate system for all downstream modules.

**Responsibilities**
- Accept supported image formats and validate dimensions, channels and file integrity.
- Convert to the colour format expected by the model.
- Preserve the original image and original width/height.
- Apply model-specific resizing and normalisation.
- For geometry-sensitive analysis, preserve aspect ratio and use padding/letterboxing where compatible with the model; record the exact transform.
- Maintain exact coordinate transforms between resized images, model outputs, crops and original image coordinates.
- Perform geometric measurements in original-image coordinates wherever possible. Convert pixel measurements to physical units only when a calibrated scale or design data is available.
- Reject invalid or unsupported inputs with clear errors.

**Output**
- Original image.
- Preprocessed model image or tensor.
- Original dimensions and transformation metadata.
- Image/session identifier.

**Important implementation rule:** Avoid independently resizing the image in different modules without retaining coordinate transforms. Detection boxes, anomaly maps, crops and visual overlays must align on the original image.

### 4.2 Known-defect detection pathway

**Proposed model:** Swin Transformer backbone + Feature Pyramid Network (FPN) + Faster R-CNN.

The repository already contains a SwinV2/FPN/Faster R-CNN inference implementation in:

- `Source Codes/demo/backend/services/detection_service.py`

The current implementation loads model metadata and weights, performs inference, filters detections by confidence and returns class labels, confidence scores and bounding boxes.

**Responsibilities**
- Detect the defect classes supported by the labelled training dataset.
- Return all candidate detections with class, confidence and bounding box.
- Preserve a stable region identifier.
- Record model version and inference metadata.

**Output schema (proposed)**

| Field | Meaning |
|---|---|
| region_id | Stable identifier for the candidate region |
| source | `known_detector` |
| class_id / class_name | Predicted known class |
| confidence | Detector confidence |
| bbox_xyxy | Coordinates in original image space |
| model_version | Detector checkpoint/version |

**Required checks**
- Per-class precision, recall and AP/mAP.
- Small-defect performance.
- Confidence calibration and threshold sensitivity.
- Duplicate/overlapping box handling.
- Performance on images and boards not seen during training.

The existing inference threshold and resize configuration should be treated as current implementation settings, not assumed to be optimal research settings. Verify whether the implementation distorts aspect ratio; any distortion or coordinate transform must be accounted for before using detections for geometric measurements.

### 4.3 Unknown-anomaly detection pathway

**Purpose:** Highlight image regions that differ from the learned normal PCB appearance, including irregularities not represented by the known detector's classes.

This module is a planned addition. The exact anomaly model should be selected only after checking dataset composition, normal-image availability, board-type variation, image resolution and compute constraints.

**Training/fitting requirements**
- Identify defect-free/normal images and verify their quality.
- Determine whether normal images represent each PCB design or board family.
- Prevent images of the same physical board or near-duplicate captures from leaking across train/validation/test.
- Fit the anomaly model using training-normal images only.
- Tune thresholds using validation data; reserve the test set for final evaluation.

**Output**
- Anomaly score map.
- Candidate anomaly regions after post-processing.
- Region-level anomaly score.
- Model/version and threshold metadata.

**Important distinction:** An anomaly score indicates deviation from learned normal appearance. It does not automatically provide a semantic defect class or prove that a region is defective.

**Feasibility gate:** If the available dataset does not contain enough representative normal images, collect or identify an appropriate normal dataset before selecting and training the anomaly model.

### 4.4 Common region representation

Both detection pathways must produce a common region format so that downstream modules do not depend on the internal model output format.

Each region should contain:

- `region_id`
- `source_pathway` (known detector, anomaly detector, or both)
- `bbox_xyxy_original`
- `class_prediction` (nullable for an unknown anomaly)
- `detector_confidence` (nullable)
- `anomaly_score` (nullable)
- `mask_or_heatmap_reference` (optional)
- `image_id`
- `model_versions`

Overlapping candidates from the two pathways should be associated using a documented spatial matching rule, such as IoU plus a distance criterion. The matching rule must be evaluated; do not merge two regions solely because their boxes overlap slightly. Preserve unmatched candidates from either pathway as independent regions: a detector-only candidate and an anomaly-only candidate remain eligible for downstream analysis.

### 4.5 CGCV — Confidence-Gated Cross-Verification

**Purpose:** Assess agreement and uncertainty between the known-defect and anomaly pathways for each region.

CGCV should operate at region level, not only at whole-image level.

**Proposed processing**
1. Associate spatially corresponding candidates using a validation-selected rule (for example, IoU and/or centroid distance).
2. Retain unmatched detector candidates and unmatched anomaly candidates as independent regions; absence of evidence from the other pathway is not a veto.
3. Calibrate or otherwise validate the detector confidence and anomaly score separately before comparing them. Do not directly add raw scores from different models.
4. Evaluate support, disagreement and missing evidence for each region.
5. Assign a verification state and routing priority while preserving both original pathway outputs and the association decision for auditability.

**Initial conceptual outcomes**

| Evidence condition | Proposed state | Next action |
|---|---|---|
| Known detector has strong evidence and anomaly pathway is also supportive | Corroborated | Continue to structural analysis |
| Known detector has strong evidence but anomaly evidence is weak | Detector-supported | Continue, retaining disagreement/uncertainty |
| Anomaly pathway is strong but no known class is predicted | Unclassified anomaly | Continue to structural analysis without inventing a class |
| Both pathways provide weak or conflicting evidence | Uncertain | Prioritise further analysis or human review |
| No candidate from either pathway | No candidate | Do not create a defect finding |

These are conceptual states. The exact thresholds, confidence calibration, association rule and decision function must be defined and validated experimentally. Do not copy a formula from another paper and present it as the project's original method.

**CGCV evaluation**
- Region matching precision/recall.
- Agreement and disagreement analysis.
- False-positive reduction or sensitivity change relative to each pathway alone.
- Calibration and threshold sensitivity.
- Routing accuracy and uncertain-region handling.
- Ablation: detector only, anomaly only, simple fusion, and CGCV.

### 4.6 Central module — Region-Conditioned Structural Impact Analysis (RCSIA)

**Purpose:** Examine a flagged region in its local PCB layout context and estimate potential structural impact from measurable image evidence.

This is the main research module and should be designed as a reproducible computational method, not merely a prompt sent to an LLM.

**Input**
- Original PCB image.
- Region bounding box and optional anomaly map.
- CGCV state and pathway evidence.
- Board/image metadata.
- Optional reference layout, Gerber/ODB++, netlist or schematic when available.

**Proposed processing**
1. **Context-window construction:** Expand the region bounding box by a configurable margin, clip it to image boundaries and retain the transform to original coordinates. Keep both the defect crop and the larger context crop.
2. **Local structure extraction:** Identify or segment visible traces, copper regions, pads and holes in the context window. Select classical image processing, learned segmentation or hybrid methods only after a dataset feasibility test.
3. **Region-to-structure association:** Determine which extracted structures intersect, approach or lie within a defined neighbourhood of the flagged region. Store the association rule and confidence.
4. **Feature measurement:** Compute measurable properties appropriate to the available image quality, with pixel coordinates, units and measurement confidence.
5. **Relationship encoding:** Represent spatial relationships between the candidate region and nearby structures.
6. **Structural evidence assessment:** Compare the observed local structure and relationships with an appropriate reference. A reference may be a validated design/layout file, a matched normal region from the same board design, or an explicitly annotated baseline. Do not interpret a merely nearby structure as damaged.
7. **Impact assessment:** Produce a transparent evidence-based assessment. A categorical or numerical impact score must only be introduced after its target, formula and ground-truth protocol are defined and validated.
8. **Evidence packaging:** Store the original crop, context crop, overlays, measurements, reference source, method version, uncertainty and limitations.

**Operational separation between RCSIA and the agents**

RCSIA performs the shared computational work: context extraction, structure detection/segmentation, region-to-structure association, common geometric measurements and relationship construction. It returns a structured region-context record.

The specialist agents consume that record and perform domain-specific interpretation and verification. They should not independently repeat the same structure extraction or measurements unless a separately evaluated specialist method requires it. This separation avoids duplicated processing and makes the central method independently testable.

**Initial RCSIA record**
- Region identifier and original-image bounding box.
- Context-window coordinates and image references.
- Detected structures with type, geometry and extraction confidence.
- Region-to-structure associations and relationship attributes.
- Measurements with units, coordinate system and uncertainty.
- Reference source (if any) and comparison result.
- Evidence-backed observations, unresolved questions and human-review flag.

**Important:** If no reference layout, normal template or structural ground truth exists, RCSIA can still extract and describe local structural evidence, but it cannot reliably conclude that a measurement is abnormal or that a structure has been damaged. In that case, report the measured context and uncertainty rather than claiming a validated impact score.

**Candidate measurable features**

| Structural area | Candidate image-derived measurements |
|---|---|
| Trace | Apparent continuity, local width, direction/orientation, curvature, gap length, nearby trace distance |
| Copper geometry | Connected visible copper area, boundary irregularity, local area change, clearance to neighbouring visible structures |
| Pad | Visible pad area, shape deviation, edge damage, proximity to detected anomaly |
| Hole | Hole centre, apparent diameter, circularity, edge irregularity, pad-to-hole geometric relationship |
| Region context | Number/type of nearby structures, intersection/overlap, minimum distance, local density |

These are candidate features, not guaranteed measurements. Their reliability depends on image resolution, contrast, illumination, camera angle and whether the PCB is single-layer or multilayer. Calibrate measurements against annotated data or physical/layout ground truth wherever possible.

**Spatial relationship representation**

A region can be represented with a local structure graph:

- Nodes: candidate defect/anomaly region and detected local PCB structures.
- Node attributes: structure type, geometry, confidence and image coordinates.
- Edges: intersects, overlaps, adjacent-to, within-distance, aligned-with or near.
- Edge attributes: distance, overlap ratio, orientation difference or other measurable relation.

This graph is a possible internal representation for RCSIA. A graph alone is not the novelty claim; the research question is whether region-conditioned structural measurements and relationships yield reliable, useful impact assessments.

**Output per region**
- Structural elements found.
- Measurements with units and coordinate references.
- Relationships to the flagged region.
- Potential impact category (only if defined and validated).
- Evidence references/overlays.
- Confidence/uncertainty.
- Unsupported inferences and limitations.
- Human-review flag where evidence is insufficient.

**Critical limitation:** Without layout/netlist information, report visual or geometric evidence. Do not claim a confirmed broken net, short circuit, electrical isolation or functional failure from a photograph alone.

### 4.7 Adaptive specialist agent analysis

The specialist agents consume the shared RCSIA region-context record. RCSIA owns common image processing and geometric feature extraction; agents own domain-specific interpretation, checks and evidence-backed conclusions. Agents must not duplicate the same extraction pipeline or silently replace measured values. Each finding must cite the relevant region and structural-evidence identifiers.

Their role is to perform focused analysis and return structured findings—not to independently invent a defect label or produce unsupported engineering conclusions.

#### A. Trace and Connectivity Agent

**Focus**
- Visible trace continuity around the region.
- Apparent gaps, narrowing, damage or geometric interruption.
- Nearby trace spacing and proximity.
- Connectivity checks only when reliable layout/netlist information is supplied.

**Expected output**
- Trace observations and measurements.
- Evidence/overlay references.
- Whether continuity is visually supported, visually interrupted or indeterminate.
- Connectivity status only when verified from suitable design data.

#### B. Copper Geometry Agent

**Focus**
- Copper region boundaries and visible geometry.
- Local copper area and shape.
- Apparent irregularity, missing copper or excess copper.
- Clearance and proximity to neighbouring structures.

**Expected output**
- Geometry measurements.
- Boundary/area observations.
- Nearby structure relationships.
- Confidence and evidence references.

#### C. Pad and Hole Integrity Agent

**Focus**
- Pad shape and visible boundary.
- Hole position, apparent diameter and edge condition.
- Pad-to-hole alignment and local damage.
- Whether the image resolution supports a reliable assessment.

**Expected output**
- Pad/hole measurements and observations.
- Alignment/edge condition.
- Evidence references and uncertainty.

#### Adaptive routing

Routing should depend on the region's detected structures and evidence:

- Trace-related evidence → Trace and Connectivity Agent.
- Copper-region evidence → Copper Geometry Agent.
- Pad/hole evidence → Pad and Hole Integrity Agent.
- Mixed or ambiguous evidence → multiple relevant agents.
- Insufficient image evidence → mark for human review rather than forcing a conclusion.

The router should use explicit rules or a validated routing policy. The reason for every routing decision must be logged. Agents may process separate regions concurrently; the same agent may batch several regions while keeping each result separately keyed by `region_id`.

### 4.8 Evidence fusion and board-level decision

**Purpose:** Combine region-level findings without losing traceability.

For each region, fuse:
- Known detector evidence.
- Anomaly evidence.
- CGCV state.
- RCSIA structural measurements.
- Specialist agent observations.
- Uncertainty and review status.

Then produce a board-level summary:
- Number of candidate regions.
- Number of known-class detections.
- Number of unclassified anomalies.
- Region-level assessment distribution.
- Regions requiring human review.
- Overall inspection status based on a documented decision policy.

Do not use an arbitrary sum of confidence scores from different models. Their scores may not be calibrated or directly comparable. Define and validate a fusion policy; keep the individual evidence values visible.

### 4.9 LLM-based structured inspection report

The LLM is the reporting and explanation layer, not the source of visual truth.

**Allowed input:** Structured outputs from the detector, anomaly pathway, CGCV, RCSIA and specialist agents.

**Responsibilities**
- Summarise evidence by region.
- Explain why a region was routed to a specialist.
- Present measured properties and uncertainty.
- Distinguish confirmed observations from potential impact.
- Summarise board-level findings.
- Identify missing evidence and recommend human review where needed.

**Restrictions**
- No invented region IDs, classes, dimensions or measurements.
- No unsupported electrical or functional claims.
- No changing the model's region status without an explicit validated rule.
- Every factual statement should map to a structured evidence item.
- Validate generated report fields against the source evidence before display.

---

## 5. Data strategy and feasibility gates

The repository currently contains a `PCB_DATASET` directory with `Annotations`, `PCB_USED`, `images` and rotation-related assets. The exact annotation schema, image-to-annotation mapping, class distribution and normal-image availability must be audited before finalising the training protocol.

### 5.1 Dataset audit

Before implementing new models, produce a dataset audit containing:

- Number of unique physical boards/designs.
- Number of images and image dimensions.
- Annotation format and bounding-box validity.
- Defect classes and per-class sample counts.
- Normal/defect-free image count.
- Duplicate and near-duplicate images.
- Rotation/augmentation relationships.
- Whether trace, copper, pad and hole structures are annotated.
- Whether any Gerber, ODB++, netlist or schematic files are available.
- Whether the images are single-layer, multilayer, bare-board or assembled-board images.

### 5.2 Feasibility decision

| Requirement | If available | If unavailable |
|---|---|---|
| Normal PCB images per board design | Fit an unsupervised anomaly pathway and validate false alarms on held-out normal boards | Do not assume the anomaly pathway is feasible; collect/curate representative normal examples first |
| Structural masks/labels | Train and quantitatively evaluate structure extraction | Annotate a representative subset; prototype classical/hybrid extraction and report its limitations |
| Layout/netlist data | Verify electrical connectivity and design-level relationships | Restrict claims to visible geometry and apparent trace continuity |
| Impact ground truth or expert-reviewed criteria | Evaluate an explicitly defined impact assessment | Report structural measurements/relationships only; do not claim validated impact prediction |
| Calibrated image scale/design geometry | Report physical dimensions where the calibration is valid | Report pixel measurements only; do not label pixels as millimetres |
| Multiple board designs | Evaluate cross-design generalisation | Explicitly limit conclusions to represented board types |

### 5.3 Data splitting

- Split by physical board/design or source board identity where possible, not randomly by image alone.
- Keep rotations, crops and augmented versions of one source image in the same split.
- Use training data for model fitting, validation data for threshold/model selection and test data only for final evaluation.
- Report per-class and per-board results to expose imbalance and design-specific behaviour.

---

## 6. Experimental plan and evaluation

The evaluation must test each component and the central contribution separately. A complete system score alone cannot show which component helped.

### Experiment 1 — Known-defect detector baseline

Evaluate the existing Swin Transformer + FPN + Faster R-CNN detector.

**Metrics**
- Precision, recall and F1 by class.
- AP per class and mAP at declared IoU thresholds.
- Confusion matrix.
- Inference latency and memory.
- Small-object performance.

### Experiment 2 — Unsupervised anomaly pathway

Train/fit the selected anomaly method using normal training images.

**Metrics**
- Image-level AUROC/AP where labels support it.
- Pixel-level AUROC/AP where pixel masks exist.
- Region-level localisation metrics where region ground truth exists.
- False-positive rate on normal boards.
- Per-board/design performance.

Do not report pixel-level metrics if the dataset has no valid pixel-level ground truth.

### Experiment 3 — CGCV

Compare:
1. Known detector alone.
2. Anomaly pathway alone.
3. Simple union/score fusion baseline.
4. CGCV.

**Metrics**
- Candidate-region precision and recall.
- False-positive and false-negative changes.
- Agreement/disagreement distribution.
- Uncertain-region rate.
- Routing outcomes and calibration.

### Experiment 4 — Structural feature extraction

Evaluate each supported structure type separately.

**Metrics where ground truth exists**
- Segmentation IoU/Dice.
- Detection precision/recall.
- Measurement MAE or relative error for width, diameter, area and distance.
- Relationship classification precision/recall/F1.

If no labels exist initially, annotate a representative evaluation subset and report inter-annotator agreement where feasible. Qualitative visual examples alone are not sufficient to establish measurement accuracy.

### Experiment 5 — RCSIA (central contribution)

Compare defect-only evidence with defect-plus-context structural evidence.

Possible baselines:
- Defect classification/localisation only.
- Region crop analysis without surrounding context.
- Context-window measurements without relationship modelling.
- Full RCSIA with structural relationships.

**Evaluation protocol (define before model development)**
1. Define the unit of evaluation as a candidate region with a fixed context window.
2. Create a manually reviewed subset with structure annotations and measurements for the features the image can reliably support.
3. Record annotation guidance, coordinate conventions, pixel scale/calibration (if any), and reviewer agreement.
4. Establish the reference used to judge a measurement: design file, matched normal region, expert annotation or another explicitly described source.
5. Compare the following variants: defect crop only; context crop without explicit relationships; context plus measured relationships; full RCSIA.
6. Report extraction/measurement error and uncertainty. Evaluate an impact category only if expert-reviewed ground-truth labels and a reproducible label protocol are available.

**Possible evaluation targets**
- Structural attribute extraction accuracy.
- Measurement error for supported geometric features.
- Relationship detection precision/recall/F1.
- Agreement with expert inspection on a labelled subset.
- Evidence completeness and uncertainty calibration.
- Impact-category performance only where reliable ground truth exists.

If reliable impact labels cannot be collected, evaluate RCSIA as a structural evidence extraction and assessment method. Do not claim predictive functional-impact accuracy.

### Experiment 6 — Specialist routing and agents

Compare adaptive routing with:
- All agents on every region.
- A single general analysis agent.
- Rule-based routing without specialist analysis.

**Metrics**
- Specialist finding correctness against annotated/expert-reviewed cases.
- Routing precision/recall.
- Agent calls per region.
- Latency and compute cost.
- Evidence completeness.
- Unsupported-claim rate.

### Experiment 7 — Full system ablation

Run controlled ablations:

| Variant | Components |
|---|---|
| A | Known detector only |
| B | Known detector + anomaly pathway |
| C | B + CGCV |
| D | C + RCSIA |
| E | D + adaptive specialist agents |
| F | Full system + LLM report |

This makes it possible to measure the incremental contribution of each component. The main research claim should be supported by the comparison involving RCSIA, not only by the full pipeline.

---

## 7. Implementation roadmap

### Phase 0 — Repository and dataset audit

- [ ] Inspect current training and inference code.
- [ ] Document the existing detector configuration and checkpoint.
- [ ] Audit annotation format and image mappings.
- [ ] Identify normal images and board/design identities.
- [ ] Check for layout/netlist/Gerber assets.
- [ ] Determine whether structural masks or impact labels exist.
- [ ] Create a dataset audit report and freeze train/validation/test split.

**Exit criterion:** The team knows which modules can be trained and which claims the dataset can support.

### Phase 1 — Stabilise known-defect inference

- [ ] Verify detector preprocessing and coordinate transforms.
- [ ] Verify all predicted boxes on original images.
- [ ] Evaluate class-wise performance.
- [ ] Add stable region IDs and model metadata.
- [ ] Add tests for empty detections, multiple detections and edge-of-image boxes.

**Exit criterion:** Reliable, reproducible known-defect predictions.

### Phase 2 — Implement anomaly detection

- [ ] Select a method after dataset audit.
- [ ] Fit/train using normal training data only.
- [ ] Generate anomaly maps.
- [ ] Convert maps into candidate regions.
- [ ] Tune thresholds on validation data.
- [ ] Evaluate on held-out boards.

**Exit criterion:** Anomaly candidates and evaluation metrics are available.

### Phase 3 — Common region schema and CGCV

- [ ] Define common candidate-region schema.
- [ ] Implement region association across pathways.
- [ ] Define confidence calibration approach.
- [ ] Formalise CGCV states and routing policy.
- [ ] Store decision reasons and original evidence.
- [ ] Run simple-fusion versus CGCV experiments.

**Exit criterion:** Every candidate region has a reproducible verification state.

### Phase 4 — Structural extraction and RCSIA prototype

- [ ] Build context-window extraction with coordinate preservation.
- [ ] Select a representative subset for structure annotation.
- [ ] Prototype trace, copper, pad and hole extraction.
- [ ] Implement candidate geometric measurements.
- [ ] Build region-to-structure relationships.
- [ ] Define an evidence schema and uncertainty representation.
- [ ] Compare crop-only and context-aware analysis.
- [ ] Validate measurements against ground truth.

**Exit criterion:** RCSIA returns reproducible, measurable, region-specific structural evidence.

### Phase 5 — Specialist agents and adaptive routing

- [ ] Refactor specialist agents to consume region-level evidence.
- [ ] Implement trace/connectivity, copper geometry, and pad/hole roles.
- [ ] Add rule-based or validated adaptive routing.
- [ ] Support batching without merging region identities.
- [ ] Add per-agent evidence and latency logging.
- [ ] Compare adaptive routing against all-agent and single-agent baselines.

**Exit criterion:** Agents return structured findings for the regions routed to them.

### Phase 6 — Evidence fusion and reporting

- [ ] Define board-level decision policy.
- [ ] Fuse findings while preserving per-region evidence.
- [ ] Create report schema.
- [ ] Restrict LLM to evidence-backed reporting.
- [ ] Validate report references and numeric fields.
- [ ] Add deterministic fallback report when the LLM is unavailable.

**Exit criterion:** Every report statement is traceable to evidence.

### Phase 7 — Frontend, testing and final evaluation

- [ ] Display known detections and anomaly heatmaps separately.
- [ ] Show region-level CGCV state and routing reason.
- [ ] Show context crops, structural overlays and measurements.
- [ ] Show each specialist's evidence.
- [ ] Show board-level decision and human-review flags.
- [ ] Add end-to-end, unit and regression tests.
- [ ] Run full ablation and held-out test evaluation.
- [ ] Document limitations and reproducibility details.

**Exit criterion:** The system and its research claims are supported by reproducible experiments.

---

## 8. Proposed software architecture and repository mapping

The repository already has a FastAPI backend, a LangGraph orchestration layer, detector/agent services and a frontend. The proposed work should extend this structure rather than replace it wholesale.

### 8.1 Current relevant files observed in the repository

| Existing path | Current role |
|---|---|
| `Source Codes/demo/backend/services/detection_service.py` | SwinV2/FPN/Faster R-CNN inference |
| `Source Codes/demo/backend/services/agent_service.py` | Instantiates detector, specialist agents, supervisor and graph |
| `Source Codes/demo/backend/orchestration/graph.py` | Current detection → parallel specialist fan-out → aggregation → supervisor flow |
| `Source Codes/demo/backend/orchestration/state.py` | Current LangGraph state definition |

The current graph sends detections to all four existing agents in parallel, including a board-assessment agent. This is not yet the proposed per-region CGCV and adaptive specialist-routing workflow. The target design should keep image-level preprocessing and parallel model inference separate from region-level processing. For each region, fan out only to the relevant specialist agents, then join all required outputs by region identifier. Use a reducer or keyed result map that merges distinct region/agent results without one parallel task overwriting another. A board-level assessment should run after region findings have been collected, not as an indistinguishable peer of every region specialist.

### 8.2 Suggested target module layout

Names below are a proposed organisation; adapt them to the actual package structure after inspecting the full backend tree.

```text
backend/
├── services/
│   ├── detection_service.py          # Existing known-defect detector
│   ├── anomaly_service.py            # New unsupervised anomaly pathway
│   ├── region_service.py             # Common region schema and matching
│   ├── cgcv_service.py               # Region-level cross-verification
│   ├── structural_analysis_service.py# RCSIA feature/relationship extraction
│   ├── fusion_service.py             # Region and board-level evidence fusion
│   └── report_service.py             # Evidence-constrained report generation
├── agents/
│   ├── trace_integrity_agent.py
│   ├── copper_geometry_agent.py
│   ├── hole_edge_integrity_agent.py
│   └── supervisor.py
└── orchestration/
    ├── state.py                      # Region-level and board-level state
    └── graph.py                      # Conditional region routing and fan-in
```

Do not create every proposed file at once. First define data contracts and tests, then move responsibilities into modules as the implementation grows.

### 8.3 Proposed LangGraph flow

```mermaid
flowchart TD
    S([START]) --> P[Validate and preprocess image]
    P --> K[Known defect inference]
    P --> U[Unsupervised anomaly inference]
    K --> R[Build common candidate regions]
    U --> R
    R --> V[CGCV per region]
    V --> X[Build structural context / RCSIA]
    X --> Q{Which structures are relevant?}
    Q -->|Trace evidence| T[Trace agent]
    Q -->|Copper evidence| C[Copper agent]
    Q -->|Pad or hole evidence| H[Pad and hole agent]
    Q -->|Mixed evidence| M[Run relevant agents in parallel]
    Q -->|Insufficient evidence| HR[Human review flag]
    T --> F[Collect region findings]
    C --> F
    H --> F
    M --> F
    HR --> F
    F --> A[Aggregate all regions]
    A --> D[Board-level decision]
    D --> L[Evidence-grounded report]
    L --> E([END])
```

The diagram is conceptual. In implementation, use stable region identifiers and LangGraph reducers/aggregation that safely merge concurrent results. A region can be routed to multiple agents; the graph must wait for the required agent results before finalising that region. Regions with no reliable structural evidence should bypass specialist conclusions and enter a review-required state. The board-level assessment runs after all region branches have joined.

### 8.4 Suggested region state

A region-level record should conceptually contain:

```python
{
    "region_id": "region_001",
    "image_id": "image_001",
    "bbox_xyxy": [x1, y1, x2, y2],
    "known_detection": {...},       # nullable
    "anomaly_evidence": {...},      # nullable
    "cgcv": {
        "state": "corroborated | detector_supported | unclassified_anomaly | uncertain",
        "reason": "..."
    },
    "structural_context": {
        "context_bbox": [...],
        "structures": [...],
        "measurements": [...],
        "relationships": [...],
        "uncertainty": [...]
    },
    "routed_agents": ["trace", "copper"],
    "agent_findings": {},
    "review_required": False
}
```

This is a conceptual data contract, not a final Pydantic schema. Define strict types, validation rules, coordinate conventions and nullable fields before wiring the graph.

---

## 9. Risks and mitigation

| Risk | Why it matters | Mitigation |
|---|---|---|
| Insufficient normal images | Unsupervised anomaly model may learn incomplete normal variation | Audit/collect normal images per board type |
| PCB design variation | Legitimate layout differences may be flagged as anomalies | Group by board design; condition or fit normal models appropriately |
| Tiny defects / low resolution | Structural measurements may be unreliable | Preserve resolution, quantify minimum measurable feature size, mark uncertainty |
| No structure annotations | Cannot objectively validate trace/pad/hole extraction | Annotate a representative subset |
| No netlist/layout data | Image cannot prove electrical connectivity | Restrict to visual/geometric evidence or obtain design data |
| Unlabelled impact outcomes | Cannot validate functional impact prediction | Evaluate structural evidence first; create expert-reviewed impact labels if feasible |
| Confidence scales differ | Detector and anomaly scores are not directly comparable | Calibrate and validate CGCV rather than summing raw scores |
| LLM hallucination | Report may overstate findings | Structured evidence input, schema validation and deterministic fallback |
| Too many agent calls | Latency and cost increase | Adaptive routing and batching by specialist |
| Data leakage | Inflated test performance | Split by source board/design before augmentation |

---

## 10. Research validation and novelty discipline

The project should not claim that the following are novel merely because they are included together:

- Swin Transformer with Faster R-CNN.
- Supervised detection plus unsupervised anomaly detection.
- A multi-agent workflow.
- Graph representation of PCB structures.
- An LLM-generated inspection report.

These are design choices or combinations that require comparison with prior work.

The candidate contribution to investigate is the **specific formulation and evaluation of region-conditioned structural impact analysis**: how local PCB context is constructed, how defect-to-structure relationships are measured, how those measurements produce an impact assessment, and whether that improves a defined inspection outcome.

Before stating novelty in a paper:
1. Search prior work for PCB defect impact assessment, region-context analysis, structure-aware inspection, trace/pad/copper relationship modelling and agent-based PCB diagnosis.
2. Compare the closest methods in terms of inputs, structural features, outputs, labels and evaluation.
3. Identify exactly what is absent or insufficient in those methods.
4. Define the proposed method mathematically and operationally.
5. Demonstrate the difference through controlled baselines and ablations.
6. Use cautious wording until the evidence supports a novelty claim.

A defensible research contribution may ultimately be narrower than the full architecture. If the data cannot support validated impact labels, focus the claim on region-conditioned structural evidence extraction and assessment rather than functional-impact prediction.

---

## 11. Expected research outputs

1. A reproducible known-defect detection baseline.
2. An evaluated unsupervised anomaly pathway, if dataset feasibility is established.
3. A formal CGCV region-level verification policy.
4. A region-conditioned structural context and measurement representation.
5. An RCSIA method evaluated against crop-only and other baselines.
6. Adaptive specialist agents with traceable region-level outputs.
7. Board-level evidence fusion and structured reporting.
8. A complete evaluation with ablations, limitations and reproducibility details.

These are planned deliverables, not completed results.

---

## 12. Immediate next actions

The next work should be done in this order:

1. **Audit the dataset and annotations.** Establish board identities, normal-image availability, annotation types, image dimensions and available structural/layout ground truth.
2. **Run an RCSIA feasibility prototype early.** On a small, representative and manually reviewed subset, test context extraction, trace/copper/pad/hole extraction and geometric measurement reliability. This is a feasibility experiment, not a claim of completed impact prediction.
3. **Freeze the common region data contract.** Define stable IDs, original-image coordinates, source-pathway evidence, uncertainty and evidence references.
4. **Stabilise the existing SwinV2 detector.** Establish a reproducible known-defect baseline and verify aspect-ratio handling and coordinate transforms.
5. **Decide the exact RCSIA target and evaluation protocol.** Define what can be measured, what reference is available and whether expert-reviewed impact labels can be obtained. Do not implement an impact classifier before defining defensible ground truth.
6. **Implement the anomaly pathway only if normal-data feasibility is established.**
7. **Formalise CGCV and adaptive routing**, then refactor the LangGraph workflow around region-level state and safe fan-in.
8. **Complete evidence fusion, reporting, frontend integration and ablation studies.**

**First implementation milestone:** Produce a small end-to-end prototype on a few representative PCB images that displays (a) known detections, (b) anomaly candidates if available, (c) one region's context crop, (d) extracted structural measurements and (e) a traceable region-level assessment. This will test the central idea before investing in the complete multi-agent workflow.

---

## 14. Implementation progress on `feature/rcsia-implementation`

This section records repository implementation status. It does not change the research objectives or claim experimental validation.

### 14.1 Implemented foundation

- Added `backend/services/region_analysis_service.py`.
- Added a common candidate representation for known-detector outputs and optional anomaly candidates.
- Added region association using configurable IoU matching.
- Preserved detector-only and anomaly-only candidates; unmatched candidates are not discarded.
- Kept detector confidence and anomaly score as separate fields; no uncalibrated score fusion is performed.
- Added context-window extraction in original-image coordinates.
- Added generic image-derived measurements: bounding-box dimensions/area, edge density, contour count/areas and line-segment count.
- Added explicit uncertainty and reference-comparison fields.
- Extended LangGraph state with region candidates, region contexts, optional anomaly candidates and CGCV summary.
- Inserted a region-analysis node between known-defect detection and the existing specialist fan-out.
- Added focused tests for candidate retention, pathway association, invalid boxes and context-window clipping.

### 14.2 Current limitations

- The anomaly pathway is not implemented or connected to a trained model. The service accepts optional anomaly candidates so the interface can be integrated later.
- The current RCSIA foundation extracts generic context and image geometry. It does not yet semantically segment or classify traces, copper regions, pads or holes.
- No reference-layout comparison, calibrated physical measurement or validated structural-impact score is implemented.
- Existing specialist agents still run through the previous unconditional parallel fan-out and still consume detector outputs. Adaptive region-level routing and specialist consumption of RCSIA records remain future work.
- The current CGCV association uses IoU with a configurable default threshold. This is an initial engineering baseline, not a validated research decision rule.
- The tests have been added but must be executed in the project's supported backend environment before the implementation can be considered verified.

### 14.3 Next implementation gate

Before adding semantic PCB-structure extraction or adaptive routing:

1. Run the new unit tests and the existing backend test suite.
2. Inspect dataset normal-image availability and board/design grouping.
3. Select a representative image subset and manually annotate visible PCB structures.
4. Evaluate whether the current image resolution supports reliable structure extraction.
5. Compare geometric measurements and region associations against annotations.
6. Select and validate the next extraction method based on those results.

Do not describe this foundation as a completed RCSIA system. It is the first region-level implementation step toward the proposed method.


### 14.2 Specialist integration progress

The specialist workflow now receives the shared CGCV region candidates and RCSIA context records. The base agent normalises known-defect candidates into the existing specialist input schema and provides only matching region contexts to each specialist. The board-level agent can also retain anomaly-only candidates without inventing a known defect class; unclassified candidates are excluded from the class-coloured detector overlay.

The graph passes `region_candidates` and `region_contexts` to all four specialist agents. Existing detector-only calls remain supported for compatibility.

Image-only OpenCV rules that previously used the word "CONFIRMED" have been relabelled as candidate/image-evidence observations where their measurements do not establish a defect or electrical condition. In particular, image geometry alone cannot confirm an electrical short, trace connectivity, or an absent drill aperture without suitable reference evidence.

New integration tests cover specialist selection from CGCV records, matching context selection, and retention of unclassified anomaly candidates. These tests have been added but have not yet been executed in a project runtime.

**Still not implemented:** a trained anomaly detector, semantic trace/pad/hole extraction, calibrated confidence gates, design-reference comparison, validated structural-impact scoring, evidence-based adaptive specialist routing, and end-to-end runtime validation.


### 14.3 Adaptive specialist routing and evidence-bound reporting

The graph now selects specialist nodes from the known detector classes present in the region set. The board-level agent always runs. Trace analysis is routed for Open_circuit/Short, copper analysis for Spur/Spurious_copper, and hole/edge analysis for Missing_hole/Mouse_bite. Anomaly-only regions remain unclassified and are retained for board-level review; the router does not invent a semantic class.

The specialist OpenCV outputs were revised to report measured image geometry as candidate evidence. Generic edge density, Hough segments and contours are not treated as proof of an open circuit, electrical short, isolated copper, missing drill aperture or board-edge damage. The board summary reports candidate distribution only and no longer describes it as manufacturing exposure.

Report aggregation now retains anomaly-only region IDs. The report payload includes the RCSIA measurements, observations, uncertainty and reference/impact status. Report validation handles absent visual-validation lists and classless anomaly regions.

### 14.4 Optional PatchCore pathway

An optional ResNet18 feature-memory-bank anomaly pathway and normal-only training entry point have been added:

- Source Codes/demo/backend/services/patchcore_service.py
- Source Codes/demo/backend/scripts/train_patchcore.py

The graph invokes this pathway only when PCB_ANOMALY_CHECKPOINT points to an existing trained checkpoint. Without a checkpoint, anomaly inference is explicitly marked disabled and the known-defect pathway continues to run. The training script requires a user-supplied directory of curated normal images and must not be pointed at the six labelled defect folders.

The memory-bank distance is an anomaly score, not a defect probability. The initial threshold is estimated from training-normal descriptors and still requires validation-set calibration and held-out evaluation. No checkpoint has been trained or committed as part of this code change.

### 14.5 Current implementation limits and required validation

The following items remain data- or experiment-dependent and must not be represented as completed results:

1. The repository's PCB_DATASET inventory has not yet established a curated, defect-free image set suitable for PatchCore. The PCB_USED folder name alone is not evidence that its contents are normal.
2. Semantic segmentation/classification of traces, copper regions, pads and holes is not implemented. RCSIA now records contour/line image primitives and geometric proximity relationships, but does not assign PCB structure identities.
3. Reference-layout comparison, physical calibration, netlist connectivity verification and validated structural-impact scoring require corresponding design data, calibration or expert annotations.
4. PatchCore threshold calibration, model training, inference quality and anomaly metrics require normal training images, validation anomalies and an untouched test split.
5. Adaptive routing is based on known defect class. Unclassified anomaly candidates are routed to board-level review until structural evidence or labels justify specialist assignment.

Tests have been added for report aggregation and anomaly-only validation, but the repository test suite and end-to-end graph have not been executed in this environment. Run the backend tests and a real inference smoke test before treating the branch as runtime-verified.


### 14.6 Code-review corrections

A follow-up code review on `feature/rcsia-implementation` corrected several implementation risks:

- PatchCore threshold calibration now holds out complete normal images rather than calibrating against the same patch descriptors stored in the memory bank. A degenerate zero threshold is rejected.
- PatchCore checkpoint loading uses PyTorch's restricted `weights_only=True` loader and validates checkpoint fields, input size, memory-bank shape and threshold before loading the model.
- PatchCore inference validates RGB uint8 input. The optional anomaly model is disabled safely if its checkpoint cannot load, and inference errors no longer abort the supervised inspection path.
- Unclassified anomaly candidates no longer appear as a `None` defect class in specialist class counts; report validation uses the consistent `Unclassified anomaly` label.
- Added tests for PatchCore checkpoint/input validation and unclassified candidate counting.

These corrections have been committed, but no GitHub Actions run was found for the reviewed commits and tests have not been executed in a local runtime. The branch remains unverified until backend tests and real model smoke tests are run.
