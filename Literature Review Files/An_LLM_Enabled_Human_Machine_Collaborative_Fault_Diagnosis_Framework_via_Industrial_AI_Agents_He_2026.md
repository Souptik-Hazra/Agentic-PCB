# Literature Review: An LLM-Enabled Human–Machine Collaborative Fault Diagnosis Framework via Industrial AI Agents

> **Source basis:** Yiming He, Chao Zhao, Yunkang Cao and Weiming Shen, *IET Collaborative Intelligent Manufacturing* (2026), 14-page original research article, DOI: [10.1049/cim2.70080](https://doi.org/10.1049/cim2.70080).
>
> **Scope note:** This paper studies mechanical-equipment fault diagnosis using vibration/sensor signals. It is **not** a PCB image-defect detection paper and does not report PCB data, PCB defect classes, object-detection/segmentation experiments, or PCB inspection results. Its relevance to the proposed PCB project is primarily architectural and methodological (task orchestration, model selection, safeguards, human review), not direct evidence of PCB detection performance.

## 1. Paper Details

| Field | Details |
|---|---|
| Title | An LLM-Enabled Human–Machine Collaborative Fault Diagnosis Framework via Industrial AI Agents |
| Authors | Yiming He, Chao Zhao, Yunkang Cao and Weiming Shen |
| Year | 2026 |
| Journal | *IET Collaborative Intelligent Manufacturing*, 2026, Volume 8, Article e70080 |
| Publisher | John Wiley & Sons Ltd on behalf of The Institution of Engineering and Technology |
| DOI | [10.1049/cim2.70080](https://doi.org/10.1049/cim2.70080) |
| Article type | Original Research; open access |
| Received / revised / accepted | 30 April 2026 / 28 July 2026 / 11 August 2026 |
| Research objective | To develop and evaluate an LLM-enabled human–machine collaborative fault-diagnosis framework for dynamic, multisource and heterogeneous industrial tasks. The LLM interprets requests and coordinates task/model selection, while registered small-scale specialised models (SSMs) perform deterministic signal-level diagnosis. Task checks, model-applicability validation and human review are used to prevent uncertain LLM outputs from directly triggering diagnosis. |

The article's stated motivation is the difficulty of using a single specialised model for dynamic tasks involving heterogeneous machines, signals and operating conditions, combined with the limited human–machine interaction and task-reconfiguration capabilities of conventional SSM-based systems.

## 2. Problem Statement

The paper addresses two connected limitations in conventional intelligent fault-diagnosis deployments:

1. **Limited adaptability to dynamic multitasking under multisource heterogeneous information.** Industrial installations may include different machines and production processes. A conventional SSM is usually designed for a particular object and a predefined input format/task. Such systems are therefore difficult to switch flexibly among heterogeneous sources and diagnostic objects.
2. **Weak human–machine interaction and task organisation.** Conventional SSM systems primarily output fault probabilities for human interpretation. They do not necessarily provide a systematic mechanism for configuring and switching among several diagnostic tasks, interpreting natural-language instructions, or producing readable reports and evidence-grounded recommendations. Manual configuration by specialists with AI-development knowledge creates deployment effort, delay and cost.

The authors discuss the challenges of applying a single industrial large model (ILM) to all tasks as well: industrial signals differ in dimensionality, sampling frequency and feature distribution; cleaning and annotation require domain expertise; data silos and privacy restrictions make large-scale full-parameter training difficult.

The proposed response is not to replace specialised diagnostic networks with an LLM. Instead, the paper separates **task-level cognition** from **signal-level diagnosis**: an LLM organises the task, while already registered and validated SSMs retain the deterministic diagnosis role. Additional mechanisms check task-field reliability and model compatibility, and uncertain cases are stopped for human confirmation.

## 3. Dataset

### 3.1 Datasets and source characteristics

The experiments use three heterogeneous diagnostic sources: two public bearing datasets and one industrial CNC spindle-motor dataset.

| Dataset | Source / object | Paper-reported task split | Raw file type and input shape | Notes |
|---|---|---|---|---|
| CWRU | Case Western Reserve University bearing dataset; ten bearings with artificial faults under different loads | Cross-load: train at 0 HP, test at 3 HP | `.mat`; `[5120, 1]` | Ten classes in Table 2: three ball-fault diameters, three inner-race-fault diameters, three outer-race-fault diameters and normal. |
| PU | Paderborn University bearing dataset; the prose/Table 1 state fourteen bearings, but Table 3 lists fifteen bearing IDs | Cross-individual bearing split (training and test bearings are separated) | `.mat`; `[5120, 1]` | Three fault labels in Table 3: normal, outer ring and inner ring. The table identifies manufacturer labels IBU, FAG, MIK and MTK for individual bearings. |
| CNC spindle motor | Industrial dataset collected from CNC spindle motors; eighteen motors with single and compound faults | Motors 1–14 for training; motors 15–18 for test | `.xlsx`; `[5120, 4]` | Four-channel input. Fault labels include normal, front/rear bearing faults, assembly fault and imbalance; compound conditions occur. |

The paper's Table 1 gives the dataset-level objects, transfer tasks, file types and sample shapes. Tables 2–4 define which bearings/motors and operating conditions are used for training and testing. The article describes the CNC data as an industrial dataset; it does not provide a public download location in the paper. Table 4 encodes each CNC sample with a four-element tuple, but the paper does not explicitly define the semantic ordering of all four tuple positions in the table text. In particular, compound conditions such as 'rear-bearing fault and imbalance' should be reported with the original condition wording and tuple, not reinterpreted as a separately documented set of four independent fault classes.

### 3.2 Dataset size, classes and counts

The paper reports the number of bearing/motor identities and the per-window tensor shapes, but it does **not** provide a complete total count of raw windows/images for each dataset in the dataset summary. It would therefore be inaccurate to infer an overall sample count by multiplying identities by an assumed number of windows.

| Dataset | Identity count stated | Classes / labels described | Input shape |
|---|---:|---|---|
| CWRU | 10 bearings | 10 one-hot fault classes: 3 ball, 3 inner-race, 3 outer-race, 1 normal | `[5120, 1]` |
| PU | Paper prose/Table 1: 14; Table 3 enumerates 15 IDs (K001–K006, KA04, KA15, KA16, KA22, KI04, KI14, KI16, KI18, KI21) | 3 classes: normal, outer ring, inner ring | `[5120, 1]` |
| CNC spindle motor | 18 motors | Four-dimensional multi-label fault encoding shown in Table 4, including normal, bearing faults, assembly fault and imbalance, including compound states | `[5120, 4]` |

The separate agent-level evaluations also use: (i) a multimodal set of **1,000 samples** for task-field identification; (ii) a balanced SSM-selection set of **300 signals**, 100 from each source; (iii) **100 textual instructions** spanning four languages; and (iv) a separate audit of **51** incomplete, vague or conflicting instructions. These are evaluation-set sizes, not the total underlying dataset sizes.

### 3.3 Data split and preprocessing

- **CWRU:** training at 0 HP and testing at 3 HP, i.e. cross-load evaluation.
- **PU:** bearing identities are separated between train and test, i.e. cross-individual evaluation. Table 3 marks the individual bearing IDs in each subset. **Source inconsistency:** the narrative and Table 1 say fourteen bearings, but Table 3 visibly lists fifteen distinct IDs. This review preserves both statements rather than silently resolving the discrepancy.
- **CNC:** motors 1–14 are used for training and previously unseen motors 15–18 are used for test.
- **Window representation:** bearing inputs are single-channel windows of shape `[5120, 1]`; CNC motor inputs are four-channel windows of shape `[5120, 4]`.
- **Signal features for source recognition:** time-domain, frequency-domain and band-energy features are extracted together with channel structure. The detailed feature settings are reported in the experimental section; the method also uses feature standardisation and source prototypes.
- **Signal preprocessing for diagnosis:** each SSM has a registered preprocessing function, applied by the action module before inference. The paper does not provide a single shared preprocessing pipeline because the point of the SSM pool is to retain source/model-specific preprocessing and input requirements.
- **Calibration:** decision thresholds are fixed on held-out calibration samples before test experiments.

**Not reported as a global dataset specification:** a unified total number of raw windows, a separate validation split for every SSM, image counts, image resolution, image augmentation, PCB-style annotations, or a conventional train/validation/test percentage split. These should not be added to this review as if they were in the paper.

## 4. Methodology

### 4.1 Overall architecture

The proposed industrial AI agent follows a **perception–brain–action** loop. The paper formalises it as an agent comprising:

- **Perception module (`℘`):** Flexible Multimodal Cognitive Perception (FMCP).
- **Brain module (`ℬ`):** LLM-based task organisation, equipped with Knowledge-Guided Refinement Mechanism (KGRM).
- **Action module (`𝒜`):** Cognitive Deterministic Coupling Mechanism (CDCM), which checks applicability and invokes the registered SSM.
- **Knowledge base (`𝒦`):** source profiles, standard task terms, model configurations and historical diagnostic knowledge.
- **Model/operator library (`Φ`):** signal-processing operators and registered SSMs.
- **Prompt/protocol set (`ψ`):** prompts and structured language protocols for interpreting requests.

Figure 1 (page 4) depicts the industrial AI agent and its knowledge base, signal-processing/perception workflow, LLM-based brain, registered SSM library and reporting path. Figure 2 (page 5) details the reliability-enhanced FMCP workflow, including text and signal interpretation, verification, Accepted/Refined/Review states and human confirmation.

### 4.2 Flexible Multimodal Cognitive Perception (FMCP)

FMCP handles text-only, signal-only and combined text-plus-signal requests.

**Text pathway:** A structured prompt guides the LLM to interpret the operator's request and produce preliminary task fields: diagnosis object, signal source and requested model.

**Signal pathway:** The framework extracts time-domain, frequency-domain and band-energy features, together with channel-structure information, and compares standardised feature vectors against stored source profiles. A nearest-prototype distance is computed for each registered source; the nearest source becomes the **Rule-Based Prior Prompt (RPP)** estimate. This gives the LLM a numerical reference instead of asking it to identify the source from free-form text alone.

The **Signal-Feature Description Generation (SDG)** step converts selected signal characteristics and source distances into a text-readable description. The **Cognitive Matching Mechanism (CMM)** combines the structured prompt, textual request, new-signal description and historical source descriptions to form a preliminary JSON task.

**RPP-blind source check:** The authors identify a dependence problem: because CMM receives the RPP estimate, agreement between the two is not an independent confirmation. They therefore run a second LLM-based source check that receives signal-derived descriptions and historical source information but does not receive the discrete RPP source result or the source stated in the text. The second check returns a source estimate and a scalar confidence score; the score is a thresholding value, not a calibrated probability of correctness. The authors explicitly note that the two checks are still not statistically independent because they use the same underlying signal features.

**Automatic source confirmation:** The source is confirmed or completed automatically only when the RPP and RPP-blind estimates agree, the nearest-source distance and separation satisfy fixed thresholds, the signal format is registered and compatible with the candidate source, the blind-check score satisfies its threshold, and the signal is not judged out-of-distribution (OOD). Otherwise, the task is routed to human review. The thresholds are calibrated on separate held-out calibration samples before testing.

### 4.3 LLM brain and Knowledge-Guided Refinement Mechanism (KGRM)

The brain module organises the task but does not replace the professional diagnosis model. The LLM uses a role prompt and a **Structured Language Protocol (SLP)** to return a structured JSON record containing diagnosis object, signal source and requested model.

KGRM checks the generated fields against:

- predefined standard terms and valid object/source values;
- the signal information extracted by FMCP;
- historical source descriptions and stored relationships between objects, sources and models;
- the registered SSM library.

Missing fields can be completed only when the available text/signal evidence supports the proposed value. A source in the operator's text is not silently overwritten when signal checks conflict with it; the conflict is retained for review. A missing or unsuitable model is replaced only when the library contains **one unique recommended SSM** for the verified task. If there is no unique recommendation, human review is required.

KGRM produces one of three states:

| State | Meaning | Next action |
|---|---|---|
| **Accepted** | User-provided task information is complete and supported | Pass to CDCM |
| **Refined** | Missing or unsuitable fields were completed using sufficiently reliable signal evidence or a unique model recommendation | Pass to CDCM |
| **Review** | Ambiguity, conflicting source, unknown-source signal, unrecognised term or insufficient evidence remains | Stop before model execution and request human confirmation |

The verified instruction records the fields, state, reason for modifications and supporting information.

### 4.4 Cognitive Deterministic Coupling Mechanism (CDCM) and SSM execution

Each registered SSM is associated with a standard configuration:

`κ_f = <id_f, o_f, s_f, l_f, q_f, g_f, λ_f, w_f>`

where the configuration stores model identifier, supported diagnosis object, supported signal source, required signal length, channel count, preprocessing function, output-label mapping and validated checkpoint.

Before inference, CDCM performs binary checks for:

1. model identifier;
2. diagnosis object;
3. signal source;
4. signal length;
5. channel configuration;
6. preprocessing function;
7. output-label mapping; and
8. checkpoint availability/validity.

The SSM is executed only if **all** checks pass. For an Accepted or Refined task, CDCM applies the registered preprocessing, loads the selected checkpoint, performs SSM inference and maps the output to registered fault labels. If KGRM returned Review, or if source/model/input compatibility checks fail, execution is stopped. Runtime exceptions are recorded as failed executions.

The LLM may create a readable report containing the selected model, predicted category, probability values, review status and follow-up checks, but it must not alter the SSM's predicted category or probability values. Root-cause and maintenance statements require supporting evidence and registered review rules.

### 4.5 Complete algorithmic workflow

Algorithm 1 (page 6) can be summarised as follows:

1. Receive multimodal input, knowledge base, registered SSM library and prompt set.
2. Parse a text request when available.
3. When signal input is available, extract signal features, calculate the RPP source estimate, generate the preliminary task through CMM, and perform the RPP-blind source cross-check.
4. Check source agreement, signal-format compatibility and unknown-source/OOD status.
5. Verify and complete task fields through KGRM.
6. If KGRM requires review, return a review request without running a model.
7. Retrieve the selected SSM and run CDCM applicability checks.
8. If the SSM is not applicable, return a review request.
9. Otherwise, run registered preprocessing and deterministic SSM inference.
10. Construct a diagnostic record and a user-readable report.

### 4.6 LLMs, model pool and prompts

The end-to-end illustration in Figure 3 (page 8) uses **DeepSeek-8B**. The instruction-generation comparison in Table 6 (page 9) includes **LLaMA-7B**, **DeepSeek-1.5B**, **DeepSeek-8B** and **Qwen1.5-7B**. The authors compare models and prompt configurations rather than proposing one LLM as a signal classifier.

For task-field generation, 100 instructions include 60% English, 20% Chinese, 10% German and 10% French. Declarative, imperative and interrogative phrasing are represented, with spelling errors, missing words, redundant terms and interference sentences. A valid result must correctly identify the diagnosis object, source and requested model in JSON; JSON field order may vary.

The SSM library is heterogeneous. The paper identifies WDCNN, MSMCNN and CFSPT in the architecture/example and compares a broader set of eight unified-model baselines in Table 11. The source-specific selected models for latency reporting are CWRU-WDCNN, PU-MSMCNN and CNC-CFSPT. Exact SSM architecture hyperparameters, optimiser settings, epoch counts, batch sizes, learning-rate schedules and checkpoint-training procedures are not comprehensively specified in the article; they should not be fabricated.

### 4.7 Annotation and training procedure

The paper does **not** describe a new PCB-style manual annotation process. Fault labels and dataset task protocols are shown in Tables 2–4. For the model-selection baselines, the Random Forest (RF) and mixture-of-experts (MoE) gate use 1,500 labelled source samples; the proposed LLM agent and nearest-prototype method require no additional labelled samples to train a separate selector. Few-shot RF and RF–LLM fusion are evaluated using 1, 5 and 10 labelled samples per source. The few-shot methods are evaluated over five runs, with means and standard deviations reported.

The diagnostic SSMs are already registered with validated checkpoints and configuration metadata. The paper's contribution is the orchestration, verification and selection framework around them, not a new end-to-end training recipe for all SSMs.

## 5. Experimental Setup and Evaluation

### 5.1 Hardware and software

| Item | Paper-reported setup |
|---|---|
| Deep-learning framework | TensorFlow 2.10 |
| GPU | NVIDIA GeForce RTX 3070 Ti |
| GPU memory | 8 GB |
| LLM in end-to-end example | DeepSeek-8B |
| LLM evaluation candidates | LLaMA-7B, DeepSeek-1.5B, DeepSeek-8B, Qwen1.5-7B |

The paper does not clearly report CPU model, system RAM, operating system, exact inference precision/quantisation, or full training hyperparameters.

### 5.2 Evaluation protocols and metrics

The paper separates distinct questions and reports different metrics for each:

| Evaluation | Test material | Metrics / purpose |
|---|---|---|
| Task-field understanding / FMCP | 1,000 multimodal samples | Accuracy for source, diagnosis object and requested model; average task-field accuracy; FMCP ablation |
| Instruction robustness | 100 multilingual/disturbed text instructions | Correct JSON task-field generation accuracy |
| Incomplete/vague/conflicting task audit | 51 instructions | Number resolved by primary process, term checking, JSON repair and unresolved review; unsupported-field incidence |
| SSM selection | Balanced 300-signal set, 100 per source | Source/SSM selection accuracy and final diagnosis accuracy |
| Few-shot selection | 1, 5, 10 labelled samples per source; five runs | Mean ± standard deviation of selection accuracy |
| Reliability / conflicting inputs | Complete and conflicting-source instructions; incompatible-model tests | Automatic diagnosis rate, routing accuracy, incorrect SSM invocation, correct selection and manual-review rate |
| Unknown-source detection | Leave-one-domain-out evaluation | AUROC, unknown-source recall and false-review rate on known-source signals |
| SSM diagnostic capability | Source/model known in advance | Accuracy, F1-score, recall and precision |
| Deployment efficiency | Routing and signal-window inference | Mean latency and, for LLM router, P95 latency |

### 5.3 Task-field identification and FMCP ablation

Table 5 (page 9) reports task-field identification accuracy for the 1,000-sample multimodal test set.

| Method | Source (%) | Object (%) | Model (%) | Average (%) |
|---|---:|---:|---:|---:|
| P-CMM | 51.5 | 52.4 | 52.3 | 52.07 |
| P-LLM | 78.1 | 78.5 | 78.4 | 78.33 |
| P-RPP | 88.9 | 91.4 | 84.6 | 88.30 |
| P-SDG | 88.7 | 83.5 | 84.1 | 85.43 |
| P-TK | 85.6 | 88.9 | 79.4 | 84.63 |
| **Proposed FMCP** | **91.8** | **92.7** | **91.7** | **92.07** |

The paper states that removing CMM causes the largest reduction, because the test set contains many signal-only and incomplete-instruction cases that text parsing alone cannot resolve. Nearest-prototype signal matching helps but cannot fully infer the object and model when source characteristics overlap. RPP, signal descriptions and Top-k feature selection also contribute.

### 5.4 Multilingual and disturbed instruction understanding

Table 6 (page 9) contains 100 instructions: 60 English, 20 Chinese, 10 French and 10 German.

| LLM / prompt condition | Correct English | Chinese | French | German | Errors | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek-1.5B, role + SLP | 58 | 19 | 0 | 3 | 20 | 80% |
| LLaMA-7B, role + SLP | 60 | 15 | 9 | 8 | 8 | 92% |
| Qwen1.5-7B, role + SLP | 54 | 20 | 9 | 9 | 8 | 92% |
| DeepSeek-8B, SLP only | 58 | 14 | 4 | 10 | 14 | 86% |
| DeepSeek-8B, role only | 58 | 17 | 10 | 6 | 9 | 91% |
| **DeepSeek-8B, role + SLP** | **60** | **19** | **10** | **10** | **1** | **99%** |

The authors report that the role prompt helps constrain the LLM to the fault-diagnosis domain and that structured examples improve field naming, output format and consistency. They caution that correct JSON does not guarantee an executable diagnostic task.

In the separate audit of 51 incomplete, vague or conflicting instructions, 41 cases are processed through the primary procedure, three are recovered through registered-term checking, six require a fixed JSON-repair prompt and one remains unresolved. Before verification, 33.33% of missing-model instructions produce an unsupported model, while all tested vague instructions contain unsupported fields. These results motivate the independent checking layer rather than relying on raw LLM output.

### 5.5 Source / SSM selection

Table 7 (page 10) compares selection methods on the balanced 300-signal set. In this model library each source has one validated SSM, so source-selection accuracy equals SSM-selection accuracy.

| Selection method | Additional labelled training samples | Source/SSM selection accuracy (%) | Final diagnosis accuracy (%) |
|---|---:|---:|---:|
| Nearest-prototype rule | 0 | 68.67 | 56.00 |
| Random Forest (RF) | 1,500 | 99.67 | 87.00 |
| MoE gate | 1,500 | 90.67 | 78.00 |
| **Proposed agent** | **0** | **87.33** | **75.00** |
| True-source assignment (oracle) | True source | 100.00 | 87.33 |

The proposed agent raises selection accuracy from 68.67% to 87.33% and final diagnosis accuracy from 56.00% to 75.00% without separately labelled router training. RF is strongest when a sufficient labelled source set is available. The oracle result demonstrates that even 100% source assignment does not remove errors made by the selected SSM: the corresponding diagnosis accuracy is 87.33%.

### 5.6 Few-shot selection

Table 8 (page 10) compares RF against RF–LLM fusion over five runs.

| Labelled samples per source | RF selection accuracy (%) | RF–LLM fusion accuracy (%) |
|---:|---:|---:|
| 1 | 65.67 ± 16.62 | **88.40 ± 0.83** |
| 5 | 83.33 ± 4.49 | **91.13 ± 3.19** |
| 10 | 89.33 ± 6.95 | **94.60 ± 3.14** |

The LLM source estimate improves the RF result, particularly when only one labelled sample per source is available, and the reported variation is lower for the fusion approach in that condition. The authors interpret the results as a possible transition from zero-label LLM routing to supervised selection as source data accumulate.

### 5.7 Reliability under uncertainty and conflicting inputs

Table 9 (page 10) measures the effect of the RPP-blind source recheck.

| Source identification | Instruction | Automatic diagnosis (%) | Routing accuracy (%) | Incorrect invocation (%) | Correct selection (%) | Manual review (%) |
|---|---|---:|---:|---:|---:|---:|
| RPP-assisted | Complete | 89.00 | 100.00 | 0.00 | 100.00 | 11.00 |
| Recheck without RPP | Complete | 56.67 | 100.00 | 0.00 | 100.00 | 43.33 |
| RPP-assisted | Conflicting source | 10.67 | 0.00 | 10.67 | 89.33 | 89.33 |
| Recheck without RPP | Conflicting source | 0.00 | — | 0.00 | 100.00 | 100.00 |

The recheck prevents all tested conflicting-source cases from invoking the wrong SSM, reducing incorrect invocation from 10.67% to 0%. The paper explicitly characterises this as **interception through human review**, not automatic correction. For complete instructions, the safeguard reduces automatic diagnosis from 89.00% to 56.67%, while retaining 100% correct source selection among automatically processed cases. The authors describe a trade-off between automated throughput and routing reliability.

### 5.8 Unknown-source / OOD identification

Table 10 (page 11) reports leave-one-domain-out evaluation.

| Dataset | AUROC (%) | Unknown-source recall (%) | False-review rate (%) |
|---|---:|---:|---:|
| CWRU | 94.59 ± 1.08 | 90.00 ± 0.00 | 14.60 ± 3.48 |
| PU | 84.67 ± 5.61 | 46.70 ± 19.37 | 9.15 ± 8.11 |
| CNC | 100.00 ± 0.00 | 100.00 ± 0.00 | 16.70 ± 5.19 |

CNC unknown-source rejection is strongest in this experiment. PU is more difficult because its single-channel bearing characteristics overlap with the registered CWRU source. The paper concludes that unknown-source recognition is more effective when source characteristics are clearly different; similar sources require better source features or human confirmation.

### 5.9 Diagnostic performance of the SSM pool versus end-to-end routing

Table 11 (page 11) compares eight unified heterogeneous models (GM-B1–GM-B8) against the source-specific SSM pool. The unified baselines are, respectively: WDCNN, MSMCNN, ASFCNN, MSRCN, PathGCN, HPFNet, DPC-MGCN and CFSPT. Table 11 evaluates **known-task assignment**: the correct source and model are supplied, so these values do not include routing errors.

The source-specific pool obtains:

| Evaluation domain | SSM-pool accuracy (%) |
|---|---:|
| CWRU | 98.49 |
| PU | 96.98 |
| CNC spindle motor | 93.27 |
| Hybrid heterogeneous evaluation | 95.81 |

The paper reports that this preserves each source's original input format, preprocessing procedure, fault-label definition and validated model. It therefore avoids forcing heterogeneous domains into one common representation and label space. The 95.81% hybrid score in Table 11 is **not** the end-to-end agent score: it assumes the correct SSM is already assigned. The end-to-end results with routing are instead 75.00% for the proposed agent, 87.00% for the supervised RF router and 87.33% for oracle routing (Table 7 and discussion on page 12).

### 5.10 Latency and deployment efficiency

Table 12 (page 12) separates task-level routing from signal-window diagnosis.

| Component | Processing stage | Training requirement | Mean latency | Additional information |
|---|---|---|---:|---|
| Rule router | Source selection | None | 0.0086 ms | No fitting |
| RF router | Source selection | 1,500 labelled source samples | 31.64 ms | Fit time: 235.17 ms |
| MoE gate | Source selection | 1,500 labelled source samples | 0.223 ms | Fit time not recorded |
| Proposed LLM router | Source selection | No additional selector training | 318.03 s | P95: 492.71 s |
| Explicit-field parser | Instruction parsing | No additional selector training | 12.45 s | Local LLM path |
| CWRU-WDCNN | Signal diagnosis | Pretrained SSM | 2.255 ms | Registered checkpoint |
| PU-MSMCNN | Signal diagnosis | Pretrained SSM | 5.439 ms | Registered checkpoint |
| CNC-CFSPT | Signal diagnosis | Pretrained SSM | 4.795 ms | Registered checkpoint |

The local LLM router is far too slow for continuous high-frequency signal processing. The authors therefore propose activating it at task creation, source changes, model registration, unknown-source warnings or human-confirmation events, then caching the route. The SSM processes incoming signal windows at millisecond-scale latency. This temporal separation is central to the proposed deployment concept.

## 6. Findings and Conclusions

The paper reaches the following principal findings:

1. FMCP combines operator text and signal-derived evidence to recover task fields in incomplete or multimodal requests. The complete FMCP reports 92.07% average task-field identification accuracy on the 1,000-sample evaluation.
2. Prompt design materially affects instruction parsing. DeepSeek-8B with both role prompt and SLP reaches 99% correct task-field generation on the 100 multilingual/disturbed instructions.
3. The proposed LLM-enabled agent attains 87.33% source/SSM selection accuracy and 75.00% end-to-end diagnosis accuracy without additional labelled samples for training a separate router. It improves on the nearest-prototype baseline, but a supervised RF selector trained with 1,500 labelled samples reaches 99.67% selection accuracy and 87.00% diagnosis accuracy.
4. The additional RPP-blind check reduces incorrect SSM invocation to zero in the tested conflicting-source condition by routing all such cases to human review. This is a safety-oriented rejection mechanism, with a corresponding decrease in automatic diagnosis rate.
5. Unknown-source detection performance varies across domains. It is strong for CNC and CWRU in the reported test, but weak for PU because of overlapping source characteristics.
6. The source-specific SSM pool achieves strong known-assignment diagnosis accuracy (98.49% CWRU, 96.98% PU, 93.27% CNC and 95.81% hybrid). These values measure the SSM pool itself and do not include routing errors.
7. The LLM router's mean latency of 318.03 s (P95 492.71 s) is unsuitable for continuous signal processing, while the SSMs operate at 2.255–5.439 ms per signal window.

The authors conclude that LLM-based flexible task understanding can be combined with deterministic SSM diagnosis and explicit human review. They argue for task-level LLM activation and continuous SSM inference after source/model configuration is confirmed. They identify limits in the registered source/SSM pool, similar unknown-source identification and local LLM latency. Future work includes expanding the model library, improving unknown-source identification and task-processing efficiency, long-term industrial evaluation with human participants, and a controlled operator study of task accuracy, response time, workload, trust and the human-review mechanism.

## 7. Advantages

The paper's main strength is its disciplined separation of natural-language task interpretation from deterministic specialist diagnosis: instead of allowing an LLM to make an unconstrained fault decision, it uses registered SSMs with explicit input, preprocessing, label-map and checkpoint requirements. The FMCP can combine incomplete operator instructions with signal-derived features, while KGRM checks task fields against stored knowledge and CDCM blocks incompatible model calls. Accepted, Refined and Review states make uncertainty actionable, and the RPP-blind check addresses the risk of circularly repeating an initial source estimate. The study evaluates this architecture across two public bearing datasets and an industrial spindle-motor dataset, includes multilingual and disturbed instructions, ablation tests, source-selection baselines, few-shot comparisons, unknown-source detection, model-pool comparisons and latency measurements. Importantly, it distinguishes SSM capability from routing performance and quantifies the trade-off between automatic throughput and safer human review. This makes the paper a useful reference for agent orchestration, model governance, fault-tolerant task routing and human-in-the-loop industrial inspection workflows.

## 8. Disadvantages and Limitations

**Author-acknowledged limitations:** The framework is constrained by the registered source and SSM library; it may have difficulty identifying unknown sources whose signal characteristics resemble registered domains; and the local LLM's latency is high. The authors plan to expand the model library, improve unknown-source identification and task-processing efficiency, evaluate long-term industrial operation with human participants, and conduct a controlled operator study.

**Critical observations based on the reported study:** The experiments concern vibration/sensor-based mechanical fault diagnosis, not image-based PCB inspection, so the reported accuracies cannot be transferred to PCB defect detection. The proposed LLM agent's 75.00% end-to-end diagnosis accuracy is materially below its known-assignment SSM-pool accuracy because routing errors remain consequential. The protective recheck improves safety by rejecting uncertain cases but substantially reduces automatic diagnosis rate for complete instructions (89.00% to 56.67%). The dual source checks are not statistically independent because both ultimately use the same signal features. The model-selection study uses a balanced 300-signal set and has only one validated SSM per source, so source selection and SSM selection are equivalent in this experimental library; this does not fully test selection among multiple competing models for the same source/task. The paper does not provide a comprehensive SSM training recipe (for example, all architectures' layer details, optimiser, batch size, epochs and learning-rate policy), full raw dataset/window counts, or a detailed human-subject evaluation. The operator study is future work, so the claimed interaction benefits have not yet been established through a controlled workload/trust study. Finally, the latency measurements are tied to the reported RTX 3070 Ti platform and local LLM implementation; generalisation to other hardware and optimised serving configurations is not demonstrated.

## 9. Research Gaps

The following gaps are supported by the paper's experiments, limitations and future-work discussion. They are presented as opportunities for further research, not as claims that the authors explicitly tested them.

1. **Generalisation beyond registered sources and models:** The current architecture depends on a finite source/SSM registry. Extending it to newly encountered assets and inspection domains while retaining safe admission checks remains open.
2. **Discrimination among similar unknown domains:** PU unknown-source recall is 46.70% ± 19.37%, and the authors explicitly note overlap between PU and CWRU characteristics. Stronger domain descriptors and more robust OOD discrimination are needed.
3. **Scaling from one SSM per source to multiple candidate models:** In the current selection comparison, one validated SSM is associated with each source. A richer library with multiple models for different defect types, input quality, resolution or operational constraints would require a more challenging model-ranking and compatibility problem.
4. **Reducing LLM task-routing latency:** A mean of 318.03 s and P95 of 492.71 s makes the reported local LLM path unsuitable for frequent task changes. Faster models, caching, staged parsing or constrained tool execution could be examined, with safety retained.
5. **Calibrated confidence and independent evidence:** The blind-check score is used as a threshold rather than a probability of correctness, and the two checks share the same signal features. More independent evidence channels and calibrated uncertainty could improve confidence in the decision to execute or defer.
6. **Improving the automation–safety trade-off:** Human review intercepts wrong routing but reduces automatic diagnosis, especially under safeguards. Better discriminative features and source metadata are needed to increase safe coverage without increasing incorrect invocations.
7. **Human factors and operational validation:** The paper itself identifies the need for controlled operator studies and long-term deployment. Task accuracy, response time, workload, trust, review quality and operational effectiveness remain to be evaluated with human participants.
8. **Cross-modal transfer to image-based inspection:** The article's agent concepts have not been validated on visual surface inspection. Applying similar task verification and model governance to PCB imagery requires separate experimental evidence, image-specific models, visual defect localisation and PCB manufacturing datasets.

## 10. Relevance to Our Project

The proposed MCA research direction is **A Multi-Agent Framework for Neural Network-Based Automated Anomaly Inspection in Printed Circuit Boards (PCBs)**. The paper is useful as an architectural reference, but it does not establish a PCB-specific detection method. The following mapping is therefore deliberately framed as possible design ideas, not as a final architecture.

### 10.1 What can be adopted conceptually

- **Separate orchestration from specialised inference.** The paper demonstrates a design in which a language-model-based coordinator interprets the task while specialised neural models remain responsible for deterministic inference. In a PCB setting, this could inform a separation between agent-level inspection planning/coordination and vision-model inference.
- **Use structured task descriptions.** The paper's JSON task record (object, source, model) suggests recording PCB inspection context in explicit fields such as board/product identifier, image/camera source, inspection region or side, model/version and requested inspection operation. The exact schema must be designed and validated for the PCB use case.
- **Maintain model metadata and compatibility checks.** The SSM configuration tuple provides a useful pattern for a model registry: supported PCB defect/task type, input size or image dimensions, channel/colour format, preprocessing, label map, weights/checkpoint and version. The paper's core lesson is that a model should not run merely because an LLM selected its name; compatibility should be checked deterministically.
- **Use evidence-grounded refinement.** Missing task fields should be completed only when evidence from the available image, inspection metadata or registered process knowledge supports the completion. Conflicting instructions and image metadata should remain visible for review rather than being silently resolved.
- **Introduce abstention and human review.** The Accepted/Refined/Review state pattern can be considered for low-confidence, ambiguous, out-of-distribution or incompatible PCB inspections. Human review should be a real safety pathway, and its frequency and effect on throughput should be measured.
- **Keep an auditable diagnostic record.** Store input/task metadata, model identity/version, preprocessing configuration, predictions, confidence or anomaly score, compatibility-check results, execution status and any human override. The LLM may summarise these records but should not rewrite the neural model's raw prediction.
- **Decouple slow reasoning from high-rate inspection.** The paper's latency analysis supports invoking an LLM for occasional task setup, exception handling or review support rather than for every image/patch in a high-throughput inspection stream.

### 10.2 What should be improved or validated for PCB inspection

- **Replace signal-source recognition with visual-domain and inspection-context validation.** The paper's vibration features and source prototypes are not directly transferable to PCB images. The corresponding PCB system would need to reason about camera, lighting, board side, imaging setup, product variant, resolution and distribution shift using suitable visual and metadata checks.
- **Evaluate multiple specialised visual models.** The PCB setting may require a choice among classification, object detection, segmentation or anomaly-localisation models, depending on the task and annotation regime. The current paper's one-SSM-per-source setup does not resolve this broader selection problem.
- **Test on independent PCB boards and production conditions.** The paper's cross-load/cross-bearing/cross-motor separation illustrates why random image splits can be insufficient. A PCB evaluation should keep boards, batches, production runs or imaging sessions independent across splits where appropriate, and report how the split prevents near-duplicate leakage.
- **Measure localisation as well as classification.** For PCB anomaly inspection, accuracy alone may not show whether a defect is correctly localised. Appropriate detection/segmentation or pixel-level anomaly metrics should be reported according to the chosen task; this is a project requirement, not a metric used in this paper.
- **Quantify human-review burden and false acceptance.** The paper reports manual-review rate and incorrect SSM invocation. A PCB framework should additionally measure false acceptance of defective boards, false rejection of good boards, localisation quality, review workload and time-to-decision.
- **Reduce end-to-end decision latency.** The reported 318.03-second router latency would be impractical for per-image inspection. Any LLM component should run outside the critical image-inference path or use a demonstrably faster and appropriately constrained implementation.

### 10.3 What should not be copied uncritically

Do not describe this paper as using PCB datasets, PCB defect classes, image annotations, YOLO, Mask R-CNN, Swin Transformer or any PCB-specific vision architecture. Do not use its 87.33% routing accuracy or 75.00% end-to-end diagnosis accuracy as expected PCB performance. Its feature extraction is based on time-domain, frequency-domain and band-energy descriptions of mechanical signals, not image embeddings. Its LLM does task organisation and reporting; the source-specific diagnostic networks perform the actual fault classification. Any PCB adaptation must be newly designed and evaluated on PCB data.

### 10.4 Project-level takeaway without fixing the architecture

The strongest contribution for our literature survey is the **governance pattern**: a coordinator may interpret inspection intent and identify a candidate specialist model, but a deterministic verification layer should validate task evidence, data compatibility and model configuration before neural inference; uncertain cases should be escalated; and the final report should preserve the specialist model's original output. This pattern can inform the design of a multi-agent PCB inspection framework while leaving the actual agent decomposition, vision backbones and orchestration strategy open for further research.

## 11. Overall Assessment

This is a relevant reference for the agentic and industrial-collaboration dimension of the proposed research, rather than a direct PCB anomaly-inspection baseline. Its principal contribution is a modular LLM–SSM collaboration framework with explicit task verification, OOD/source checks, deterministic model applicability validation and human review. The experimental design is comparatively broad for an orchestration study: it includes multimodal task interpretation, multilingual instruction robustness, ablations, supervised and few-shot routers, conflicting-input safeguards, unknown-source detection, known-assignment SSM comparisons and latency reporting. The paper is particularly useful because it reports not only successful automation but also the cost of safeguards and the separation between specialist-model capability and routing accuracy.

Its main limitations for our project are domain mismatch and operational constraints. Vibration-signal fault diagnosis does not establish performance on PCB images, and the current LLM routing latency is too high for a per-image critical path. The reported 75.00% end-to-end accuracy also shows that strong specialist models do not guarantee strong system-level results when model routing is imperfect. Overall, the paper should be cited to justify and inform **agent orchestration, model registry/compatibility validation, uncertainty handling and human-in-the-loop inspection governance**. It should not be cited as evidence for the effectiveness of any particular PCB vision architecture or PCB defect-detection accuracy.

## 12. Source Traceability and Page Guide

The review is grounded in the uploaded 14-page PDF. The following page guide identifies where key content is located:

| PDF page | Relevant content |
|---:|---|
| 1 | Title, authors, affiliations, journal, DOI, dates, abstract and motivation |
| 2 | Problem motivation, industrial LLM context and contributions |
| 3 | Agent formulation, knowledge/library components, FMCP, RPP, CMM and blind source check |
| 4 | Figure 1 architecture, source/OOD confirmation logic and KGRM field verification |
| 5 | Figure 2 reliability workflow, Accepted/Refined/Review states and CDCM model configuration/checks |
| 6 | SSM execution, Algorithm 1, Table 1 dataset summary and evaluation protocol |
| 7 | Tables 2–4: CWRU, PU and CNC data/training/test protocols |
| 8 | End-to-end case illustration (Figure 3), hardware/software and experiment questions |
| 9 | Figure 4, Table 5 FMCP ablation, Table 6 multilingual instruction accuracy and incomplete-task audit |
| 10 | Tables 7–9: router comparison, few-shot results and conflicting-source safeguard |
| 11 | Table 10 unknown-source/OOD results; Table 11 known-assignment unified-model vs SSM-pool metrics |
| 12 | Table 12 latency/deployment analysis and conclusion |
| 13 | Explicit limitations and future work; author contributions; funding; conflict-of-interest declaration; data-availability statement; references 1–20 |
| 14 | References 21–31, including the cited language-model reports and diagnostic-model papers |

### Bibliographic reference

He, Y., Zhao, C., Cao, Y., & Shen, W. (2026). An LLM-Enabled Human–Machine Collaborative Fault Diagnosis Framework via Industrial AI Agents. *IET Collaborative Intelligent Manufacturing, 8*, e70080. https://doi.org/10.1049/cim2.70080

---

**Reviewing note:** Numerical values are reproduced as reported in the paper. Where the paper does not provide raw sample totals or a model-training detail, the review explicitly records that omission rather than inferring it.


## 13. Full-PDF Reverification Notes (14-page audit)

This section records source-level checks made by reopening the original PDF page images and extracted text, rather than relying only on the earlier draft.

### 13.1 Dataset-table consistency checks

- **PU bearing count discrepancy:** Table 1 and the surrounding prose state fourteen bearings. Table 3 lists fifteen individual IDs: K001, K002, K003, K004, K005, K006, KA04, KA15, KA16, KA22, KI04, KI14, KI16, KI18 and KI21. The paper does not explain this difference. The review therefore reports the inconsistency explicitly; it does not choose one count as definitively correct.
- **CWRU Table 2:** the ten listed bearing entries are mapped to ball, inner-race and outer-race faults at three stated fault-diameter values, plus normal. The table labels train at 0 HP and test at 3 HP. The PDF table does not print a unit alongside the diameter values, so this review does not append one.
- **CNC Table 4:** motors 1–14 are training and motors 15–18 are test. The rows include normal, rear-bearing fault, front-and-rear-bearing faults, assembly fault, rear-bearing fault and imbalance, and front-bearing fault and imbalance. The table provides four-position label tuples, but the paper does not clearly define each tuple position in the adjacent text. The tuples should be retained verbatim rather than assigning an unsupported semantic name to each position.
- The paper's Table 1 reports sample tensor shapes, not an aggregate number of raw signal windows. The 1,000, 300, 100 and 51 counts belong to separate evaluation exercises described in Section 3; they should not be mistaken for the underlying datasets' total sample counts.

### 13.2 Figures and experimental interpretation

- **Figure 1 (page 4):** shows the environment, human, industrial AI agent, perception, brain and action components; the knowledge base includes source, motor, signal shape/features and model information. The figure's example is a CNC motor task using CFSPT. It is an architecture illustration, not a PCB workflow.
- **Figure 2 (page 5):** shows text-only, signal-only and combined input; text understanding; signal feature extraction and identification; registered-term validation; missing-field completion; text–signal consistency; OOD detection; and Accepted, Refined or Review outcomes. Review routes to human confirmation/source registration.
- **Figure 3 (page 8):** demonstrates a bearing request with an unspecified source. The signal is matched to PU and the generated task names bearing, PU and MSMCNN. The illustrated report includes a predicted inner-race fault, a stated confidence level of 49.25%, and cautions that confidence below 50% suggests uncertainty and further validation. This is a worked example, not an additional aggregate test metric.
- **Figure 4 (page 9):** illustrates spelling errors, missing words, redundant words and interference in multilingual instructions.
- **Table 11 (page 11):** compares eight unified-model baselines (GM-B1–GM-B8) against the source-specific SSM pool under known task assignment. The article explicitly says the correct source/model are already known for this table, so its SSM-pool values are not end-to-end agent routing results. The baseline model mapping given on page 12 is WDCNN, MSMCNN, ASFCNN, MSRCN, PathGCN, HPFNet, DPC-MGCN and CFSPT, respectively.
- **Table 12 (page 12):** reports mean latencies and the LLM router's P95 latency. The paper's discussion states that the LLM router is activated at task-configuration times (for example, task creation, source change, model registration, unknown-source warning or human confirmation), after which the route can be cached; registered SSMs handle continuing signal windows.

### 13.3 Page 13–14 material

Pages 13–14 are not additional experiment pages. They contain the limitations/future-work statement, author contributions, funding, conflict-of-interest statement, data-availability statement and references 1–31. The paper says data will be made available on request. It declares no conflicts of interest. The future-work text specifically calls for expanding the model library, improving unknown-source identification and task-processing efficiency, long-term industrial evaluation with human participants, and a controlled operator study of task accuracy, response time, workload, trust and the practical effectiveness of human review.

### 13.4 Corrections to keep in mind when citing this paper

1. The PU count should be cited with the table/prose inconsistency noted above, not simply as an unqualified fourteen.
2. The 91% DeepSeek-8B prompt result is shown in Table 6 under the role-prompt-only row; the paper's accompanying prose describes that condition differently. The combined role-prompt-plus-SLP condition is unambiguously 99%.
3. Table 11 is known-task SSM performance, whereas Table 7 reports selection and end-to-end diagnosis. These results must not be presented as the same measure.
4. The conflicting-source safeguard's zero incorrect invocation is achieved by sending all tested conflicting cases to review; it is not automatic resolution of the conflict.
5. The paper's stated data availability is "Data will be made available on request"; it does not provide a direct dataset download link for the industrial CNC spindle-motor data in the article.
