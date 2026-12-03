# Explainable LLM-Assisted Fault Diagnosis for Smart Manufacturing Using Multi-Trace Diagnostic Rationales and Verification

> **Source-scope notice:** The uploaded paper is a study of LLM-assisted **industrial sensor fault diagnosis**, not PCB image inspection. It contains no PCB dataset, PCB defect classes, PCB image annotation, or PCB vision model. The relevance section therefore discusses transferable system-design ideas only; it does not recast the paper as PCB research.

## 1. Paper Details

| Field | Details |
|---|---|
| Title | *Explainable LLM-assisted fault diagnosis for smart manufacturing using multi-trace diagnostic rationales and verification* |
| Authors | Kahiomba Sonia Kiangala and Zenghui Wang |
| Year | 2026 |
| Journal | *The International Journal of Advanced Manufacturing Technology*, volume 146, pages 6865–6894 |
| Article type | Original Article |
| DOI | [10.1007/s00170-026-19043-z](https://doi.org/10.1007/s00170-026-19043-z) |
| Online publication | 17 September 2026 |
| Research objective | To develop and evaluate CoT-FD6, an LLM-assisted manufacturing fault-diagnosis workflow combining standardized sensor features, training-only analogical retrieval, multiple explicit structured diagnostic rationales, modal aggregation, independent prototype verification, and acceptance-or-human-review governance. |

The authors position the contribution as **integrative**, not as the invention of multi-sample prompting, retrieval, prototype comparison, or LLM explanation generation individually. Their aim is to make the path from measured sensor evidence to a diagnosis auditable and to expose disagreements rather than silently overwrite the LLM's prediction.

## 2. Problem Statement

The paper addresses the gap between the predictive capability of conventional machine-learning/deep-learning fault classifiers and the limited engineer-readable explanation often accompanying their predictions. In manufacturing, engineers may need to understand which measurements support a fault hypothesis, how the observed directions of those measurements relate to the hypothesis, whether plausible alternatives or contradictions exist, and whether the output should be trusted for automatic acceptance or escalated for human inspection.

The authors argue that feature attribution alone does not necessarily provide a complete diagnostic narrative. LLMs can generate readable hypotheses from structured numerical inputs, but fluent text is not proof of diagnostic correctness. Stochastic outputs may disagree, repeated outputs may agree on a wrong label, and labelled historical examples supplied through retrieval already carry supervised predictive information. A separate verification and governance process is therefore needed.

The paper's research problem is consequently not simply to maximize classification accuracy. It is to build a workflow in which predictive output, generated rationale, retrieval context, independent verification, stochastic consistency, and the accept-or-escalate decision can each be inspected and evaluated separately.

## 3. Dataset

The study evaluates two datasets. Neither is a PCB dataset.

### 3.1 Controlled synthetic motor-fault dataset

| Attribute | Paper-reported detail |
|---|---|
| Source | Researcher-constructed controlled simulation; no external dataset source is specified |
| Sensor channels | Motor current, temperature, vibration |
| Fault classes | `winding_short`, `bearing_friction`, `overload`, `sensor_drift`, `overvoltage` |
| Independent simulation runs | 250 total; 50 per fault class |
| Samples per run | 600 |
| Diagnostic windows | 1,000 total; four per run |
| Window construction | Starts at sample 300; length 120 samples; stride 60 samples |
| Candidate features | Nine: three descriptors for each of three sensor channels |
| Train/test split | 75% / 25% at complete simulation-run level, stratified by fault class |
| Train/test windows | 748 / 252 |
| Train/test groups | 187 / 63 simulation runs |
| Fixed LLM evaluation subset | 100 held-out windows from 55 simulation runs |
| LLM subset class counts | 21 bearing friction, 21 overvoltage, 20 sensor drift, 19 winding short, 19 overload |

The three features extracted per sensor channel are: (1) the difference between the last-third and first-third means, (2) the final value's deviation from the window mean normalized by the within-window standard deviation (with a small numerical constant), and (3) a linear slope fitted against normalized time. Baseline signals include periodic components and Gaussian noise; fault-specific deterministic trends are superimposed. For example, winding short increases current and temperature; bearing friction creates a dominant vibration increase; overload increases current and temperature with a smaller vibration change; sensor drift adds progressive temperature drift; and overvoltage causes a strong current increase with a smaller vibration response and delayed temperature increase.

The authors explicitly describe this as a controlled diagnostic sandbox. Fault signatures are researcher-defined and interpretable, and the allowable labels are supplied to the LLM. It is not independent evidence of generalization to unseen physical failure mechanisms.

### 3.2 NASA C-MAPSS FD001

| Attribute | Paper-reported detail |
|---|---|
| Dataset | NASA C-MAPSS FD001 run-to-failure benchmark |
| Source | NASA Prognostics Data Repository; the reference identifies Saxena and Goebel (2008) |
| Engine units | 100 turbofan engine units |
| Variables per observation | Engine identifier, cycle number, three operating-condition variables, 21 sensor channels |
| Initial diagnostic windows | 1,617 (1,306 Healthy; 311 Degraded) |
| Window construction | Length 50 cycles; stride 10 cycles |
| Feature representation | 45 features after preprocessing/zero-variance feature removal |
| Label definition | Degraded when retrospective RUL ≤ 30 cycles; Healthy when RUL > 30 cycles |
| Train/test split | 75% / 25%, group-wise by engine unit |
| Train/test windows | 1,224 / 393 |
| Train/test groups | 75 / 25 engines |
| Complete held-out class counts | 316 Healthy; 77 Degraded |
| Fixed LLM evaluation subset | 100 windows: 80 Healthy and 20 Degraded, drawn from all 25 held-out units |

RUL is calculated retrospectively from the final observed cycle of each engine trajectory. The RUL value is used only to construct the benchmark label; it is not included in the LLM prompt, analogical feature vector, prototype verifier, or conventional classifier inputs. The authors specifically state that this is not a prospective early-fault-detection experiment.

### 3.3 Splitting and preprocessing

To prevent correlated windows from leaking across partitions, the synthetic data are split by complete simulation run and NASA FD001 by engine unit. Candidate features with effectively zero training variance are removed using a threshold of `10^-12`. A standard scaler is fitted on training data only, and its parameters are then applied to training and held-out observations. Prototype construction, reference retrieval, conventional-model training, and all preprocessing use only training-partition data.

**Details not reported:** The paper does not describe image preprocessing, because neither dataset consists of images. It does not give a separate validation partition or validation-set metrics. The reported split is train/test.

## 4. Methodology

### 4.1 CoT-FD6 framework overview

CoT-FD6 means **Consistency-of-Traces Fault Diagnosis through a six-stage operational cycle**. “CoT” here is explicitly defined as consistency across observable sampled rationales, not access to hidden LLM chain-of-thought.

The six stages are:

1. Sensor feature extraction and standardization.
2. Training-only analogical reference retrieval.
3. Multi-trace structured diagnostic-rationale generation.
4. Raw LLM diagnosis aggregation.
5. Independent prototype verification.
6. Governance-based acceptance or escalation for human review.

The architecture is presented in Figure 1 (journal page 6871; PDF page 7). The diagram shows sensor measurements flowing through perception, structured rationale generation, verification, and decision support. The analogical-memory branch retrieves similar labelled examples only from the training partition and supplies them as context to the LLM.

### 4.2 Stage 1 — Sensor perception and feature representation

A temporal sensor window is converted to a feature vector rather than passing raw high-frequency time-series measurements directly to the LLM. The feature descriptors capture current operating state and temporal behaviour, including changes across the window, standardized end-of-window deviations, and fitted slopes. Each feature is standardized using training-set mean and standard deviation:

[
z_j = rac{x_j-mu_{j,train}}{sigma_{j,train}}.
]

The same training-derived standardized representation is used by analogical retrieval, the LLM prompt, and the independent prototype verifier.

### 4.3 Stage 2 — Training-only analogical reference retrieval

The analogical memory is a fixed store of labelled training instances, not an online learning mechanism. For a current standardized vector (z) and training reference (z_r), similarity is calculated using cosine similarity:

[
operatorname{sim}(z,z_r)=rac{z^Tz_r}{|z|_2|z_r|_2}.
]

The top (k) nearest training instances are retrieved; the principal experiments use **k = 3**. Each reference includes a training-instance identifier, its known class label, similarity score, and compact feature signature. Held-out examples are never inserted into memory. The paper separately evaluates a retrieval-only classifier to quantify the supervised signal present in the retrieved labels.

### 4.4 Stage 3 — Multi-trace structured diagnostic rationales

For each diagnostic instance, the LLM independently generates multiple structured outputs. Each output contains:

- one diagnosis from the allowed class set;
- one optional alternative diagnosis;
- two to four explicit evidence items;
- exact feature names and qualitative directions (`positive`, `negative`, or `near_zero`);
- an optional contradiction list; and
- a concise engineering-oriented rationale.

The output is constrained to valid JSON. The rationale must be fewer than 60 words. The model is instructed to use only feature names supplied in the prompt, not invent sensor values, and give current sensor evidence priority over retrieved training references. The evidence direction is checked against standardized input values using threshold (epsilon=0.25): values above +0.25 are positive, below −0.25 are negative, and values between those bounds are near-zero.

These generated rationales are treated as explicit observable model outputs. The authors do not claim they expose the model's hidden internal reasoning.

### 4.5 Stage 4 — Raw LLM diagnosis aggregation

The raw LLM diagnosis is the modal class among the independently sampled valid trace labels. Cross-trace agreement is the fraction of requested traces supporting the modal diagnosis. Failed or invalid generations remain in the denominator, preventing parsing failures from artificially increasing agreement. The paper stresses that agreement measures consistency, not correctness.

The principal evaluation uses five traces per instance, and the full experiment is repeated five times on fixed held-out instances. Sensitivity is also evaluated for 3, 5, and 10 traces.

### 4.6 Stage 5 — Independent prototype verification

The verifier is deterministic and independent of LLM-generated outputs. For each class, a prototype vector is calculated as the mean standardized training feature vector for that class. The squared-distance measure compares an input feature vector with each class prototype. Distances are converted into normalized prototype-support scores using a softmax-like transformation with temperature (	au=1.0). The verifier predicts the class with the highest support.

The verifier also computes support for the raw LLM-selected label. The paper explicitly states that this support is not a calibrated posterior probability. Its combined “self-trust” score equally weights cross-trace agreement and verifier support ((alpha=0.5)); self-trust is described as a heuristic diagnostic-support indicator, not a probability of correctness and not the governance rule itself.

### 4.7 Stage 6 — Governance and escalation

The raw LLM diagnosis and verifier diagnosis are kept separate. If they agree and the LLM label is valid, the output is marked **accepted**; otherwise, it is marked **human review**. The verifier never silently replaces the LLM prediction. Acceptance does not guarantee correctness and is not an automatic maintenance command. The framework retains the raw diagnosis, verifier diagnosis, support measures, conflict flag, rationales, and governance disposition for inspection.

### 4.8 Prompt and implementation configuration

| Configuration | Value |
|---|---|
| Implementation environment | Python 3.12; Google Colab |
| LLM provider/model | OpenAI API; `gpt-4.1-mini-2025-04-14` |
| Sampling temperature | 0.70 |
| Top-p | 1.0 |
| Maximum output tokens | 600 |
| Main traces per instance | 5 |
| Main stochastic repetitions | 5 |
| Main LLM subset per dataset | 100 instances |
| Retrieval neighbours | 3 |
| Self-trust weighting | (alpha=0.50) |
| Prototype-support temperature | (	au=1.0) |
| Evidence-direction threshold | (epsilon=0.25) |
| Train/test split seed | 42 |
| Train/test proportion | 75% / 25% |
| API retry limit | Up to three request attempts |

Every API call logs completion status, wall-clock latency, input/output token counts, and related experiment identifiers. Invalid or unusable JSON outputs are retained as failed traces rather than silently discarded. The appendix provides the system/user prompt structure and an actual representative NASA FD001 diagnostic trace.

**Hardware disclosure:** The paper reports Google Colab, Python 3.12, and API-based LLM inference, but does not specify the Colab CPU model, GPU model, RAM, accelerator type, or storage configuration. No hardware specification should be inferred.

### 4.9 Conventional baselines and experimental analysis

The supervised baselines are:

- Logistic Regression with balanced class weights and a maximum of 3,000 optimization iterations;
- RBF-kernel Support Vector Machine with balanced class weights; and
- Random Forest with 500 trees and balanced class weights.

A random seed of 42 is used. Logistic Regression and SVM-RBF are implemented in pipelines with feature standardization; Random Forest operates directly on extracted training features. All baselines are trained on the complete training partition and assessed both on the complete test partition and on the same fixed 100 instances used for principal LLM comparison.

Additional experiments include trace-count sensitivity, four-stage ablation, retrieval-only majority and similarity-weighted voting, feature-direction grounding, comparison with Random Forest SHAP, NASA confusion-count and relative misclassification-cost analysis, temporal diagnostic stability, and computational-cost logging.

## 5. Experimental Setup and Evaluation

### 5.1 Evaluation protocol and metrics

Predictive performance is assessed using accuracy, macro-precision, macro-recall, macro-F1, and confusion counts. Additional workflow measures include cross-trace agreement, parse success, verifier support, self-trust, evidence grounding, verification conflict, automatic coverage, selective accuracy, error capture, false escalation, within-state temporal stability, and transition offset.

The principal LLM results are means and standard deviations across five stochastic repetitions of the same fixed 100 held-out instances. These standard deviations represent variability due to repeated LLM sampling; they are not confidence intervals from resampling independent test datasets. The deterministic baselines and verifier are shown without artificial variability bars.

### 5.2 Main predictive results

**Table 3 — Predictive performance** (CoT-FD6 results are restricted to the common 100-instance subset.)

| Dataset | Method | Full-test accuracy | Full-test macro-F1 | Common 100 accuracy | Common 100 macro-F1 |
|---|---|---:|---:|---:|---:|
| Synthetic | Logistic Regression | 0.972 | 0.972 | 0.960 | 0.959 |
| Synthetic | SVM-RBF | 0.992 | 0.992 | 0.980 | 0.980 |
| Synthetic | Random Forest | 1.000 | 1.000 | 1.000 | 1.000 |
| Synthetic | Raw CoT-FD6 LLM | — | — | 0.998 ± 0.004 | 0.998 ± 0.004 |
| NASA FD001 | Logistic Regression | 0.934 | 0.902 | 0.920 | 0.883 |
| NASA FD001 | SVM-RBF | 0.929 | 0.895 | 0.920 | 0.879 |
| NASA FD001 | Random Forest | 0.934 | 0.900 | 0.930 | 0.893 |
| NASA FD001 | Raw CoT-FD6 LLM | — | — | 0.618 ± 0.018 | 0.587 ± 0.015 |

The synthetic LLM result is near-perfect but the Random Forest is perfect on the same 100 instances. The paper attributes the synthetic task's relative separability to researcher-defined, interpretable fault signatures, supplied allowed labels, and access to similar labelled training references. On NASA FD001, conventional classifiers substantially outperform the raw LLM diagnosis. Full-test classifier scores and 100-instance LLM comparisons are deliberately distinguished.

### 5.3 Cross-trace consistency, verification, and selective governance

**Table 4 — Main consistency and governance results**

| Dataset | Cross-trace agreement | LLM-label verifier support | Self-trust | Verifier accuracy | Conflict rate | Coverage | Selective accuracy | Error capture | False escalation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Synthetic | 0.998 ± 0.001 | 0.453 ± 0.001 | 0.725 ± 0.001 | 0.730 | 0.270 ± 0.000 | 0.730 ± 0.000 | 1.000 ± 0.000 | 1/1 | 0.269 ± 0.003 |
| NASA FD001 | 0.882 ± 0.013 | 0.613 ± 0.012 | 0.747 ± 0.007 | 0.910 | 0.340 ± 0.020 | 0.660 ± 0.020 | 0.900 ± 0.008 | 0.827 ± 0.016 | 0.039 ± 0.009 |

For the synthetic main experiment, there was only one observed raw LLM error across the repeated runs, and it was escalated; therefore error capture is expressed as 1/1 rather than a stable repeated-run rate. The verifier is weaker than the raw LLM on synthetic data, causing a comparatively high false-escalation rate. On NASA FD001, the verifier is stronger than the raw LLM, so disagreement provides more useful screening: 82.7% of raw LLM errors are captured, and only 3.9% of otherwise correct raw diagnoses are unnecessarily escalated. The 0.900 selective accuracy applies only to the 0.660 accepted coverage; it is not accuracy over the entire 100-instance test subset.

### 5.4 Trace-count sensitivity

The sensitivity analysis uses 24 held-out instances per dataset and three repetitions for each trace-count setting. Training-only analogical memory remains enabled.

| Dataset | Traces (N) | Accuracy | Macro-F1 | Agreement |
|---|---:|---:|---:|---:|
| Synthetic | 3 | 1.000 | 1.000 | 1.000 |
| Synthetic | 5 | 1.000 | 1.000 | 1.000 |
| Synthetic | 10 | 1.000 | 1.000 | 1.000 |
| NASA FD001 | 3 | 0.694 ± 0.048 | 0.649 ± 0.042 | 0.843 |
| NASA FD001 | 5 | 0.681 ± 0.024 | 0.637 ± 0.021 | 0.808 |
| NASA FD001 | 10 | 0.708 ± 0.042 | 0.661 ± 0.036 | 0.776 |

Increasing the number of traces does not produce monotonic improvement in NASA classification accuracy or agreement. The authors therefore do not claim five traces to be optimal; it is the chosen moderate-cost main setting.

### 5.5 Ablation and retrieval-only comparison

The ablation study uses 36 held-out instances from each dataset and three stochastic repetitions. The configurations are A1: single no-memory trace; A2: five no-memory traces; A3: five no-memory traces plus verifier/governance; and A4: full CoT-FD6 with five memory-conditioned traces, verification, and governance.

**NASA FD001 ablation (Table 6):**

| Variant | Traces | Memory | Governance | Accuracy | Macro-F1 | Coverage |
|---|---:|---|---|---:|---:|---:|
| A1: Single trace | 1 | No | No | 0.241 | 0.224 | — |
| A2: Multi-trace | 5 | No | No | 0.222 | 0.200 | — |
| A3: Multi-trace + verifier | 5 | No | Yes | 0.222 | 0.200 | 0.278 |
| A4: Full CoT-FD6 | 5 | Yes | Yes | 0.657 ± 0.032 | 0.622 ± 0.035 | 0.713 |

The verifier/governance stage does not alter the raw modal LLM prediction; it changes the disposition and accepted subset. The largest ablation change arises when training-reference memory is enabled. The paper notes that A4 uses separate LLM calls because retrieved references alter prompt context, so comparisons are paired by diagnostic instance and repetition, not by identical stochastic outputs.

**Retrieval-only versus memory-conditioned LLM (Table 7):**

| Dataset | Retrieval-only accuracy | Retrieval-only macro-F1 | Raw memory-conditioned LLM accuracy | Raw LLM macro-F1 |
|---|---:|---:|---:|---:|
| Synthetic | 0.980 | 0.979 | 0.998 ± 0.004 | 0.998 ± 0.004 |
| NASA FD001 | 0.860 | 0.813 | 0.618 ± 0.018 | 0.587 ± 0.015 |

On NASA FD001, the top-three labelled analogues alone provide a strong predictive signal and outperform the raw memory-conditioned LLM. The authors do not attribute retrieval's predictive information to LLM reasoning.

### 5.6 Explanation grounding and RF-SHAP correspondence

| Dataset | Grounding rate | Unsupported evidence | Any overlap with RF top-3 | Any overlap with RF top-5 | RF top-1 feature cited |
|---|---:|---:|---:|---:|---:|
| Synthetic | 0.982 | 0.018 | 0.893 | 1.000 | 0.413 |
| NASA FD001 | 0.995 | 0.005 | 0.118 | 0.268 | 0.031 |

The grounding calculation checks whether cited feature names were supplied and whether their stated directions agree with the standardized numerical values. No invalid feature names were observed in the principal trace sets. This does not establish causal correctness, usefulness to engineers, or faithfulness to hidden LLM computation.

The comparison with Random Forest SHAP is a comparison between two feature-emphasis mechanisms, not a ground-truth explanation test. In synthetic data, overlap is strong; in NASA data, it is much lower. High grounding and low SHAP overlap are not contradictory because they measure different properties.

### 5.7 NASA confusion counts and class-wise results

The Degraded class is treated as positive. The common subset contains 80 Healthy and 20 Degraded windows.

| Method | TN | FP | FN | TP | Accuracy | Healthy recall | Degraded recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 74 | 6 | 2 | 18 | 0.920 | 0.925 | 0.900 |
| SVM-RBF | 75 | 5 | 3 | 17 | 0.920 | 0.938 | 0.850 |
| Random Forest | 76 | 4 | 3 | 17 | 0.930 | 0.950 | 0.850 |
| Retrieval only | 68 | 12 | 2 | 18 | 0.860 | 0.850 | 0.900 |
| Prototype verifier | 73 | 7 | 2 | 18 | 0.910 | 0.913 | 0.900 |
| Raw CoT-FD6 LLM | 44.6 ± 2.1 | 35.4 ± 2.1 | 2.8 ± 0.8 | 17.2 ± 0.8 | 0.618 ± 0.018 | 0.558 ± 0.026 | 0.860 ± 0.042 |

The paper also evaluates relative misclassification loss with false-positive cost fixed at 1 and false-negative cost varied over 1, 2, 5, and 10. These are hypothetical relative-cost scenarios, not measured monetary maintenance costs.

| Method | FN cost 1 | FN cost 2 | FN cost 5 | FN cost 10 |
|---|---:|---:|---:|---:|
| Logistic Regression | 8 | 10 | 16 | 26 |
| SVM-RBF | 8 | 11 | 20 | 35 |
| Random Forest | 7 | 10 | 19 | 34 |
| Retrieval only | 14 | 16 | 22 | 32 |
| Prototype verifier | 9 | 11 | 17 | 27 |
| Raw CoT-FD6 LLM | 38.2 ± 1.8 | 41.0 ± 1.9 | 49.4 ± 3.6 | 63.4 ± 7.5 |

Random Forest has the lowest relative loss when false-positive and false-negative costs are equal. Logistic Regression becomes preferable when missing degradation is penalized much more heavily because it produces fewer false negatives. The raw LLM is not preferred under any tested cost ratio.

### 5.8 Temporal diagnostic stability

Temporal behaviour is studied on three held-out NASA engines. Five sequential windows are selected around the retrospective Healthy-to-Degraded threshold for each engine, giving 15 observations. The LLM receives neither RUL nor the retrospective benchmark transition position.

| Measure | Result |
|---|---:|
| Raw LLM accuracy across 15 windows | 0.600 |
| Mean cross-trace agreement | 0.973 |
| Within-state adjacent diagnostic stability | 1.000 |
| Automatic coverage | Approximately 0.867 |
| Accuracy among accepted temporal diagnoses | Approximately 0.692 |
| Transition offset | −2 evaluated windows for each engine |

For all three engines, the LLM predicted Degraded in all five selected windows, including windows labelled Healthy under the retrospective RUL convention. The negative transition offset is not evidence of validated early fault detection. The authors emphasize the distinction between a stable diagnosis and temporal calibration.

### 5.9 Computational cost

| Dataset | Main LLM calls | Mean latency per trace | Input tokens | Output tokens | Estimated cost |
|---|---:|---:|---:|---:|---:|
| Synthetic | 2,500 | 3.021 ± 0.159 s | 1,500,475 | 445,464 | US$1.313 |
| NASA FD001 | 2,500 | 3.346 ± 0.083 s | 2,584,850 | 466,262 | US$1.780 |

Across principal, sensitivity, ablation, explanation, and temporal experiments, 8,675 LLM traces were executed successfully, consuming approximately 6.91 million input tokens and 1.58 million output tokens, with an estimated total token cost of approximately US$5.29 under the rates specified in the paper. The authors note that five sequential calls per diagnosis would increase latency substantially relative to conventional local classification unless inference is parallelized. Costs depend on invocation frequency, prompt length, parallelization, model, API prices, deployment location, and trace count.

## 6. Findings and Conclusions

The paper's central finding is that CoT-FD6 is better understood as an auditable diagnostic explanation, verification, and selective-governance layer than as a replacement for conventional supervised fault classifiers.

1. **Dataset dependence is substantial.** The raw LLM is near-perfect on the controlled synthetic benchmark but reaches only 0.618 ± 0.018 accuracy on the NASA FD001 common subset, where standard classifiers score 0.920–0.930.
2. **Consistency is not correctness.** NASA cross-trace agreement is 0.882 ± 0.013 despite much weaker accuracy. The temporal experiment also shows high stability alongside a systematic early Degraded bias.
3. **Verifier value depends on relative component quality.** On NASA FD001, the prototype verifier is stronger than the LLM and makes selective governance useful. On synthetic data, the verifier is less accurate than the LLM and causes many unnecessary escalations.
4. **Retrieval itself carries predictive information.** Retrieval-only accuracy is 0.860 on NASA FD001, higher than the raw memory-conditioned LLM's 0.618. This signal must not be credited to LLM reasoning.
5. **Evidence direction grounding is high, but is not full explanation validation.** Grounding rates are 0.982 and 0.995; SHAP correspondence varies sharply by dataset. Neither metric proves causal explanation or human usefulness.
6. **Operational deployment has cost and latency constraints.** Repeated API inference introduces time and monetary overhead, and the study does not establish high-frequency control suitability.

The authors propose future validation on physical industrial equipment and additional prognostics/fault-diagnosis datasets, human-subject studies with maintenance engineers to assess explanation usefulness, trust calibration and decision quality, learned or task-specific verification mechanisms, calibration of governance thresholds/support measures, alternative retrieval strategies, and local or edge LLMs for settings with tighter latency, privacy, and connectivity requirements.

## 7. Advantages

A key strength of the paper is its carefully separated and auditable workflow: training-only standardization and retrieval reduce leakage risk; run-level and engine-level partitioning prevent related time windows from crossing train/test boundaries; multiple structured outputs make the observable rationale inspectable; modal aggregation quantifies stochastic consistency; a deterministic prototype verifier supplies an independent diagnostic signal; and the governance stage preserves the raw LLM prediction instead of silently substituting another label. The study also makes meaningful component contributions measurable through retrieval-only baselines, ablations, trace-count sensitivity, evidence-grounding checks, SHAP comparison, temporal analysis, confusion counts, and cost logging. Its use of identical held-out instances for the key LLM-versus-classifier comparison is particularly valuable. The paper is transparent about the difference between consistency, grounding, prediction accuracy, selective accuracy, and actual operational validation.

## 8. Disadvantages and Limitations

**Author-acknowledged limitations:** The synthetic task is researcher-defined and does not establish generalization to unseen physical faults; only one NASA subset and one synthetic task are studied; the work does not test the system on physical industrial equipment; no maintenance engineers or operators participate in a human-subject explanation evaluation; no physical maintenance action is taken from a model output; the experiments do not establish improved human trust, explanation usefulness, maintenance quality, physical safety, or industrial deployment effectiveness; API inference has latency and monetary cost; and the study is not designed for high-frequency control. The authors also identify future needs for additional datasets, human evaluation, better-calibrated/task-specific verification and support measures, alternative retrieval approaches, and local/edge deployment.

**Critical observations based on the reported design and results:** The principal LLM results use only 100 held-out windows per dataset even though the full test partitions contain 252 synthetic and 393 NASA windows, limiting the scope of the direct repeated-LLM comparison. The NASA LLM subset has an 80:20 class imbalance, and the raw LLM's confusion counts show many false positives and weak Healthy recall; therefore a single accuracy figure would obscure important class-specific behaviour. The prototype verifier is a class-centroid method and may not represent complex multimodal or nonlinear class geometry; its synthetic false-escalation result demonstrates that verifier–LLM disagreement is not intrinsically safe or useful. Retrieval has a large independent predictive contribution, and the model's raw diagnosis can underperform retrieval-only voting, so attribution of improvement to LLM reasoning requires care. Feature-direction grounding checks internal agreement with supplied standardized values but does not demonstrate whether the selected features are causally diagnostic, whether the rationale is understandable to a technician, or whether it improves decisions. Finally, the reported temporal study is small (three engine trajectories and 15 windows) and retrospective; it cannot establish prospective early-warning performance. The paper does not specify CPU/GPU/RAM details for Colab, which limits hardware-level replication.

## 9. Research Gaps

The following gaps are either explicitly identified by the authors or follow directly from the study's stated boundaries and measured results:

1. **Physical manufacturing validation:** Evaluate the workflow with real industrial equipment and additional real fault/prognostics datasets rather than relying on a controlled synthetic task and one turbofan benchmark.
2. **Human-centred explanation evaluation:** Run studies with maintenance engineers/operators to measure comprehension, usefulness, actionability, trust calibration, and effect on decision quality.
3. **Verifier robustness and calibration:** Develop and evaluate task-specific or learned verification approaches; calibrate prototype-support measures and escalation thresholds against class-specific operational risks.
4. **More capable retrieval strategies:** Test alternative retrieval representations and similarity methods, while separately measuring the supervised information carried by retrieved labels.
5. **Prospective temporal validation:** Evaluate sequential warnings against observed physical failure onset and maintenance outcomes; the reported retrospective RUL transition offset is not prospective early-detection evidence.
6. **Latency-, privacy-, and connectivity-aware deployment:** Investigate local or edge LLM inference and strategies for reducing the cost of multiple samples per diagnosis.
7. **Broader comparative evaluation:** Repeat like-for-like evaluation on larger held-out sets, more operating conditions and faults, and more diverse assets to understand generalization and class-specific error behaviour.
8. **Explanation validity beyond feature-direction agreement:** Add causal/engineering validation and human assessment; numerical direction grounding and SHAP overlap alone do not establish explanation faithfulness or practical utility.

## 10. Relevance to Our Project

**Project direction:** *A Multi-Agent Framework for Neural Network-Based Automated Anomaly Inspection in Printed Circuit Boards (PCBs).* The source paper is not direct PCB defect-detection evidence. It studies multivariate machine sensor signals and diagnostic labels, not PCB photographs, pixel-level anomalies, localization, segmentation, or component-level inspection. Its relevance is therefore architectural and methodological rather than domain- or model-specific.

### What may be adopted as design principles

- **Keep specialist outputs separable.** The paper's raw LLM diagnosis and independent verifier are never collapsed into one opaque label. A future multi-agent PCB workflow could preserve separate outputs from the visual anomaly model, secondary verifier/critic, and report-generation stage so disagreements remain traceable.
- **Use explicit structured evidence.** The paper constrains each rationale to known feature names and checkable directions. In PCB inspection, the analogous principle would be for any reasoning/reporting component to cite grounded outputs from an upstream model (for example, defect category, region coordinates/mask, confidence, or image identifier) rather than invent visual evidence. Those are possible design translations, not techniques tested by this paper.
- **Introduce an independent verification path.** CoT-FD6 checks the LLM-selected class using an independent prototype route. A PCB system could investigate a distinct verification mechanism appropriate to image outputs, but the paper does not establish which visual verifier should be used.
- **Make abstention explicit.** The accept-or-human-review rule is relevant to industrial inspection where uncertain or conflicting outputs should not automatically pass. A PCB adaptation should measure both accepted-case quality and coverage, plus missed defects and unnecessary escalation.
- **Control data leakage.** The run-/engine-group split principle transfers conceptually: in PCB experiments, partition by the appropriate independent unit (such as board, physical panel, acquisition batch, or source image family) so near-duplicate crops or images from the same board do not leak across training and test partitions.
- **Evaluate each component independently.** Retrieval-only baselines, ablation, verifier metrics, calibration/coverage metrics, and cost/latency accounting are useful experimental practices for a multi-agent inspection pipeline.

### What should not be copied without validation

- The paper's cosine retrieval over standardized tabular sensor vectors and class-centroid prototype verifier are not shown to work for PCB images or visual anomaly maps.
- Its five-trace GPT-4.1-mini prompting setup is not evidence that multiple LLM calls improve PCB defect detection; the paper's NASA trace-count study shows no monotonic accuracy gain.
- Its sensor-window features, NASA Healthy/Degraded threshold, synthetic motor classes, and reported accuracy values cannot be used as PCB dataset or model results.
- Its acceptance rule is only as useful as the relative reliability of the LLM and verifier. The paper demonstrates both a useful NASA case and an over-conservative synthetic case.
- Its results do not justify describing CoT-FD6 itself as a multi-agent system. The source presents a multi-stage LLM-assisted framework with a deterministic verifier, not a set of autonomous, role-specialized agents.

### Possible research opportunities for the PCB framework

Without fixing a final architecture, the paper suggests evaluating whether a multi-agent PCB inspection system can maintain independently auditable model outputs, attach grounded visual evidence to explanations, check predictions through an independent path, and route disagreements or low-confidence cases to human review. The evaluation should separately report detection/classification/localization quality, verifier performance, false acceptance and false escalation, accepted-case quality versus coverage, explanation-grounding quality, generalization across board/acquisition groups, and end-to-end latency. These are project hypotheses to test on PCB data, not conclusions supported by the CoT-FD6 experiments.

## 11. Overall Assessment

This is a useful methodological reference for research concerned with trustworthy, auditable industrial AI decision support, LLM-generated diagnostic explanations, independent verification, and selective human escalation. Its strongest contribution is the disciplined decomposition of a diagnosis into distinct signals and an evaluation that exposes where each signal helps or fails. The group-aware data splitting, retrieval-only comparison, component ablations, distinction between agreement and correctness, and coverage-aware reporting are particularly useful practices.

Its predictive findings are mixed and highly dataset-dependent. Conventional classifiers outperform the raw LLM on NASA FD001, and training-reference retrieval alone is more accurate than the memory-conditioned LLM there. The accepted subset achieves higher selective accuracy, but only at reduced coverage and by relying on a verifier whose performance differs across datasets. Explanation grounding is encouraging but is not equivalent to causal or human-validated explanation quality. The temporal results are stable but biased relative to the retrospective boundary.

**Value for the PCB literature survey:** Moderate as an adjacent-domain reference for agentic/LLM-assisted orchestration principles, evidence-grounded explanations, verification, and escalation; low as direct evidence for PCB defect-detection algorithms, datasets, annotation, or vision-model performance. It should be cited in the review as smart-manufacturing diagnostic workflow research, not as a PCB inspection method.

## Source and Page Guide

Page references below refer to the journal pagination; PDF page numbers are shown in parentheses where useful.

| Topic | Paper location |
|---|---|
| Title, authors, DOI, abstract | p. 6865 (PDF p. 1) |
| Motivation and contribution positioning | pp. 6865–6867 (PDF pp. 1–3) |
| Research gap and related work | pp. 6867–6869 (PDF pp. 3–5) |
| CoT-FD6 six-stage workflow and architecture | pp. 6870–6873; Figure 1 on p. 6871 (PDF pp. 6–9) |
| Diagnostic quality, grounding, governance, temporal metrics | pp. 6873–6877 (PDF pp. 9–13) |
| Operational scope and deployment boundaries | p. 6877 (PDF p. 13) |
| Implementation, datasets, split, prompt and baselines | pp. 6877–6882 (PDF pp. 13–18) |
| Main results and governance | pp. 6882–6884; Figure 2 on p. 6884 (PDF pp. 19–21) |
| Ablation, retrieval-only, explanation grounding | pp. 6885–6887; Figure 3 on p. 6886 (PDF pp. 21–23) |
| Confusion analysis, temporal stability and cost | pp. 6887–6889; Figure 4 on p. 6888 (PDF pp. 23–25) |
| Overall interpretation and conclusion/future work | pp. 6889–6890 (PDF pp. 25–26) |
| Prompt templates and representative rationale | pp. 6890–6892 (PDF pp. 26–28) |

## Reference

Kiangala, K. S., & Wang, Z. (2026). Explainable LLM-assisted fault diagnosis for smart manufacturing using multi-trace diagnostic rationales and verification. *The International Journal of Advanced Manufacturing Technology, 146*, 6865–6894. https://doi.org/10.1007/s00170-026-19043-z


## Full 30-Page Re-verification Addendum

The review was rechecked against the complete 30-page PDF, including the appendices and final reference pages. The following details are added here to make several result distinctions and source boundaries explicit.

### Additional governance results from Table 4

For the accepted NASA FD001 subset, the paper additionally reports **Degraded-state sensitivity of approximately 0.964** and **Healthy-state specificity of approximately 0.879**. These are conditional/selective results and must be read together with automatic coverage of 0.660 ± 0.020; they do not describe all 100 evaluation instances. The paper's interpretation is that the verifier's usefulness depends on the relative error structures of the raw LLM and verifier. On the synthetic subset, verifier accuracy is 0.730, lower than raw LLM accuracy, and false escalation is 0.269 ± 0.003. On NASA FD001, verifier accuracy is 0.910 and false escalation is 0.039 ± 0.009.

### Additional ablation details

The NASA ablation results in Table 6 are based on a fixed 36-instance subset, not the principal 100-instance subset. A3 retains the raw no-memory modal diagnosis but adds governance: coverage is 0.278 and accepted-subset accuracy is approximately 0.800, with approximately 92.9% of raw LLM errors captured. A4 (full memory-conditioned configuration) reports raw accuracy 0.657 ± 0.032, macro-F1 0.622 ± 0.035, coverage approximately 0.713, and selective accuracy approximately 0.922. The paper describes the synthetic no-memory variants as lying in an approximate 0.36–0.42 raw-accuracy range, while the full memory-conditioned configuration reached 1.000 in all three repetitions. Exact synthetic A1–A3 values are not supplied in the extracted Table 6 presentation and are therefore not invented here.

### Temporal-analysis details

Table 11 identifies the three held-out NASA engines as **1, 5, and 11**. Their RUL sequences are 42, 32, 22, 12, 2; 49, 39, 29, 19, 9; and 50, 40, 30, 20, 10, respectively. Each reference-label sequence is H,H,D,D,D, while the raw LLM labels are D,D,D,D,D for all three. Per-engine cross-trace agreement is 1.000, 1.000, and 0.920; coverage is 0.800, 1.000, and 0.800; accepted accuracy is 0.750, 0.600, and 0.750. Each has a transition offset of −2 evaluated windows. This is a retrospective RUL-threshold comparison, not a prospective failure-onset experiment.

### Data and implementation availability

The paper's Data Availability statement identifies the authors' CoT-FD6 GitHub repository as the source for code, experimental notebooks, synthetic data-generation procedures, and result files: [CoT-FD6 repository](https://github.com/sokikahio-max/CoT-FD6). It also identifies a versioned Zenodo archive: [10.5281/zenodo.22061950](https://doi.org/10.5281/zenodo.22061950). NASA C-MAPSS FD001 is attributed to the NASA Prognostics Data Repository. These are source-paper availability statements; this review does not claim to have independently executed the repository or reproduced the experiments.

### Complete PDF page coverage

| PDF pages | Contents checked |
|---|---|
| 1–2 | Article metadata, abstract, introduction, stated contributions |
| 3–5 | Related work and the authors' research-gap positioning |
| 6–9 | CoT-FD6 six-stage definition, architecture (Figure 1), feature representation, retrieval, rationale generation, aggregation, verifier, governance and algorithm |
| 10–13 | Diagnostic-quality, evidence-grounding, RF-SHAP, governance and temporal metrics; operational scope and deployment boundaries |
| 14–18 | Python/Colab and LLM configuration, synthetic and NASA datasets, windowing, leakage-safe partitioning, prompts, baselines, repeated inference, sensitivity, ablation and evaluation protocol |
| 19–20 | Table 3 predictive comparison, Table 4 governance results, Figure 2 and trace-count analysis |
| 21–22 | Table 5 trace-count sensitivity, Table 6 ablation, Table 7 retrieval-only comparison, Figure 3, Table 8 grounding and RF-SHAP results |
| 23–24 | Table 9 confusion counts, Table 10 relative loss, Table 11 temporal trajectories, Figure 4 and Table 12 computational cost |
| 25–26 | Overall interpretation, study boundaries, conclusion and future work |
| 27–28 | Appendix prompt schema, structured-output interpretation and representative generated diagnostic trace; data availability and declarations |
| 29–30 | Bibliographic references and publisher's note |

The figures are architecture and results illustrations for the sensor-diagnosis workflow. None depicts a PCB inspection pipeline, PCB defect image, PCB annotation scheme, or PCB vision-model result. The references on pages 29–30 are the paper's bibliography, not experimental evidence produced by the authors' CoT-FD6 system.
