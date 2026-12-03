# Aligning Quality Management and Data Science with AI Agents for Process Optimization in Manufacturing: A Survey

## Detailed Literature Review

> **Source-scope notice:** This review is based on the complete 28-page PDF supplied for this task. The article is a systematic mapping study (SMS) about manufacturing process optimization, quality management, data-science frameworks and AI agents. It is **not** a PCB-specific defect-detection paper and does not report a PCB dataset, a PCB vision model, or a PCB model-training experiment. The relevance section therefore distinguishes transferable framework ideas from PCB-specific evidence that the article does not provide.

## 1. Paper Details

| Field | Details |
|---|---|
| Title | *Aligning quality management and data science with AI agents for process optimization in manufacturing: A survey* |
| Authors | Lukas Bahr, Lucas Poßner, Judith Wewerka, José Bittencourt, Sophie Gröger, and Rüdiger Daub |
| Year | 2026 |
| Journal | *Journal of Industrial Information Integration* |
| Volume / article number | Volume 52 (2026), article 101129 |
| Article type | Full Length Article; systematic mapping study |
| DOI | [10.1016/j.jii.2026.101129](https://doi.org/10.1016/j.jii.2026.101129) |
| Received / revised / accepted | 25 February 2026 / 23 April 2026 / 30 April 2026 |
| Available online | 9 May 2026 |
| Research objective | To map how data-science frameworks (DSFs) reflect ISO 9000 quality-management principles, compare CRISP-DM with DMAIC, synthesize the tasks and effects of data-driven manufacturing process optimization, examine the roles and challenges of AI agents, and use the findings to propose an Agentic Process Optimization Framework (APOF). |

The authors are affiliated with the Technical University of Munich, BMW Group, Technical University of Chemnitz, and Fraunhofer IGCV (Germany). The article appears in the *Industrial IoT* special issue. The paper reports support from the Bavarian Ministry of Economic Affairs, Regional Development and Energy, the BayVFP “Digitalization” funding line, the KIWIS project, and BMW Group. Its competing-interest statement identifies BMW Group employment and funding relationships for some authors.

## 2. Problem Statement

The paper addresses the difficulty of integrating data-driven approaches into established manufacturing quality-management systems (QMSs). Manufacturing organisations increasingly collect data from industrial internet of things (IIoT) equipment, machine logs and sensors. Data science (DS) can use these data to detect anomalies, predict product quality, monitor processes and optimize production. However, conventional process-optimization (PO) and quality-management practices are generally process-centric and governed by standards such as ISO 9000/9001 and ISO 13053, while common DS frameworks are more data-centric and exploratory.

The authors identify four connected problems:

1. **Incomplete quality-management alignment of DSFs.** It is unclear whether established DS frameworks provide the customer focus, process orientation, evidence, improvement practices, roles and traceability expected by a QMS.
2. **Different methodological orientations.** DMAIC (Define, Measure, Analyze, Improve, Control) is process-centric and control-oriented. CRISP-DM is data-centric and exploratory. Their phases appear comparable in places, but their objectives, data handling, evaluation criteria and representations of knowledge differ.
3. **Uncertain practical effectiveness.** Reported improvements in productivity, quality, reliability and decision support are promising, but their transfer to real manufacturing depends on data quality and availability, process complexity, generalization, organizational readiness and real-time constraints.
4. **Fragmented agent capabilities.** AI agents may reason over domain knowledge, make decisions and coordinate analytics or tools. Before this study, the authors state that there had been no systematic review of AI-agent applications for manufacturing PO.

The conceptual premise is the **physical–process–information (PPI) model** (Figure 1, printed page 2). The physical layer contains manufacturing data assets such as sensor streams, machine states and logs; the process layer gives those data manufacturing and quality context; and the information layer represents analytical outputs such as features and performance indicators. The authors argue that value requires data continuity and application integration across all three layers.

The central hypothesis is that AI agents can coordinate data-science approaches and reason over heterogeneous information across the PPI layers, thereby supporting human experts’ PO decisions.

## 3. Dataset and Evidence Base

### 3.1 Nature of the dataset

This study does not train a defect detector on an image dataset. Its evidence base is a selected corpus of **96 publications** used in a systematic mapping study. Therefore, dataset fields commonly expected for a computer-vision experiment—image count, image resolution, PCB classes, bounding boxes, masks, train/validation/test split, augmentation and image preprocessing—are **not applicable to this paper**.

### 3.2 Search sources and selection

The searches covered ScienceDirect (Elsevier), IEEE Xplore and SpringerLink. The authors also used backward reference searching and Google Scholar alerts. The main search period was January 2020 to January 2026. Older foundational works such as CRISP-DM, DMAIC and TDSP were treated in the background and could be recovered through backward references.

The search strategy used the PICO (population, intervention, comparison, outcome) framework. Population concerned manufacturing process optimization and quality-management activities; intervention covered data-driven and AI-enabled approaches including ML, reinforcement learning (RL), AI agents and multi-agent systems; comparison terms included Six Sigma, DMAIC and ISO standards but were optional because pilot searches showed low recall; outcomes concerned reported effects, limitations and agent roles.

### 3.3 Publication selection counts

| Selection stage | Publications remaining |
|---|---:|
| Initial database search (ScienceDirect, IEEE Xplore, SpringerLink; January 2020–January 2026) | 15,162 |
| After language and open-access filtering | 4,487 |
| After excluding reviews, patents and unpublished theses | 2,312 |
| After title-and-abstract screening | 489 |
| After full-text eligibility assessment | 89 |
| Additional publications from backward search and Google Scholar alerts | 7 |
| **Final corpus** | **96** |

The article’s PRISMA-style diagram (Figure 4, printed page 7) and accompanying text report 89 full-text-selected publications, six additions from backward reference searching, and one Google Scholar alert, yielding the stated corpus of 96. Appendix Table 8 is explicitly headed “List of the 94 publications,” which does not match the stated 96-publication corpus. The paper does not explain this two-publication difference; it is retained as an unresolved internal reporting discrepancy.

### 3.4 Inclusion and exclusion rules

**Inclusion:** Publications had to apply data-driven, ML, analytics-based or AI-agent-based methods to manufacturing PO, and their title, abstract or keywords had to indicate relevance to the PICO framework.

**Exclusion:** Publications were excluded if they were not in English, were not electronically accessible through open access, were review papers/patents/unpublished theses, did not address the research questions, or applied analytics without addressing PO, quality improvement or decision-making.

### 3.5 Manufacturing domains represented

The paper groups evidence across additive manufacturing, assembly and robotics, electronics and semiconductor, metal forming, polymers and injection molding, process industries, subtractive machining, and welding and joining (Table 5, printed page 10). It states that real-world data validation was reported in 84% of the publications.

No PCB-specific subset, PCB image dataset or PCB defect-class distribution is given in the paper. Electronics and semiconductor applications appear in the survey, but they must not be treated as equivalent to PCB optical defect inspection.

## 4. Methodology

### 4.1 Systematic mapping study procedure

The research protocol (Figure 3, printed page 5) follows established SMS guidelines and consists of:

1. Formulating four research questions.
2. Defining search rules using PICO and Boolean combinations of population/intervention terms.
3. Selecting publications using inclusion/exclusion rules and supplementary backward searching/alerts.
4. Extracting structured information from each included publication.
5. Synthesizing results using descriptive and qualitative methods, frequency-based summaries and interpretation for each research question.

Two reviewers independently coded publications. Disagreements were discussed and resolved through consensus. The extracted information was organized in eight categories: bibliographic information; DSF/QM alignment; CRISP-DM/DMAIC correspondence; analytical tasks and methods; reported effects and challenges; agent roles and coordination; agent contributions and challenges; and relevant observations beyond the RQs.

### 4.2 Research questions

| RQ | Research question |
|---|---|
| RQ1 | To what extent do DSFs reflect the QM principles of ISO 9000? |
| RQ2 | How does CRISP-DM compare with DMAIC as defined in ISO 13053-1? |
| RQ3 | What are the analytical tasks, effects and challenges of data-driven methods for PO? |
| RQ4 | What are the functional roles, coordination mechanisms, contributions and challenges of AI agents in supporting PO? |

### 4.3 Mapping data-science frameworks to ISO 9000

Four DSFs are evaluated: Data Mining Methodology for Engineering Applications (DMME), Team Data Science Process (TDSP), Cross-Industry Standard Process for the Development of Machine Learning Applications with Quality Assurance (CRISP-ML(Q)), and Data Science Process Model (DASC-PM).

The authors assess five ISO 9000 principles: customer focus, evidence-based decision-making, improvement, process approach and relationship management. Leadership and people engagement are acknowledged but left outside the RQ1 mapping because the authors treat them primarily as organizational and cultural requirements.

Alignment is coded on a five-level qualitative scale: does not address, minimally addresses, moderately addresses, mostly addresses and fully addresses. Two authors independently assess alignment from source material; differences are discussed to consensus.

The four frameworks have distinct structures:

- **DMME:** Extends CRISP-DM with technical understanding, technical realization and technical implementation phases for engineering/manufacturing use. It moderately addresses process approach and evidence-based decisions, but does not address customer focus or relationship management and gives limited support to formal post-deployment control.
- **TDSP:** Has five phases—business understanding, data acquisition and understanding, modeling, deployment, and customer acceptance. It explicitly includes data acquisition and strongly supports evidence-based decision-making and customer focus. Its Azure dependency limits tool-agnostic use, and its improvement/quality-assurance loop is not formalized.
- **CRISP-ML(Q):** Adds monitoring and maintenance to CRISP-DM and embeds quality assurance in each phase, using risk-based thinking and Six Sigma concepts. It provides strong process, evidence and improvement mechanisms, but has no explicit data-collection phase and does not explicitly address relationship management.
- **DASC-PM:** Uses five phases—project order, data provision, analysis, deployment and application—within seven areas: data, analytical methods, deployment, application, domain, scientificity and IT infrastructure. It provides detailed workflows and six project roles, with strong process-approach support and substantial relationship/evidence/improvement support. Continuous stakeholder feedback is not fully specified.

The paper concludes that **none of the four DSFs fully aligns with the selected ISO 9000 principles**. It highlights trade-offs between frameworks emphasizing process standardization and those emphasizing stakeholder engagement.

### 4.4 CRISP-DM compared with DMAIC

CRISP-DM has six iterative phases: business understanding, data understanding, data preparation, modeling, evaluation and deployment. DMAIC has five phases: define, measure, analyze, improve and control.

| Comparison dimension | DMAIC | CRISP-DM |
|---|---|---|
| Main orientation | Process-centric; structured and controlled PO | Data-centric; understanding data and building models |
| Data handling | Data collection is planned and evaluated in Measure | Primarily relies on existing datasets; emphasizes understanding and preparation |
| Typical tools | SIPOC, value-stream mapping (VSM), critical-to-quality (CTQ) trees, Ishikawa cause-and-effect matrices, FMEA and control charts | Exploratory data analysis, feature extraction, clustering, classification, regression, optimization and model interpretation |
| Evaluation | Process capability, defects per million opportunities, sigma level and control charts | Accuracy, precision/recall, F1-score, AUC and model sensitivity |
| Competencies | Quality-management/domain expertise, statistics and design of experiments | Data-science proficiency, statistical learning, programming and data engineering |
| Knowledge representation | Structured problem-solving artifacts, control charts, FMEA and audit documentation | Features, vectors, statistical metrics, model parameters and dashboards |

The phase correspondences are only functional, not exact: DMAIC Define/Measure relate to CRISP-DM Business/Data Understanding; DMAIC Analyze overlaps with Data Preparation/Modeling; Improve is only partly comparable to Evaluation; Control corresponds broadly to Deployment, but DMAIC places stronger emphasis on sustained process control and audits. Figure 5 (printed page 9) visualizes the conceptual overlaps with PDCA.

### 4.5 Taxonomy of data-driven PO tasks and modeling methods

Figure 6 (printed page 11) organizes methods by Gartner’s four analytical types:

| Analytical type | Task(s) in the paper | Methods identified |
|---|---|---|
| Descriptive | Process monitoring | Classification, clustering and regression |
| Diagnostic | Anomaly and fault detection | Classification and clustering |
| Diagnostic | Root-cause analysis | Classification, including white-box regression trees |
| Diagnostic | Process discovery | Process mining and causal discovery |
| Predictive | Predictive maintenance | Classification, clustering and regression |
| Predictive | Predictive quality | Classification and regression |
| Prescriptive | Process-parameter optimization | Model-based optimization, mathematical optimization, regression and RL |
| Prescriptive | Schedule optimization | Classification, mathematical optimization and RL |

The survey notes that classification and regression are the most frequently adopted approaches. Supervised models trained on labeled data often perform robustly; interpretable tree-based methods are valued for explainability and evidence-based decisions. Methods such as RL and model-based optimization are gaining research attention but are less represented in practical deployments because they require stronger assumptions and tighter integration with process knowledge. Many papers address one isolated analytical task rather than integrating several analytical types.

### 4.6 AI-agent roles and coordination mechanisms

The paper classifies manufacturing AI-agent publications into three functional roles (Figures 7 and discussion on printed pages 13–14):

**Decision-making agents** directly perform PO tasks such as parameter optimization, scheduling, predictive maintenance and control. They include single-agent and hybrid RL systems as well as multi-agent reinforcement learning (MARL) systems. Hierarchical leader–follower structures are described as one coordination mechanism.

**Knowledge-reasoning agents** synthesize heterogeneous data and domain knowledge for diagnosis, explanation and decision support. The paper describes LLMs coupled with knowledge graphs and retrieval-augmented generation (RAG) to ground reasoning in domain-specific material such as FMEA risk assessments. It also discusses tool-augmented reasoning using APIs, SQL queries and simulations.

**Orchestration agents** coordinate agents, tools and workflows across system layers. The surveyed mechanisms include MARL, semantically enriched asset-administration shells, Kubernetes-based edge-to-cloud service migration, hierarchical planning, game-theoretic coordination and digital-twin orchestration.

The authors emphasize that these categories are functional roles, not a claim that every manufacturing system must implement exactly three separate software agents.

### 4.7 Proposed Agentic Process Optimization Framework (APOF)

APOF is proposed in Section 6 as a conceptual architecture that integrates process-centric QM governance with data-centric analytics. Figure 8 (printed page 16) shows four distinct but interdependent components:

1. **Business governance:** Customers, stakeholders and a project coordinator define objectives, success criteria, constraints and oversight. The coordinator monitors progress, ensures policy/quality alignment and can override agent decisions.
2. **AI agent system:** Three LLM-capable roles—knowledge-reasoning, orchestration and decision-making—operate under governance constraints and continuous human oversight. The orchestration agent mediates between the other two and maintains shared project state. The knowledge-reasoning agent retrieves and contextualizes data, interprets analytical results against quality constraints and formulates root-cause hypotheses. The decision-making agent operationalizes analytics through tools and incorporates human feedback/override.
3. **Data system:** Implements data continuity across the physical, process and information layers. It captures sensor signals, machine states and logs; contextualizes them with process activities and QMS quality artifacts; and abstracts them into features, KPIs and insights. Contextual metadata include product identifiers, timestamps and versioning. The proposed storage strategy combines relational, time-series, graph and vector databases. The system is also described as applying data validation, completeness checks and access control.
4. **Tool system:** Bridges agent decisions to executable actions and existing IT. Its modules are data foundations, model life cycle (training, validation and maintenance), operationalization (deployment, control and monitoring) and reporting. Reports/monitoring feed back to the orchestration layer and project coordinator.

APOF is intended to integrate rather than replace existing QM practices such as Six Sigma and PDCA. The human role is framed as project coordinator/supervisor rather than being removed from the process.

**Important implementation status:** APOF is proposed in this survey. The authors explicitly state that implementation, a comparative analysis against existing frameworks and benchmarking are outside the paper’s scope and are planned for future research. No implemented APOF experiment, software stack, trained agent model, agent prompt, inter-agent protocol, hardware specification or runtime benchmark is reported.

**Additional APOF attributes listed by the authors (Section 6.2, printed page 17):** The paper names adaptive monitoring (continuous model monitoring and adaptation to distributional/process shifts); compliance and auditability (audit trails and lifecycle control intended to support ISO 9001); democratization of AI (natural-language requests translated into analytical workflows, alongside tools such as AutoML); knowledge formalization (capturing tacit human knowledge as agent domain knowledge); knowledge integration (semantically connecting anomalies with quality artifacts such as FMEAs); QM interoperability (a process layer intended to ingest different vendors' QMS data); and traceability (integrating traceability into agent decision-making, with reference to ISO 9001 and ISO/IEC 42001). These are proposed framework attributes, not experimentally demonstrated outcomes.

## 5. Experimental Setup and Evaluation

### 5.1 Evaluation design

This is a systematic mapping study, not a controlled model-development experiment. Consequently, conventional experiment details such as GPU/CPU model, RAM, operating system, ML framework, optimizer, learning rate, batch size, epochs, image dimensions, augmentation, per-class train/validation/test counts and independent test-set results are **not reported / not applicable**.

The study’s evaluation consists of (a) qualitative mapping of four DSFs against five QM principles, (b) phase- and criteria-based comparison of CRISP-DM and DMAIC, (c) taxonomy and synthesis of reported analytical tasks and performance measures in the selected publications, and (d) qualitative classification of AI-agent roles, coordination mechanisms and challenges. The authors report independent coding by two reviewers and consensus resolution.

### 5.2 Quantitative outcomes synthesized from the literature

The following figures are results reported by individual publications included in the SMS, not measurements produced by the authors’ own APOF implementation. Different rows concern different domains, datasets, tasks and evaluation conditions and should not be treated as a head-to-head benchmark.

| Objective / task | Reported result | Context and qualification in the paper |
|---|---:|---|
| Cycle-time reduction | Up to 11.1% in simulation; 5.5% in real-world validation | Digital shadow with genetic algorithm for production optimization [147] |
| Production makespan | Median reduction of 8–11%; up to 10–15% in simulated job-shop scenarios | Product-quality prediction integrated into rescheduling [150] |
| Schedule optimization | Makespan improved to 71.8 minutes (Table 7 reports 72 min) | Multi-objective evolutionary optimization with counterfactual explanations [148] |
| Quality prediction | Above 90% accuracy in cited quality tasks | Includes an SVM-based weld-defect detection example with 92% accuracy [123] |
| Weld quality classification | AUROC 0.997 | High-speed imaging and ML for laser welding [83] |
| Defect detection | AUC 0.98 | Windshield manufacturing, not PCB inspection [102] |
| Anomaly detection | AUROC 99.6% | Industrial anomaly-detection study [133] |
| Anomaly detection | F1 greater than 91% | Industrial manufacturing study [136] |
| Wear-state classification | 95% accuracy in the Section 4.3.2 narrative; 99% in Appendix Table 7 | Deep-learning-based domain adaptation for generalized wear detection during blanking [105]. These two values are both printed in the article and are retained with their source locations rather than reconciled. |
| Wire-arc additive manufacturing anomaly detection | 30% improvement over state-of-the-art methods in the Section 4.3.2 discussion | Semi-supervised real-time anomaly detection [86]. Appendix Table 7 separately lists 100% validation accuracy for [86]; the paper does not explain the relationship between these reported measures. |
| Quality prediction for honed bores | R² = 82% | Machine-learning quality prediction [122] |
| Printed polymer dimensional prediction | MAPE = 1.35% | Physics-guided data-driven prediction [87] |
| LLM process-model quality assessment | 8.6/10 | Order-manufacturing case [139] |

The abstract summarizes outcomes as cycle-time reduction up to 5.5%, makespan reductions of 8–11%, predictive quality accuracy above 90% and fault-detection improvements up to 30%. In the detailed discussion, the paper also reports an 11.1% simulated cycle-time reduction and 10–15% makespan reductions in simulated scenarios. These figures have different evidence contexts; the broader abstract summary should not erase the more specific qualifications.

### 5.3 Additional outcomes shown in Appendix Table 7

Selected examples from the paper’s Appendix Table 7 (printed page 19) include:

| Reference | Result reported in Table 7 | Target |
|---|---:|---|
| [128] | Classification accuracy 100% | Decision support / reliability |
| [101] | Classification F-score 85% | Decision support / quality |
| [137] | Root-cause localization AUC 93% | Decision support / reliability |
| [99] | RL task success rate approximately 100% | Productivity |
| [117] | Optimization runtime below 12 min versus 30 h | Productivity |
| [95] | Process time reduced by 48% | Productivity / quality |
| [102] | Defect-detection AUC 0.98 | Quality / decision support |
| [133] | Anomaly-detection AUROC 99.6% | Quality / productivity |
| [98] | Defect-detection F1 score 1.0 | Quality / reliability |
| [135] | Anomaly-detection AUROC 99.3% | Quality / productivity |
| [136] | Anomaly-detection F1 greater than 91% | Quality / productivity |
| [151] | F1 = 0.83 (few-shot learning) | Reliability / productivity |
| [86] | Validation accuracy 100% | Quality / reliability |
| [105] | Wear-state accuracy 99% | Reliability |

These are heterogeneous literature-reported results, not a single reproducible benchmark. The appendix uses decimal and percentage notation in different places; the table’s original scale is retained where possible.

### 5.4 Five recurring deployment challenges

Table 6 (printed page 13) clusters manufacturing data-science challenges in descending order of frequency:

| Rank | Challenge cluster | References listed in paper |
|---:|---|---|
| 1 | Data quality and availability | [82–85, 91, 93, 94, 96–98, 105, 109, 115, 116, 118, 119, 122, 128, 131, 133–136, 141, 144, 151] |
| 2 | Process complexity and variability | [88, 90, 102–104, 106, 107, 113, 121, 126, 130, 132, 145, 146, 149] |
| 3 | Organizational and standardization barriers | [81, 95, 99, 100, 110, 120, 129, 138, 139, 150] |
| 4 | Model generalization and scalability | [86, 89, 92, 111, 123, 125, 140, 147] |
| 5 | Computational and real-time constraints | [108, 114, 117, 124] |

The article explains that missing values, sensor noise, expensive labeling and class imbalance impair data-driven methods; nonlinear and stochastic process dynamics complicate modeling; fragmented governance and manual correction restrict automation; domain shifts necessitate retraining; and computationally expensive methods may violate production cycle-time constraints.

### 5.5 Training, validation and independent testing

The paper surveys the performance of other publications but does not provide a shared training/validation/test protocol for those studies. It states that 84% of the publications report real-world data validation. It does not present one common independent test set, pooled confidence intervals, standardized cross-paper comparison or a reproducible re-analysis of all models. The cited result values must therefore be read in their original study contexts.

## 6. Findings and Conclusions

The principal findings are:

- None of the four evaluated DSFs fully satisfies the five mapped ISO 9000 principles. Customer focus, relationship management and long-term improvement are recurring weaknesses.
- CRISP-DM and DMAIC are complementary but structurally distinct. The former is data-centric and exploratory; the latter is process-centric, evidence-oriented and focused on sustained control.
- Data-driven methods address descriptive monitoring, diagnostic detection/root-cause analysis/process discovery, predictive maintenance/quality and prescriptive parameter/schedule optimization.
- Classification and regression are prevalent methods. More complex model-based and RL approaches are attracting attention but are less represented in practical applications.
- The surveyed literature reports improvements in productivity, quality, reliability and decision support, but outcomes are dependent on data quality, process stability, integration and method–context fit. Publication bias likely overstates typical performance because negative or negligible results are underrepresented.
- AI agents are categorized as decision-making, knowledge-reasoning and orchestration entities. Their potential lies in moving from isolated analytical tasks toward coordinated, system-level analytics, but they do not remove the need for human oversight or sound industrial infrastructure.
- The authors propose APOF to connect quality governance, agents, data continuity and tool execution. It is a conceptual proposal requiring implementation and benchmarking.

The conclusion recommends investment in IT/data infrastructure, integration of DS initiatives with ISO 9001/13053 governance, translation of technical results into economic measures, and use of mature machine-assisted modeling techniques. Future research should evaluate agentic PO in manufacturing, investigate process-control and monitoring mechanisms, and study governance of human–agent collaboration in a QMS.

## 7. Advantages

The paper’s main strength is its integrated treatment of quality management, data-science workflows, manufacturing analytics and agentic AI rather than examining each in isolation. It uses an explicit systematic mapping protocol, a documented publication-selection funnel, structured data extraction, independent reviewer coding and consensus resolution. The crosswalk between ISO 9000 principles and four DSFs exposes concrete process-governance weaknesses; the CRISP-DM/DMAIC comparison clarifies why data-centric model development and process-centric control should be coordinated rather than conflated. Its taxonomy spans descriptive, diagnostic, predictive and prescriptive manufacturing tasks, and the outcome synthesis provides examples across productivity, quality, reliability and decision support. The three agent roles and four-component APOF architecture offer a useful conceptual vocabulary for reasoning, execution and orchestration while retaining business governance and human oversight. Figures 1, 6, 7 and 8 make the PPI model, task taxonomy, agent roles and proposed architecture accessible as a coherent framework.

## 8. Disadvantages and Limitations

**Author-acknowledged limitations:** The search is restricted to English-language, open-access publications from 2020–January 2026 and to three digital libraries (ScienceDirect, IEEE Xplore and SpringerLink); older knowledge-development chains and work outside those sources may therefore be underrepresented, although backward reference searching partially mitigates the limitation. The DSF-to-ISO mapping and CRISP-DM/DMAIC comparison involve subjective judgment despite a structured two-author assessment and group consensus. Effectiveness is synthesized qualitatively from reported indicators and is vulnerable to publication bias because studies with negligible or negative results are underrepresented. The AI-agent findings are a snapshot of the field as of January 2026. APOF itself is not implemented, comparatively evaluated or benchmarked in this paper; the authors explicitly defer those activities to future research. **Critical observations based on the paper:** the evidence combines very different manufacturing sectors, tasks, datasets, metrics and study designs, so headline results cannot support direct ranking of models or a pooled estimate of expected performance. The search rules’ open-access restriction and limited database coverage may affect reproducibility and coverage. The review’s detailed numerical synthesis does not consistently provide sample sizes, uncertainty estimates, baseline definitions or standardized validation protocols for every cited result. Appendix Table 7 contains some values whose wording/scales differ from the surrounding narrative (for example, the wear-state accuracy for reference [105]); such discrepancies need checking against the primary studies before reuse. The article does not provide an implementable APOF specification such as agent prompts, state schemas, message protocols, tool authorization policy, failure recovery, latency budget or formal safety cases. It also provides no PCB-specific imaging pipeline, dataset protocol or evidence that APOF improves PCB defect-detection performance. These are limits of this paper as evidence, not claims that the authors tested and failed to solve those problems.

## 9. Research Gaps Supported by the Paper

The following gaps are either explicitly identified by the authors or follow as bounded deductions from the paper’s evidence:

1. **Empirical validation of agentic PO frameworks.** APOF needs an implementation and benchmarking against existing approaches; the authors explicitly leave this for future work.
2. **Long-term control and monitoring.** The authors call for research on process-control and monitoring mechanisms, including continuous model monitoring, validation and retraining as distributions and process conditions change.
3. **Human–agent governance.** Further research is needed on how human–agent collaboration, oversight, accountability and override should operate within a QMS.
4. **Stronger integration across analytical tasks.** The taxonomy finds that many studies optimize isolated tasks, with relatively few integrating descriptive, diagnostic, predictive and prescriptive analytics.
5. **Robust data acquisition and continuity.** Data quality and availability are the most frequently reported challenge cluster. Structured acquisition, labeling, validation, completeness and traceability remain necessary.
6. **Generalization and scalability.** The review identifies domain shifts across machines/materials and a need for retraining; robust cross-domain behavior is an ongoing issue.
7. **Production-feasible computation.** High-accuracy deep-learning, simulation and RL systems may be too slow or resource-intensive for strict cycle-time applications.
8. **Auditable DSF/QMS integration.** DSFs still need consistent roles, documentation, governance, corrective/preventive action and stakeholder-feedback mechanisms to fit QMS requirements.
9. **Economic impact measurement.** The authors note that relatively few studies translate model improvements into costs, savings or return on investment.
10. **PCB-specific agentic inspection evidence (project-level gap, not a paper claim).** This article’s manufacturing survey contains examples of anomaly detection, defect classification, quality prediction and agentic coordination, but it does not evaluate PCB inspection or a multi-agent system for PCB image analysis. A PCB study would therefore need to establish whether and how the general agentic-PO principles transfer to board-level defect inspection, using PCB-specific datasets, defined defect taxonomies and inspection-relevant evaluation.

## 10. Relevance to Our Project

**Project direction:** *A Multi-Agent Framework for Neural Network-Based Automated Anomaly Inspection in Printed Circuit Boards (PCBs).*

This paper is relevant primarily as a framework and agent-system reference, not as a PCB vision-model reference. It supports several design considerations without forcing a final agent architecture:

| Paper concept | Potential adoption in a PCB inspection study | What should not be assumed |
|---|---|---|
| PPI model | Relate physical inspection evidence (board images, capture metadata and, where available, inspection equipment signals) to process context (board/lot/station/inspection step and quality records) and information outputs (predictions, anomaly scores, locations and reports). | The article does not define a PCB image-capture schema or PCB data model. |
| Three agent roles | Consider whether distinct reasoning, orchestration and decision-support responsibilities are useful around the neural inspection model. | Do not claim the paper validates this exact multi-agent architecture for PCB inspection. |
| Knowledge-reasoning with FMEA/RAG/knowledge graphs | Explore linking anomaly results to defect terminology, inspection criteria, component/board context and quality documentation, with source-grounded explanations. | FMEA, RAG and knowledge graphs are discussed for manufacturing PO generally; no PCB-specific knowledge base is supplied. |
| Decision-making and tool execution | Keep image inference and any controlled follow-up actions behind explicit tools, constraints and human approval. | The paper does not authorize autonomous rejection or disposition of PCB products. |
| Orchestration and shared project state | Track inspection requests, model/version metadata, intermediate results, uncertainty and escalation to a human inspector. | There is no specified message protocol, state schema or orchestrator implementation in the article. |
| Data and model life cycle | Include data validation, dataset/version traceability, model validation, drift monitoring and controlled retraining as research concerns. | The article does not report an image-model training recipe or PCB performance baseline. |
| Governance and auditability | Preserve traceable inspection decisions, role responsibility, human override and quality criteria. | ISO/QMS alignment in APOF is proposed conceptually, not certified or empirically demonstrated. |

### What can be adopted

- Treat inspection as part of a quality workflow, not merely as a standalone classifier call.
- Maintain traceability between an input board/image, associated product or batch metadata, model version, prediction, confidence/uncertainty, reviewer decision and final inspection record.
- Separate analytical inference from orchestration and from any action that affects product disposition.
- Investigate whether knowledge-reasoning can connect model outputs with quality documentation and support a human inspector’s diagnosis.
- Plan for model lifecycle controls, drift monitoring, data validation and human correction rather than assuming a model remains reliable after deployment.
- Evaluate both model-level measures and operational measures. Detection metrics alone may not capture inspection time, false-rejection burden, missed-defect risk, review workload and traceability.

### What should be improved or avoided

- Do not transfer the article’s aggregate manufacturing accuracy values as expected PCB performance.
- Do not treat its weld, windshield, additive-manufacturing or semiconductor examples as PCB results.
- Do not assume LLM reasoning can replace a verified neural image model for pixel-level localization or defect recognition.
- Do not allow an LLM agent’s unsupported explanation to become the ground truth for a defect label; evidence should remain linked to the actual image/model output and reviewed quality records.
- Avoid premature multi-agent complexity. The paper itself warns of integration, real-time, scalability, hallucination, prompt-interpretation and trust risks. Any proposed agents should be justified by measurable benefits over a simpler controlled pipeline.
- Do not claim the proposed framework has been proven to improve PCB defect detection; evaluate its contribution separately from the underlying neural network.

### Possible evaluation questions for a PCB implementation

The article motivates, but does not answer, questions such as: Does orchestration improve inspection workflow completion or reduce manual coordination? Does grounding explanations in quality documents improve reviewer usefulness? Does traceable human override reduce unverified decisions? Does lifecycle monitoring detect changes in board appearance or capture conditions? What is the latency and compute cost added by agents compared with direct inference? These should be treated as project hypotheses requiring their own experimental design.

## 11. Overall Assessment

This article is a strong **conceptual and methodological reference for the agentic orchestration and quality-governance layer** of a manufacturing inspection project. Its systematic synthesis makes the case that model accuracy alone is insufficient for industrial use: reliable data, process context, model lifecycle management, interoperability, auditability and human oversight also matter. The three functional agent roles and the four-part APOF structure provide a useful starting point for analyzing how neural inspection could connect to broader quality workflows.

Its contribution to PCB anomaly inspection is indirect. It does not supply a PCB dataset, PCB defect taxonomy, neural architecture, training procedure or PCB-specific evaluation. Nor does it experimentally validate APOF. Therefore, cite it to justify the broader multi-agent manufacturing framework, traceability, knowledge integration, orchestration and human-governance concerns—not as evidence for the accuracy or effectiveness of a particular PCB defect detector. For the proposed MCA project, it is best categorized as an **agentic manufacturing / quality-management architecture reference**, complementary to PCB-specific computer-vision papers.

## Source Verification Notes

- The supplied PDF contains 28 PDF pages. The article's printed page numbers run from 1 through 24; the reference list occupies the remaining PDF pages (25–28). This review was rechecked against the title/bibliographic block (printed page 1), PPI model and conceptual background (printed pages 2–4), SMS protocol and selection flow (printed pages 5–7), DSF/ISO mapping and CRISP-DM/DMAIC comparison (printed pages 8–10), analytical taxonomy and performance/challenge synthesis (printed pages 11–13), AI-agent roles and limitations (printed pages 13–15), APOF architecture, attributes and conclusion (printed pages 15–18), Appendix Tables 7–8 (printed pages 19–24), and the references (PDF pages 25–28).
- Figures explicitly considered: Figure 1 (PPI model), Figure 2 (evolution of analytics and DSFs), Figure 3 (SMS protocol), Figure 4 (publication-selection flow), Figure 5 (CRISP-DM/DMAIC/PDCA comparison), Figure 6 (analytical-task taxonomy), Figure 7 (agent roles) and Figure 8 (APOF architecture).
- Important tables explicitly considered: Tables 1–6 and Appendix Tables 7–8.
- Where the paper does not report a hardware, training, PCB dataset or test-split detail, this review states that it is not reported or not applicable rather than inferring it.

## Reference

Bahr, L., Poßner, L., Wewerka, J., Bittencourt, J., Gröger, S., & Daub, R. (2026). Aligning quality management and data science with AI agents for process optimization in manufacturing: A survey. *Journal of Industrial Information Integration, 52*, 101129. https://doi.org/10.1016/j.jii.2026.101129
