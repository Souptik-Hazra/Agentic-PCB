# Literature Review: Anomaly Detection on Printed Circuit Boards using a β-Variational Autoencoder

> **Source:** T.S. Khodataeva and L.E. Karpov, *Trudy ISP RAN/Proc. ISP RAS*, Vol. 37, Issue 6, Part 4, 2025, pp. 61–72. DOI: [10.15514/ISPRAS-2025-37(6)-50](https://doi.org/10.15514/ISPRAS-2025-37(6)-50).  
> **Review basis:** The complete 12-page PDF supplied for this review, including the architecture diagram, dataset/results tables, t-SNE visualization, reconstruction examples, and conclusion.  
> **Language:** English. This review describes the English-language title and abstract and translates/paraphrases the paper's Russian-language body where necessary.

## 1. Paper Details

| Field | Details |
|---|---|
| Title | **Anomaly Detection on Printed Circuit Boards using a β-Variational Autoencoder** |
| Authors | T.S. Khodataeva (Tatiana Sergeevna Khodataeva) and L.E. Karpov (Leonid Evgenievich Karpov) |
| Publication year | 2025 |
| Journal | *Trudy ISP RAN / Proceedings of the Ivannikov Institute for System Programming of the Russian Academy of Sciences* |
| Volume / issue | Vol. 37, Issue 6, Part 4 |
| Pages | 61–72 |
| DOI | 10.15514/ISPRAS-2025-37(6)-50 |
| Affiliations | Mari State University; Ivannikov Institute for System Programming of the Russian Academy of Sciences; Lomonosov Moscow State University |
| Industrial collaboration | TECHNOTECH, a PCB manufacturer in Yoshkar-Ola, Russia |

### Research objective

The study investigates the applicability and limitations of a convolutional β-Variational Autoencoder (β-CVAE) for **one-class anomaly detection** on PCB conductive patterns. The model is trained using defect-free PCB images; anomalous regions are expected to differ from the learned normal-image distribution and produce higher reconstruction error. The principal research question is how intra-class variation and, especially, topology differences across PCB types affect anomaly-detection quality. The authors also examine alternative architectural choices, including an EfficientNet-B0 encoder, and the problem of excessive reconstruction.

## 2. Problem Statement

PCB conductive-pattern inspection is an important quality-control task in electronics manufacturing. Supervised optical-inspection models can perform well, but collecting representative examples of every possible defect is difficult because defects are relatively rare and varied in real production. Consequently, a model trained only on examples of known defect classes may not cover previously unseen or insufficiently represented defects.

The paper therefore considers one-class anomaly detection, in which training uses only defect-free (“normal”) samples. The learned normal distribution provides a reference: image regions that cannot be reconstructed faithfully are treated as potential anomalies. The authors identify two sources of variation that make this difficult:

1. **Intra-class variation:** differences in substrate texture, illumination, and trace density even among boards of the same type.
2. **Multi-domain variation:** substantial differences in topology between different PCB types. The paper treats each board type as effectively representing a separate domain.

The authors argue that anomaly-detection methods evaluated on relatively homogeneous data may not transfer directly to PCB inspection where topology differs substantially. The paper discusses reconstruction-based approaches (including VAE and GAN variants) and feature-similarity approaches such as PatchCore and PaDiM. It notes concerns around global context, interpretation of localized features, noise sensitivity, and computational/memory cost. It also discusses potential constraints of normalizing flows, contrastive learning, and domain adaptation in this application; these are presented as motivation and background, not as methods experimentally implemented in the paper.

The specific problem investigated is whether a compact convolutional β-CVAE can detect anomalies effectively when specialized to a single PCB type, and how much quality is lost when a single model is trained across heterogeneous board topologies.

## 3. Dataset

### 3.1 Source and composition

The dataset contains images of **four PCB types**, acquired using an industrial camera. The paper associates the camera/data source with reference [36], Khodataeva's 2024 work on automation of visual inspection of printed circuit boards. The authors also acknowledge collaboration with TECHNOTECH. The exact public URL or downloadable dataset repository is not reported.

The dataset contains 15,617 image patches in total: 14,765 normal samples and 852 anomalous samples.

| PCB type | Normal images | Anomalous images | Total images | Anomalies as % of type total |
|---|---:|---:|---:|---:|
| Board 1 | 2,160 | 148 | 2,308 | 6.41% |
| Board 2 | 749 | 160 | 909 | 17.60% |
| Board 3 | 3,392 | 328 | 3,720 | 8.82% |
| Board 4 | 8,464 | 216 | 8,680 | 2.49% |
| **Total** | **14,765** | **852** | **15,617** | **5.46%** |

*Counts are transcribed from Table 2 (PDF p. 6 / journal p. 66). Percentages are arithmetic calculations from the reported counts, not values reported by the authors.*

### 3.2 Classes and labels

The study reports two data categories: **Normal** and **Anomaly**. The experiment uses normal images to train the one-class model; anomalous images are used to assess detection. The paper does not provide a named taxonomy of defect categories, per-defect counts, or detailed defect labels. It does not state whether anomaly labels are subdivided by defect morphology.

### 3.3 Preprocessing

The reported preprocessing pipeline is:

1. Split source images into **overlapping 512 × 512 patches**.
2. Resize the patches to **256 × 256** pixels.
3. Apply **reflection augmentation only to the Normal class**.
4. Feed RGB images to the network, whose input shape is 256 × 256 × 3.

The exact overlap stride, number of augmented images, reflection axes/implementation, image normalization procedure, and any color-space transformation are not reported. The paper does not report separate counts after augmentation.

### 3.4 Data splits and validation protocol

The paper does **not** report the exact training, validation, and test split sizes or their proportions. It also does not explicitly explain the split unit (source PCB, source image, or extracted patch), whether patches from the same original image were kept within one partition, or how anomaly samples were separated for model selection and final evaluation. This is a material reproducibility limitation. The results should not be described as independent-test performance because the document does not identify a held-out independent test set or provide split-specific metrics.

## 4. Methodology

### 4.1 One-class β-CVAE workflow

The main method is a reconstruction-based one-class anomaly detector using a convolutional β-Variational Autoencoder (β-CVAE). The workflow described by the paper can be summarized as:

1. Collect PCB images and form patches.
2. Resize patches to 256 × 256 and apply reflections to normal samples only.
3. Train one β-CVAE using only defect-free samples. The experiments evaluate separate models for each PCB type and also a single model trained on the combined data of all four types.
4. Pass an input image through the probabilistic encoder to estimate latent-distribution parameters (mean μ and log-variance log σ²).
5. Sample a latent vector using the reparameterization trick.
6. Decode the latent vector to reconstruct the input image.
7. Use reconstruction differences/error as the anomaly signal. The paper illustrates difference maps in Figure 4.
8. Evaluate detection quality with ROC-AUC, Precision@k, and F1-score; visualize latent-space structure with t-SNE.

The paper describes the normal-only training principle. The exact formula used to convert a pixel-level reconstruction difference map into a single image-level anomaly score, the score aggregation rule, the operating threshold, and the selection procedure for k in Precision@k are not reported.

### 4.2 β-CVAE architecture

The model contains three main elements:

- **Encoder** \(q_\phi(z|x)\): maps an input image to the mean \(\mu\) and log-variance \(\log\sigma^2\) of a latent distribution.
- **Reparameterization/sampling layer:** computes \(z = \mu + \sigma \odot \epsilon\), where \(\epsilon \sim \mathcal{N}(0,I)\). This allows gradients to pass through sampling during training.
- **Decoder** \(p_\theta(x|z)\): reconstructs the input image from the sampled latent vector.

The input resolution is **256 × 256 × 3** and the latent dimension is **256**. The encoder has four convolutional downsampling blocks; each uses a 4 × 4 Conv2D kernel with stride 2, BatchNormalization, and LeakyReLU with α = 0.2. The feature map reaches 16 × 16 × 256, is flattened, and is passed to separate dense layers that produce μ and log σ².

The decoder starts with a Dense layer of 65,536 outputs, reshapes to 16 × 16 × 256, and uses four Conv2DTranspose blocks with 4 × 4 kernels and stride 2. The final transposed convolution uses Sigmoid activation and stride 1 to produce a 256 × 256 × 3 image.

| Component | Layer / operation | Kernel and stride | Output shape |
|---|---|---|---|
| Encoder | Input | — | 256 × 256 × 3 |
| Encoder | Conv2D + BatchNorm + LeakyReLU | 4 × 4, stride 2 | 128 × 128 × 32 |
| Encoder | Conv2D + BatchNorm + LeakyReLU | 4 × 4, stride 2 | 64 × 64 × 64 |
| Encoder | Conv2D + BatchNorm + LeakyReLU | 4 × 4, stride 2 | 32 × 32 × 128 |
| Encoder | Conv2D + BatchNorm + LeakyReLU | 4 × 4, stride 2 | 16 × 16 × 256 |
| Encoder | Flatten | — | 65,536 |
| Encoder | Separate Dense outputs for μ and log σ² | — | latent dimension 256 each |
| Sampling | Reparameterization | — | 256 |
| Decoder | Dense | — | 65,536 |
| Decoder | Reshape | — | 16 × 16 × 256 |
| Decoder | Conv2DTranspose + BatchNorm + LeakyReLU | 4 × 4, stride 2 | 32 × 32 × 128 |
| Decoder | Conv2DTranspose + BatchNorm + LeakyReLU | 4 × 4, stride 2 | 64 × 64 × 64 |
| Decoder | Conv2DTranspose + BatchNorm + LeakyReLU | 4 × 4, stride 2 | 128 × 128 × 32 |
| Decoder | Conv2DTranspose + BatchNorm + LeakyReLU | 4 × 4, stride 2 | 256 × 256 × 32 |
| Decoder | Conv2DTranspose + Sigmoid | 4 × 4, stride 1 | 256 × 256 × 3 |

**Regularization:** BatchNormalization is used in the convolutional blocks. L2 regularization with λ = 1 × 10⁻⁴ is applied to convolution-kernel weights.

*Architecture details are from Table 1 and Figure 2 (PDF p. 5 / journal p. 65). The paper has a minor notation inconsistency in the prose/diagram for the decoder conditional distribution; the method is otherwise described as decoding x from z.*

### 4.3 Objective function and β parameter

The model maximizes the β-weighted Evidence Lower Bound (ELBO):

\[
\mathcal{L}(\theta,\phi;x) = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - \beta D_{KL}(q_\phi(z|x)\parallel p(z)).
\]

The reconstruction term (the paper gives MSE as an example) encourages accurate reconstruction. The KL-divergence term regularizes the approximate posterior toward the prior \(p(z)=\mathcal{N}(0,I)\). The hyperparameter β balances reconstruction and latent-space regularization:

- β = 1 corresponds to the standard VAE.
- β > 1 increases regularization and can encourage a more compact/disentangled latent representation, but may reduce reconstruction quality.
- β < 1 prioritizes reconstruction fidelity, but may increase the risk of fitting noise and anomalies.

The authors selected β experimentally for each board type. The reported selected values are 0.3 for Boards 1 and 3, and 0.5 for Boards 2 and 4.

### 4.4 Training procedure

The paper reports that the model was trained for **150 epochs**. It gives approximate training time of **5 minutes** for the specialized β-CVAE. However, the batch size, optimizer, learning rate, learning-rate schedule, weight initialization, number of steps per epoch, early-stopping policy, checkpoint-selection procedure, and random-seed settings are not reported. The paper does not state whether all four board-specific models used identical training settings other than β or how the best epoch/checkpoint was selected.

### 4.5 Architectural experiments beyond the baseline

The authors examined a modified β-CVAE whose encoder was replaced by a pretrained **EfficientNet-B0** encoder, while retaining a decoder consisting of five sequential convolutional blocks. They report the following outcomes:

- With the EfficientNet-B0 encoder fully frozen, the model could not adapt its features to PCB images and did not learn an adequate reconstruction.
- Progressive unfreezing (10%, 20%, 30%, and onward, according to training epoch) did not produce a sufficiently contrasted reconstruction-error map for anomaly detection.
- Adding skip connections between encoder and decoder substantially improved reconstruction, but also allowed the model to reproduce defect regions too accurately. This reduced the reconstruction-error signal used for anomaly detection.

No numerical ROC-AUC/F1/Precision@k values are provided for these EfficientNet-B0 variants. The paper presents this as qualitative/experimental architectural analysis rather than a fully tabulated quantitative benchmark.

### 4.6 Annotation process

The dataset distinguishes normal and anomalous samples, but the paper does not describe who annotated the anomalies, the annotation tool, labeling guidelines, inter-annotator agreement, pixel-level mask creation, or quality-control procedure. Although Figure 4 presents localized difference maps, the paper does not establish that those maps were evaluated against manually annotated pixel-level ground-truth masks.

## 5. Experimental Setup and Evaluation

### 5.1 Hardware and software

| Item | Reported configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 |
| Deep-learning framework | TensorFlow / Keras |
| Input image | 256 × 256 × 3 |
| Training duration | 150 epochs (reported qualitative-results description) |
| Specialized β-CVAE training time | Approximately 5 minutes |
| PatchCore training time | More than 28 hours for 2,160 images |

CPU, RAM, operating system, TensorFlow/Keras versions, CUDA/cuDNN versions, batch size, and timing methodology are not reported.

### 5.2 Evaluation metrics

- **ROC-AUC:** evaluates the model's ability to rank normal and anomalous samples across decision thresholds.
- **Precision@k:** measures precision among the k highest-scored anomaly predictions; the authors highlight its operational relevance to an inspector reviewing the most suspicious items.
- **F1-score:** summarizes the balance between precision and recall.
- **t-SNE:** used to visualize latent-space structure. It is a visualization technique, not a quantitative detection metric.

### 5.3 Board-specific results

Table 3 reports the following results for separately trained board-specific models:

| PCB type | Selected β | ROC-AUC | Precision@k | F1-score |
|---|---:|---:|---:|---:|
| Board 1 | 0.3 | 0.9271 | 0.5135 | 0.8043 |
| Board 2 | 0.5 | 0.9516 | 0.8375 | 0.8776 |
| Board 3 | 0.3 | 0.9460 | 0.8628 | 0.9314 |
| Board 4 | 0.5 | 0.9800 | 0.9800 | 0.9800 |

Board 4 has the highest reported value for all three metrics. Board 1 has a notably lower Precision@k (0.5135) than the other boards despite a ROC-AUC of 0.9271. The authors characterize the overall board-specific results as high-quality detection.

### 5.4 Combined four-board experiment

A single model trained on the combined data from all four board types yielded:

| Training configuration | ROC-AUC | Precision@k | F1-score |
|---|---:|---:|---:|
| One model for all four PCB types | 0.6891 | 0.0833 | Not reported |

The combined model's F1-score is not reported. The drop in ROC-AUC and Precision@k is the main evidence used by the authors to argue that topology heterogeneity substantially harms a single shared β-CVAE.

### 5.5 PatchCore comparison

The paper reports that PatchCore achieved approximately **ROC-AUC = 0.949**, similar to the baseline β-CVAE, but took **more than 28 hours** to train on 2,160 images. The specialized β-CVAE is reported to train in approximately **5 minutes**. The paper does not provide a complete controlled comparison table, detailed PatchCore configuration, hardware-by-method breakdown, or comparable memory/latency measurements. Accordingly, this should be read as the authors' reported comparison, not as a fully reproducible benchmark under a documented identical protocol.

### 5.6 Visual evidence

- **Figure 2 (PDF p. 5):** illustrates the probabilistic encoder, μ and σ outputs, latent sampling, and decoder reconstruction.
- **Figure 3 (PDF p. 7):** shows the t-SNE projection for Board 4. Normal points (green) form a dense central distribution, while anomaly points (red) appear in separated peripheral clusters. This supports the authors' interpretation that the chosen β produces a more separable latent representation for that board type. t-SNE is qualitative evidence and does not independently prove generalization.
- **Figure 4 (PDF p. 8):** shows examples for Boards 1–4 arranged as original image, reconstruction, difference map, and a visualization overlay. The examples illustrate that defects can create localized reconstruction differences. The figure is illustrative rather than a quantified pixel-localization evaluation.

### 5.7 Training, validation, and independent test distinction

The paper gives aggregate metrics per board type and a combined-data result, but it does not identify the metrics as training, validation, or independent test results. It does not report split sizes, split protocol, or separate validation/test tables. Therefore, **the reported figures cannot safely be labeled as independent test-set metrics**. This uncertainty should be retained when comparing the paper against studies that clearly report held-out test data.

## 6. Findings and Conclusions

The authors reach five main findings:

1. **Specialization by PCB topology is important.** Board-specific β-CVAE models obtain ROC-AUC values from 0.9271 to 0.9800, while one model trained across all four board types falls to ROC-AUC 0.6891 and Precision@k 0.0833.
2. **The β parameter matters.** Different PCB types use different experimentally selected values (0.3 or 0.5). For Board 4, the t-SNE figure shows anomaly points separated from the dense normal-data cloud.
3. **A compact architecture can be practically effective.** The authors report approximately five minutes of training for the specialized β-CVAE and regard its quality, speed, and interpretability as favorable for industrial use.
4. **More reconstruction capacity is not automatically better for anomaly detection.** The EfficientNet-B0 experiments, especially with skip connections, show that improved reconstruction can also reconstruct anomalies and suppress the error signal needed for detection.
5. **Future work is still needed.** The authors propose attention mechanisms to ignore anomalies during reconstruction, alternative architectures including transformers, and adaptive latent-space regularization.

The authors conclude that a model should be adapted to the topology of the PCB being inspected, and that the capacity of the encoder-decoder should be balanced so that normal regions reconstruct well while anomalous regions remain distinguishable.

## 7. Advantages

The paper directly addresses a practical weakness of supervised PCB inspection: the difficulty of collecting representative labeled examples for rare and diverse defects. Its one-class setup needs defect-free images for training and therefore offers a plausible route to detecting anomalies that were not explicitly represented as training classes. The study's most valuable contribution is its controlled comparison between board-specific and combined-board training, which makes topology heterogeneity an explicit experimental variable rather than treating all PCB images as a single homogeneous category. The convolutional β-CVAE is described in enough detail to understand and reproduce its main layer structure, latent dimension, regularization, and selected β values. It also provides multiple complementary forms of evidence: ROC-AUC, Precision@k, F1-score, t-SNE visualization, and reconstruction/difference-map examples. Finally, the reported approximately five-minute training time and the qualitative interpretability of reconstruction maps make the approach relevant to industrial inspection settings where model deployment and operator review matter alongside detection quality.

## 8. Disadvantages and Limitations

**Author-acknowledged limitations:** The principal limitation is sensitivity to heterogeneous PCB topologies: the combined four-board model performs substantially worse than board-specific models. The authors also identify the excessive-reconstruction problem in more powerful pretrained encoder/decoder arrangements: when the model reconstructs defects too accurately, the reconstruction-error mechanism becomes ineffective. They state that attention mechanisms, transformer alternatives, and adaptive latent regularization remain future research directions.

**Critical observations from this review:** The evaluation protocol is insufficiently documented for a strong reproducibility or generalization claim. Exact training/validation/test partitions, split methodology, data leakage controls for overlapping patches, random seeds, and split-specific results are absent. The paper does not provide the optimizer, learning rate, batch size, threshold selection, anomaly-score aggregation, or the definition of k used by Precision@k. It reports only binary normal/anomaly categories without defect taxonomy or annotation methodology, and does not report pixel-level localization metrics even though difference maps are shown. The dataset is industrially sourced but its public availability and exact acquisition details are not established in the paper; the four types may not represent the range of PCB designs, factories, cameras, illumination conditions, and production lines encountered elsewhere. The combined-data experiment reports no F1-score, and the EfficientNet-B0 variants lack numerical performance tables. The PatchCore comparison lacks enough experimental detail to establish strict apples-to-apples comparability. The reported five-minute training time is useful but does not specify whether preprocessing, data loading, validation, or model-selection time is included. Finally, the paper does not evaluate model calibration, false-reject/false-accept costs, throughput at production line speed, robustness to camera/lighting shifts, or performance on previously unseen PCB types.

## 9. Research Gaps

The following gaps are supported by limitations, omissions, or future-work statements in the paper. They are potential directions, not claims that the authors already solved them.

1. **Handling topology heterogeneity without independent model proliferation.** The combined model's low ROC-AUC (0.6891) exposes the need for methods that can accommodate multiple PCB domains while retaining sensitivity to local defects. This could involve domain-aware routing, topology-conditioned models, or controlled model specialization; these are possible research directions rather than methods tested in this study.
2. **Reliable inspection of unseen board types.** The study compares four known board types but does not report evaluation on an entirely unseen PCB topology. Open-set or transfer-to-new-board evaluation remains unaddressed.
3. **Reducing excessive reconstruction of defects.** The EfficientNet-B0/skip-connection experiments show that stronger reconstruction may erase anomaly evidence. The paper itself proposes attention mechanisms that suppress anomalous regions during reconstruction and adaptive latent-space regularization.
4. **More complete anomaly localization evaluation.** Difference maps are presented, but pixel-level ground-truth masks, localization metrics (for example, pixel-level AUROC or overlap metrics), and localization protocol are not reported.
5. **Transparent and leakage-resistant evaluation.** Because the data are split into overlapping patches but the split protocol is unspecified, future work should document grouping by original board/image and ensure related patches do not leak across train and test partitions.
6. **Defect-category and severity analysis.** The paper reports only aggregate anomaly counts. It does not establish performance for different defect mechanisms, sizes, severities, or visually subtle defects.
7. **Robustness under production shifts.** Cross-camera, illumination, focus, substrate, manufacturing-batch, and line-speed robustness are not evaluated.
8. **Standardized computational comparison.** More complete comparisons should report hardware, preprocessing, training and inference time, memory use, throughput, and identical evaluation partitions for β-CVAE, PatchCore, and other relevant methods.
9. **Decision support and human-in-the-loop inspection.** Precision@k is motivated by the inspector's review workload, but the paper does not evaluate operator interaction, explanation usefulness, review time, or feedback-driven model updates.

## 10. Relevance to Our Project: Multi-Agent Framework for Neural Network-Based Automated Anomaly Inspection in PCBs

The paper is relevant as a technical reference for the anomaly-detection component of a broader multi-agent PCB inspection system. It does **not** propose a multi-agent architecture; therefore, the following points are implications for our project rather than claims made by Khodataeva and Karpov.

### What can be adopted

- **Normal-only learning as one inspection capability:** A β-CVAE-style reconstruction model can serve as an unsupervised/one-class detector when labeled defect samples are scarce. This can complement supervised defect classifiers rather than necessarily replace them.
- **Topology-aware specialization:** The strong gap between per-board models and the combined model suggests that a system should identify or estimate board type/topology before selecting an inspection model, or otherwise make the detector topology-aware.
- **Reconstruction-difference evidence:** Original images, reconstructions, and difference maps can be retained as evidence for downstream inspection/reporting components. Figure 4 demonstrates the kind of visual artifact that may help explain why a region was flagged.
- **β tuning as an explicit model-selection variable:** The selected β differs across board types (0.3 and 0.5), so β should be treated as a tunable hyperparameter rather than fixed without validation.
- **Balanced model capacity:** The EfficientNet-B0 and skip-connection findings caution against maximizing reconstruction fidelity without checking whether defect evidence is being reconstructed away.
- **Operational ranking:** Precision@k is relevant where an inspector can review only a limited number of flagged regions. The project should define the review budget k in operational terms.

### What should be improved or independently validated

- **A clearer domain/model-selection strategy:** Rather than assuming one universal model will work, evaluate board identification, topology grouping, conditional detection, and specialist-model routing. These alternatives should be compared empirically; the paper only demonstrates the failure of its tested combined β-CVAE.
- **Independent data protocol:** Define train, validation, and untouched test partitions before model development. Group patches by their source board/image to prevent overlap-related leakage. Include a cross-board or unseen-topology test if generalization is a project objective.
- **Localization measurement:** Annotate a representative subset with defect masks and evaluate localization quality in addition to image-level ROC-AUC/F1/Precision@k.
- **Defect taxonomy and severity:** Report per-defect and per-severity performance wherever annotations permit. Aggregate anomaly metrics alone may conceal failure on small or rare defects.
- **Production robustness:** Test changes in illumination, camera, focus, board batch, and acquisition setup, and report inference latency/throughput and memory consumption.
- **Transparent scoring:** Document pixel residual computation, map-to-image score aggregation, threshold selection, calibration, and k. Preserve these outputs so other components can audit the detector's decision.

### Possible role within a multi-agent system (not specified by the paper)

The reported findings suggest a modular role for this approach: a board/context assessment component could determine the relevant topology or specialist model; a one-class anomaly-detection component could generate anomaly scores and reconstruction maps; and a validation/explanation component could compare these signals with other inspection evidence before producing an operator-facing report. This is only one possible allocation of responsibilities. The final architecture should remain open until experiments establish which agents, model boundaries, and coordination mechanisms provide measurable benefit.

### What should not be assumed from this paper

The paper does not validate a multi-agent system, agent collaboration, tool use, reasoning/planning, multi-model consensus, or autonomous defect disposition. It also does not demonstrate that β-CVAE alone can replace supervised detection, that the four board types cover industrial diversity, or that its reported metrics are independent-test results. These claims require separate evidence in our project.

## 11. Overall Assessment

This paper is a useful and directly relevant reference for one-class PCB anomaly detection, especially for understanding how board topology heterogeneity affects reconstruction-based models. Its strongest contribution is empirical: it reports high board-specific β-CVAE scores and a substantial performance drop when the four PCB types are combined. It also offers a practical warning that stronger encoders and skip connections can improve reconstruction while weakening anomaly detection, and it reports a favorable training-time comparison against PatchCore.

Its main weakness as a benchmark reference is incomplete experimental reporting. The missing train/validation/test protocol, training hyperparameters, anomaly-score definition, annotation details, and full baseline comparison limit reproducibility and make the reported scores difficult to compare rigorously with other work. The absence of pixel-level localization metrics also means the visual difference maps should not be interpreted as quantitatively validated segmentation performance.

**Overall judgment:** The paper should be included in the literature survey as a focused study of β-CVAE-based one-class PCB anomaly detection and topology-dependent specialization. It is particularly valuable for motivating domain-aware inspection and careful control of reconstruction capacity. It should not be treated as evidence for a multi-agent architecture or as a definitive cross-dataset benchmark. Our project can build on its findings while strengthening evaluation design, topology handling, localization validation, and production robustness.

---

## Source Verification Notes

- **Pages 1–2:** bilingual title, author information, bibliographic details, English abstract, acknowledgements.
- **Pages 2–4:** industrial motivation, supervised-inspection data challenge, one-class anomaly-detection context, heterogeneity definition, objective and contribution.
- **Pages 4–6:** β-CVAE components, reparameterization, Figure 2, Table 1 architecture, ELBO objective, β behavior, metrics, hardware/software, preprocessing, and Table 2 dataset counts.
- **Pages 7–8:** 150-epoch statement, Table 3 board-specific results, Figure 3 t-SNE visualization, combined-dataset result, Figure 4 reconstruction examples, EfficientNet-B0 and skip-connection experiments.
- **Page 9:** PatchCore comparison, approximate training times, conclusion, principal findings, and future-work directions.
- **Pages 10–11:** references, including the cited data-source-related publication [36] and EfficientAd reference [37].
- **Page 12:** continuation/closing page; no additional experimental results.

### Reporting cautions

- The paper is primarily written in Russian; the article title and abstract are also provided in English. This Markdown review is entirely in English.
- The article's page 64 text gives input shape as 256 × 256 × 3 and includes an apparent stray “mm” after the dimensions. This review interprets it as a pixel tensor shape, consistent with Table 1 and the experiment description.
- The paper does not report a train/validation/test split, so no such split or independent-test claim has been inferred.
- Table 3 metrics are reported exactly as printed. The combined-data result has no reported F1-score.
- The PatchCore figure is reported as approximately 0.949 ROC-AUC and more than 28 hours for 2,160 images; additional benchmarking details are not supplied.
