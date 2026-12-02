# Literature Review: Image-Based Detection of Modifications in Assembled PCBs with Deep Convolutional Autoencoders

## 1. Paper details

| Field | Details |
|---|---|
| Title | Image-Based Detection of Modifications in Assembled PCBs with Deep Convolutional Autoencoders |
| Authors | Diulhio Candido de Oliveira, Bogdan Tomoyuki Nassu and Marco Aurelio Wehrmeister |
| Publication | *Sensors* |
| Year | 2023 |
| Volume / article | 23:1353 |
| Publication date | 25 January 2023 |
| DOI | [10.3390/s23031353](https://doi.org/10.3390/s23031353) |
| Research area | One-class visual anomaly detection and segmentation for assembled PCBs |
| Main method | Patch-wise convolutional autoencoders with perceptual reconstruction loss and VGG19-based anomaly maps |
| Code and dataset | https://github.com/Diulhio/pcb_anomaly/ |

> **Scope note:** This review summarizes the methods, experiments, reported results and discussion in the paper. Critical observations are identified separately from limitations or future directions explicitly stated by the authors. The paper is not a multi-agent study.

## 2. Abstract-level overview and research objective

The paper investigates image-based detection and segmentation of visible modifications in photographs of assembled printed circuit boards. The motivating application is inspection of gas-pump controller PCBs, where unauthorized additions, removals or replacements of components may be difficult to recognize by unaided visual inspection.

The authors formulate the task as **one-class anomaly detection**. A convolutional autoencoder (CAE) is trained using only images of an unmodified board. At inspection time, the model reconstructs the input image, and differences between the inspected image and its reconstruction are used to locate potential modifications.

The main technical contributions investigated are:

1. A reconstruction objective that combines pixel-wise mean squared error (MSE) and VGG19-based perceptual/content loss.
2. A perceptual anomaly-map function that compares VGG19 feature activations of the inspected image and its reconstruction.
3. Patch-wise processing with a separate CAE for each PCB region, intended to preserve fine component details.

The intended output is a spatial anomaly segmentation rather than only a board-level normal/anomalous decision.

## 3. Problem addressed

### 3.1 Inspection problem

The paper addresses visible modifications in **assembled PCBs**. Examples shown include added integrated-circuit (IC) chips and jumper wires. The motivating scenario concerns gas pumps, where unauthorized modifications to a controller PCB may affect the displayed fuel volume.

Visual inspection is challenging because assembled boards contain many small, visually similar components, and photographs may be captured with variation in camera position, perspective and illumination.

### 3.2 Motivation for one-class learning

The authors identify the difficulty of collecting a representative labelled dataset of anomalies:

- Normal board images can be captured under different camera angles and illumination conditions.
- Anomalies may be rare and expensive to reproduce.
- The possible forms of modification are difficult to enumerate in advance.
- A supervised method requires representative examples of anomalous as well as normal boards.

The paper also discusses limitations of component-detection approaches: a detector trained on known components may not recognize an unknown component added to the board and requires labelled training examples.

### 3.3 Problem formulation

The selected approach learns the appearance of normal board regions. At inference, the model reconstructs an inspected patch and uses differences between input and reconstruction to identify suspicious structures. The work aims to tolerate some residual registration errors, perspective variation, shadows, reflections, noise and illumination changes better than direct pixel subtraction.

The scope is visual: the method does not claim to detect modifications that leave no visible evidence or changes hidden beneath components.

## 4. Dataset and image preparation

### 4.1 MPI-PCB dataset

The authors introduce the **Multi-Perspective and Illumination PCB (MPI-PCB)** dataset, which is the principal benchmark in the paper.

| Attribute | Details reported |
|---|---|
| Dataset name | Multi-Perspective and Illumination PCB (MPI-PCB) |
| Board type | One assembled gas-pump controller PCB |
| Normal images | 1,742 |
| Modified images | 55 |
| Total images | 1,797 |
| Image resolution | 4096 × 2816 pixels |
| Camera | Canon EOS 1100D |
| Lens | 18–55 mm |
| Capture conditions | Generally overhead, without strict camera-position or illumination requirements |
| Anomaly labels | Semantic segmentation masks for modified samples |
| Training use | Normal images only |
| Modified-image use | Testing only |
| Code and dataset | https://github.com/Diulhio/pcb_anomaly/ |

The 55 modified images were created by manually introducing modifications intended to represent situations encountered in actual frauds. Examples include inserted IC chips and jumper wires. The paper does not provide class-wise counts for every modification type; the number of examples per anomaly category therefore cannot be established from the article.

The dataset contains photographs of one PCB design, not 1,797 independent PCB designs. This distinction matters when interpreting generalization: the main experiment evaluates changes in photographs and visible modifications on a single board design rather than transfer across unrelated PCB layouts.

### 4.2 MPI-PCB data split

The 1,742 normal images are randomly divided into training and validation sets. The modified samples are reserved for testing.

| Split | Normal images | Modified images | Total images | Purpose |
|---|---:|---:|---:|---|
| Training | 1,518 | 0 | 1,518 | Train the one-class CAEs |
| Validation | 169 | 0 | 169 | Normal-image validation split |
| Test | 55 | 55 | 110 | Evaluate normal and modified samples |
| **Total** | **1,742** | **55** | **1,797** | |

The authors explicitly state that modified samples are not used for training. A separate anomalous validation set is not reported. The paper also does not describe a detailed validation-based model-selection procedure.

The test analysis considers six board regions containing modifications: `grid2_2`, `grid2_3`, `grid3_1`, `grid3_2`, `grid4_1` and `grid4_3`. For each region, the authors evaluate 55 samples with and 55 without a modification in that region, producing 110 region-level test samples.

### 4.3 Image registration

The authors use image registration to align photographs taken from differing camera positions to a reference view. The described registration procedure uses:

- Scale-Invariant Feature Transform (SIFT) features.
- Random Sample Consensus (RANSAC).

The paper notes that registration is imperfect. The procedure mainly compensates for planar distortion and does not fully model the three-dimensional shape of taller components. Residual perspective and component-position differences may therefore remain.

The MPI-PCB images are supplied after the registration procedure. The paper does not report a separate raw-image split before registration or a quantitative registration-error measure.

### 4.4 Patch extraction and resizing

Rather than resize the full board image directly, the authors divide the registered image into patches to preserve small component details.

| Processing stage | Dimensions |
|---|---:|
| Registered board image | 4096 × 2816 |
| Extracted patch | 1024 × 1024 |
| CAE input/output | 256 × 256 × 3 |
| Regions in illustrated board layout | 12 |

The board is illustrated as four columns and three rows, resulting in 12 patch regions. Some regions overlap because the image height is not divisible by 1024; this is shown in Figure 5 (page 6). Each patch is resized to 256 × 256 before it is passed to a CAE.

For MPI-PCB augmentation, the patch extraction position is randomly offset by between 0 and 80 pixels to simulate variation associated with image registration.

The paper does not report additional MPI-PCB colour normalization, histogram equalization or denoising steps.

### 4.5 MVTec-AD dataset

The authors additionally evaluate the method on the general-purpose **MVTec Anomaly Detection (MVTec-AD)** dataset. The paper describes it as containing 5,354 images, 15 object types and 70 anomaly types. Categories are grouped into:

- **Objects:** anomalies involving addition, removal or modification of parts or components.
- **Textures:** anomalies involving changes to a surface's usual texture pattern.

The split reported in the paper is:

| Split | Images |
|---|---:|
| Training | 3,266 |
| Validation | 363 |
| Testing | 1,725 |
| **Total** | **5,354** |

For MVTec-AD training augmentation, the authors apply random variations in rotation, shear, saturation, contrast, brightness and scale.

## 5. Models and technical methodology

### 5.1 Overall pipeline

The paper's inspection workflow can be summarized as:

1. Capture a photograph of the assembled PCB.
2. Register the image to a reference view using SIFT and RANSAC.
3. Divide the registered image into board regions.
4. Resize each region to 256 × 256 pixels.
5. Process each region with its own CAE trained only on normal images from that region.
6. Reconstruct the inspected patch.
7. Extract VGG19 feature activations from the inspected patch and its reconstruction.
8. Compare the feature activations to form an anomaly map.
9. Resize and normalize the anomaly map.
10. Apply a threshold to obtain a binary anomaly segmentation.

Figure 2 (page 3) illustrates the reconstruction concept; Figure 5 (page 6) shows the patch layout; Figure 6 (page 8) shows the loss calculation; and Figure 7 (page 9) compares pixel-wise differences with the proposed perceptual anomaly map.

### 5.2 Patch-wise CAE arrangement

The complete image is not processed by a single model. Instead, the authors train one CAE for each board patch region. For the illustrated 4-by-3 layout, this corresponds to 12 separate CAEs. This allows each model to learn the normal appearance of a particular PCB region.

The patch-wise approach is intended to retain local component details that could be lost if the full high-resolution board were aggressively downscaled.

### 5.3 Convolutional autoencoder architecture

The CAE consists of a convolutional encoder and a transposed-convolution decoder. The encoder compresses a 256 × 256 RGB image patch into a 500-dimensional latent representation; the decoder reconstructs the image from this representation.

#### 5.3.1 Encoder

| Layer | Operation | Output feature-map shape |
|---|---|---:|
| Input | RGB patch | 256 × 256 × 3 |
| 1 | Conv, 32 filters + BN + LeakyReLU | 128 × 128 × 32 |
| 2 | Conv, 64 filters + BN + LeakyReLU | 64 × 64 × 64 |
| 3 | Conv, 128 filters + BN + LeakyReLU | 32 × 32 × 128 |
| 4 | Conv, 128 filters + BN + LeakyReLU | 16 × 16 × 128 |
| 5 | Conv, 256 filters + BN + LeakyReLU | 8 × 8 × 256 |
| 6 | Conv, 256 filters + BN + LeakyReLU | 4 × 4 × 256 |
| 7 | Conv, 256 filters + BN + LeakyReLU | 2 × 2 × 256 |
| 8 | Fully connected, 1,024 nodes + BN + LeakyReLU | 1,024 |
| 9 | Fully connected, 500 nodes + LeakyReLU | **500-dimensional latent vector** |

#### 5.3.2 Decoder

| Layer | Operation | Output feature-map shape |
|---|---|---:|
| 1 | Fully connected, 1,024 nodes + BN + LeakyReLU | 1,024 |
| 2 | Transposed Conv, 256 filters + BN + LeakyReLU | 4 × 4 × 256 |
| 3 | Transposed Conv, 256 filters + BN + LeakyReLU | 8 × 8 × 256 |
| 4 | Transposed Conv, 128 filters + BN + LeakyReLU | 16 × 16 × 128 |
| 5 | Transposed Conv, 128 filters + BN + LeakyReLU | 32 × 32 × 128 |
| 6 | Transposed Conv, 64 filters + BN + LeakyReLU | 64 × 64 × 64 |
| 7 | Transposed Conv, 32 filters + BN + LeakyReLU | 128 × 128 × 32 |
| 8 | Transposed Conv, 3 filters + Sigmoid | 256 × 256 × 3 |

#### 5.3.3 Architectural configuration

The architecture table and accompanying text specify:

- Convolution and transposed-convolution kernel size: 5 × 5.
- Stride: 2 for the convolutional and transposed-convolutional layers.
- Batch normalization after convolutional layers.
- LeakyReLU negative slope: 0.2.
- Latent representation: 500 values.
- Final decoder activation: Sigmoid.

The paper does not report total trainable parameter count, layer-wise parameter counts or a detailed memory/latency profile for the CAE.

### 5.4 Denoising strategy

The CAE is trained as a denoising autoencoder. Rectangular regions of the input image are randomly masked. The model is asked to reconstruct the original, uncorrupted image, and the reconstruction loss is computed against that original image rather than against the masked input.

The authors explain that this encourages the model to use context around the masked region and discourages simple memorization. They relate the input corruption to the Cutout strategy.

The paper does not specify the exact distribution of mask sizes, the number of masks per image or the masking probability.

### 5.5 Reconstruction loss: MSE and perceptual/content loss

The authors argue that pixel-wise MSE alone can lead to blurred outputs and does not adequately represent relationships between neighbouring pixels and larger image structures. They combine MSE with a perceptual/content loss based on feature activations from an ImageNet-pretrained VGG19 network.

#### 5.5.1 VGG19 content loss

Let `phi_j(x)` denote the activation tensor at VGG19 layer `j` for image `x`. The content loss compares activations of the reconstructed image and the reference image.

The paper uses VGG19 layers 5, 8, 13 and 15, selected empirically. The feature differences from these layers are summed.

#### 5.5.2 Combined objective

The reconstruction loss is expressed as:

[
L_{mathrm{rec}} = lambda_1 L_{mathrm{MSE}} + lambda_2 L_{mathrm{feat}}
]

where (L_{mathrm{MSE}}) is pixel-wise mean squared error, (L_{mathrm{feat}}) is VGG19-based perceptual/content loss, and (lambda_1) and (lambda_2) control their contributions.

The empirically selected weights for the main experiments are:

| Loss component | Weight |
|---|---:|
| MSE, (lambda_1) | 0.01 |
| Perceptual/content loss, (lambda_2) | 1 |

The authors explain that content loss helps reconstruct larger structures and edges but is less effective at reproducing details and textures. MSE is retained to help preserve pixel-level details.

### 5.6 Perceptual anomaly-map generation

#### 5.6.1 Motivation

A direct pixel-wise absolute difference between the input and its reconstruction may respond strongly to alignment errors, shadows, reflections, illumination changes and noise. These can produce widespread false-positive responses in normal regions.

Figure 7 (page 9) compares pixel-wise absolute difference with the proposed perceptual difference. In the example, the pixel-wise difference is distributed across several regions, while the perceptual map makes the modified region more prominent.

#### 5.6.2 VGG19 feature comparison

The authors extract VGG19 activations from the inspected patch and its CAE reconstruction, then sum absolute activation differences across channels to create a spatial anomaly map.

They report that the **12th VGG19 layer** gave the best results in initial experiments on a small dataset. This layer has 512 feature maps of size 28 × 28.

This anomaly-map layer is different from the VGG19 layers used in the training content loss (layers 5, 8, 13 and 15).

#### 5.6.3 Final segmentation

The anomaly map is processed by:

1. Resizing it to the input patch dimensions using bilinear interpolation.
2. Applying min–max normalization.
3. Binarizing the normalized map using a threshold (T).

The paper states that min–max normalization is computed over the entire test set, which must include images with modifications so that the anomaly-response range can be measured. The threshold is varied to evaluate different operating points and produce ROC curves.

**Evaluation detail:** this normalization uses information from the complete test set, including modified samples. It is therefore test-set-dependent calibration rather than a strictly independent per-image normalization. The paper does not describe a separate calibration protocol that avoids access to anomalous test samples.

## 6. Training and experimental setup

### 6.1 Software and hardware

| Item | Configuration reported |
|---|---|
| Programming language | Python |
| Deep-learning framework | TensorFlow |
| Image-processing library | OpenCV |
| Execution platform | Google Colab |
| GPU | NVIDIA Tesla P100 |
| GPU memory | 16 GB |
| Code repository | https://github.com/Diulhio/pcb_anomaly/ |

The authors note that Colab GPU availability can vary, but the reported experiments used P100 GPUs with 16 GB memory. The paper does not specify the TensorFlow version, CUDA/cuDNN versions, CPU model, host RAM, operating system, or total training and inference duration.

### 6.2 Training configuration

| Parameter | Reported setting |
|---|---|
| Batch size | 128 |
| Epochs | 1,000 |
| Optimizer | Adam |
| Learning-rate schedule | Warm-up followed by cosine decay |
| Initial learning rate | (1 	imes 10^{-5}) |
| Learning rate after warm-up | 0.0072 |
| Warm-up duration | 3 epochs |
| Final learning rate | (1 	imes 10^{-5}) |
| MPI-PCB augmentation | Random patch extraction position offset from 0 to 80 pixels |
| MVTec-AD augmentation | Random rotation, shear, saturation, contrast, brightness and scale |
| Training samples | Normal images only |

The learning rate starts at (1 	imes 10^{-5}), ramps up to 0.0072 after three epochs, and then decays to (1 	imes 10^{-5}) using a cosine function.

The paper does not report early stopping, a final epoch selected using validation performance, multiple random seeds, or confidence intervals.

### 6.3 Baseline methods

The proposed method is compared with four one-class anomaly-detection approaches:

| Baseline | Method family / configuration described |
|---|---|
| PaDiM | Embedding-similarity method; ResNet18 used as feature extractor in this comparison |
| SPADE | Embedding-similarity method; input resolution reduced from 224 × 224 to 192 × 192 due to memory requirements |
| SPTM | Student–teacher feature pyramid matching / embedding-based method |
| DFR | Reconstruction-based method using regional features extracted from pretrained VGG19 as CAE inputs |

The authors state that PaDiM's stronger Wide ResNet-50-2 feature extractor was not used because of memory requirements; ResNet18 was used instead. SPADE's input resolution was also reduced. These compromises are relevant when interpreting the comparison.

The authors selected methods with available source code that could run in their experimental infrastructure. They explain that direct comparison with earlier PCB-specific methods was difficult because those studies either considered unassembled boards or produced region-level classifications rather than pixel-level anomaly segmentation.

## 7. Evaluation metrics and analysis

The paper evaluates both image-level anomaly detection and pixel-level anomaly segmentation.

| Metric | Evaluation level | Purpose |
|---|---|---|
| Detection ROC-AUC | Image | Separates images with and without anomalies across thresholds |
| Segmentation ROC-AUC | Pixel | Measures pixel-level true-positive/false-positive trade-off across thresholds |
| IoU | Pixel / region | Measures overlap between predicted anomaly mask and ground-truth mask |
| Precision | Pixel | Fraction of predicted anomalous pixels that are correct |
| Recall | Pixel | Fraction of ground-truth anomalous pixels detected |
| F-score | Pixel | Harmonic mean of precision and recall |

For image-level detection, an image is treated as anomalous if it contains at least **10 anomalous pixels**, to avoid treating noise as an anomaly.

The paper reports the best IoU obtained by varying the classification threshold. Precision, recall and F-score are reported at the best IoU threshold. The optimal threshold is selected by maximizing:

[
G	ext{-mean} = sqrt{TPR 	imes (1-FPR)}
]

The distinction between the two evaluation levels is important: detection asks whether an image contains an anomaly, while segmentation asks which pixels belong to it.

The authors note that ROC-AUC can remain high under severe pixel-class imbalance even when the predicted mask has false-positive regions. They therefore also use IoU, precision, recall and F-score to assess the segmentation geometry.

## 8. Experimental results

### 8.1 MPI-PCB results

The principal comparison evaluates six board regions containing modifications. For each region, 55 modified and 55 unmodified samples are tested.

#### 8.1.1 Detection ROC-AUC

The values below are read from Figure 8 (page 13).

| Region | Ours | PaDiM | SPADE | DFR | SPTM |
|---|---:|---:|---:|---:|---:|
| grid2_2 | **1.0000** | 0.9997 | 0.6717 | 0.8136 | 0.9762 |
| grid2_3 | **1.0000** | 1.0000 | 0.7230 | 0.6959 | 0.9970 |
| grid3_1 | 0.9914 | **1.0000** | 0.6856 | 0.7779 | 0.9521 |
| grid3_2 | 0.9949 | 0.9917 | 0.7210 | 0.9931 | **0.9977** |
| grid4_1 | **1.0000** | 0.9709 | 0.7028 | 0.7431 | 0.9048 |
| grid4_3 | **1.0000** | 0.9544 | 0.6714 | 0.7782 | 0.9977 |

The proposed method obtains a detection ROC-AUC of 1.0 in four of the six regions. PaDiM and SPTM also obtain high values in several regions. Thus, the proposed method's advantage is not that every detection ROC-AUC value is uniquely best; its clearest advantage is the combination of detection results and segmentation geometry.

#### 8.1.2 Segmentation IoU

Table 2 (page 13) reports:

| Method | grid2_2 | grid2_3 | grid3_1 | grid3_2 | grid4_1 | grid4_3 | Average |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ours** | **0.755** | **0.664** | **0.608** | **0.525** | **0.778** | **0.732** | **0.677** |
| PaDiM | 0.603 | 0.624 | 0.489 | 0.145 | 0.656 | 0.524 | 0.507 |
| SPADE | 0.319 | 0.272 | 0.419 | 0.353 | 0.457 | 0.474 | 0.382 |
| DFR | 0.297 | 0.098 | 0.117 | 0.386 | 0.196 | 0.190 | 0.214 |
| SPTM | 0.505 | 0.428 | 0.447 | 0.314 | 0.240 | 0.502 | 0.406 |

The proposed method has the highest IoU in all six regions and an average IoU of **0.677**, compared with 0.507 for PaDiM, 0.406 for SPTM, 0.382 for SPADE and 0.214 for DFR.

#### 8.1.3 Segmentation precision

| Method | grid2_2 | grid2_3 | grid3_1 | grid3_2 | grid4_1 | grid4_3 | Average |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ours** | **0.858** | **0.752** | **0.767** | **0.643** | **0.849** | **0.840** | **0.785** |
| PaDiM | 0.732 | 0.742 | 0.594 | 0.240 | 0.765 | 0.687 | 0.627 |
| SPADE | 0.364 | 0.301 | 0.621 | 0.417 | 0.526 | 0.533 | 0.460 |
| DFR | 0.246 | 0.078 | 0.117 | 0.419 | 0.141 | 0.221 | 0.204 |
| SPTM | 0.601 | 0.577 | 0.457 | 0.410 | 0.300 | 0.627 | 0.495 |

The proposed method has the highest precision in all six regions. Its average precision is **0.785**.

#### 8.1.4 Segmentation recall

| Method | grid2_2 | grid2_3 | grid3_1 | grid3_2 | grid4_1 | grid4_3 | Average |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ours** | **0.876** | **0.858** | 0.758 | **0.747** | **0.915** | **0.856** | **0.835** |
| PaDiM | 0.856 | 0.851 | **0.826** | 0.413 | 0.896 | 0.744 | 0.764 |
| SPADE | 0.754 | 0.754 | 0.572 | 0.715 | 0.793 | 0.833 | 0.737 |
| DFR | 0.687 | 0.491 | 0.310 | 0.691 | 0.347 | 0.407 | 0.489 |
| SPTM | 0.760 | 0.853 | 0.668 | 0.643 | 0.395 | 0.760 | 0.680 |

The proposed method has the highest average recall, **0.835**. PaDiM has higher recall in region `grid3_1` (0.826 versus 0.758), so the proposed method does not lead in every region/metric combination.

#### 8.1.5 Segmentation F-score

| Method | grid2_2 | grid2_3 | grid3_1 | grid3_2 | grid4_1 | grid4_3 | Average |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ours** | **0.863** | **0.805** | **0.769** | **0.688** | **0.889** | **0.851** | **0.811** |
| PaDiM | 0.785 | 0.791 | 0.691 | 0.307 | 0.829 | 0.714 | 0.686 |
| SPADE | 0.489 | 0.436 | 0.597 | 0.521 | 0.632 | 0.645 | 0.553 |
| DFR | 0.357 | 0.126 | 0.163 | 0.511 | 0.209 | 0.283 | 0.275 |
| SPTM | 0.676 | 0.687 | 0.533 | 0.492 | 0.347 | 0.680 | 0.569 |

The proposed method obtains the best average F-score (**0.811**), compared with 0.686 for PaDiM, 0.569 for SPTM, 0.553 for SPADE and 0.275 for DFR.

#### 8.1.6 Segmentation ROC-AUC

Figure 9 (page 14) reports:

| Region | Ours | PaDiM | SPADE | DFR | SPTM |
|---|---:|---:|---:|---:|---:|
| grid2_2 | 0.9987 | 0.9981 | 0.9895 | 0.9752 | 0.9943 |
| grid2_3 | 0.9964 | 0.9979 | 0.9812 | 0.8555 | 0.9940 |
| grid3_1 | 0.9955 | 0.9978 | 0.9936 | 0.9165 | 0.9925 |
| grid3_2 | 0.9960 | 0.9887 | 0.9976 | 0.9924 | 0.9947 |
| grid4_1 | 0.9991 | 0.9991 | 0.9965 | 0.9179 | 0.9775 |
| grid4_3 | 0.9978 | 0.9950 | 0.9950 | 0.9287 | 0.9955 |

These high ROC-AUC values should be interpreted alongside IoU and precision. The authors explain that fewer than 2% of pixels are anomalous, so a method can achieve a high ROC-AUC while still generating visibly inaccurate masks.

#### 8.1.7 Qualitative comparison

Figure 10 (page 15) compares input images, ground-truth masks and masks produced by PaDiM, SPADE, SPTM, DFR and the proposed method. The authors observe that some baselines identify the general area of a modification but also produce extra pixels, broad regions or partial component masks. Such masks may include neighbouring components or fail to cover the modified component.

The proposed method produces masks that more closely approximate the modification shape in the illustrated examples. The paper specifically notes segmentation of a small jumper-wire modification in region `grid3_2`.

### 8.2 MVTec-AD results

The MVTec-AD experiment tests the method beyond PCB images. Table 3 (page 16) reports aggregate results for texture and object categories.

#### 8.2.1 Detection ROC-AUC

| Method | Texture | Object |
|---|---:|---:|
| Ours | 0.870 | 0.890 |
| PaDiM | 0.960 | 0.880 |
| SPADE | 0.860 | 0.850 |
| DFR | 0.930 | 0.910 |
| SPTM | 0.980 | 0.930 |

The proposed method is not the strongest overall method for detection ROC-AUC on this benchmark. It is comparable on objects but weaker on textures.

#### 8.2.2 Segmentation ROC-AUC

| Method | Texture | Object |
|---|---:|---:|
| Ours | 0.880 | 0.960 |
| PaDiM | 0.950 | 0.970 |
| SPADE | 0.970 | 0.960 |
| DFR | 0.910 | 0.940 |
| SPTM | 0.960 | 0.870 |

For object anomalies, the proposed method's segmentation ROC-AUC is 0.960, equal to SPADE and close to PaDiM's 0.970. For textures, its score is 0.880, below all four baselines.

#### 8.2.3 IoU

| Method | Texture | Object |
|---|---:|---:|
| Ours | 0.290 | 0.430 |
| PaDiM | 0.330 | 0.410 |
| SPADE | 0.380 | 0.420 |
| DFR | 0.310 | 0.310 |
| SPTM | 0.320 | 0.380 |

The proposed method has the highest object IoU (0.430) among the reported methods, but not the highest texture IoU.

#### 8.2.4 Segmentation precision

| Method | Texture | Object |
|---|---:|---:|
| Ours | 0.440 | 0.562 |
| PaDiM | 0.408 | 0.485 |
| SPADE | 0.460 | 0.518 |
| DFR | 0.364 | 0.481 |
| SPTM | 0.364 | 0.389 |

The proposed method has the highest object precision (0.562) and the second-highest texture precision (0.440; SPADE reports 0.460).

#### 8.2.5 Segmentation recall

| Method | Texture | Object |
|---|---:|---:|
| Ours | 0.458 | 0.625 |
| PaDiM | 0.628 | 0.677 |
| SPADE | 0.682 | 0.640 |
| DFR | 0.614 | 0.515 |
| SPTM | 0.598 | 0.575 |

The proposed method does not have the highest recall in either group.

#### 8.2.6 Segmentation F-score

| Method | Texture | Object |
|---|---:|---:|
| Ours | 0.446 | 0.591 |
| PaDiM | 0.490 | 0.560 |
| SPADE | 0.546 | 0.571 |
| DFR | 0.452 | 0.478 |
| SPTM | 0.448 | 0.382 |

The proposed method has the highest object F-score (0.591), but not the highest texture F-score.

#### 8.2.7 Interpretation

The authors conclude that the method is more suited to anomalies involving structural or object changes, such as adding or removing components, than to random texture-pattern changes. They relate weaker texture performance to the loss design: content loss emphasizes image structure, while MSE compares individual pixels. Their combination does not adequately model general texture distributions. The authors note that style loss can be used alongside content loss in other applications but is not part of their proposed objective.

Figure 11 (page 17) presents category-level ROC curves and shows variability across object and texture categories.

### 8.3 Loss-function ablation study

The authors conduct a qualitative ablation to examine the roles of MSE and perceptual/content loss. Figure 12 (page 18) illustrates seven combinations of (lambda_1) and (lambda_2):

| (lambda_1) (MSE) | (lambda_2) (content) |
|---:|---:|
| 1 | 1 |
| 0.1 | 1 |
| 0.01 | 1 |
| 0 | 1 |
| 1 | 0.1 |
| 1 | 0.01 |
| 1 | 0 |

The authors report that:

- Perceptual loss is important for reconstructing fine details in MPI-PCB images.
- When (lambda_2) is lower than (lambda_1), the CAE struggles to reconstruct PCB tracks.
- A lower perceptual-loss contribution makes MSE-related issues, such as blur and irregular edges, more evident.
- Using only perceptual loss ((lambda_1=0,lambda_2=1)) can produce irregular textures, especially around small components such as resistors and IC legs.
- For MVTec-AD, perceptual loss helps reconstruct fine details and consistent edges when training data is limited.
- All tested combinations have difficulty reliably reconstructing texture patterns, including carpet and hazelnut examples.

The ablation is primarily qualitative. The paper does not provide a numerical detection or segmentation metric for each loss-weight combination, so the contribution of each component is not quantified through a full metric-based ablation.

## 9. Main findings and interpretation

The principal findings supported by the experiments are:

1. **One-class training is feasible for the visible PCB-modification task.** The CAEs are trained only on normal board images.
2. **Perceptual comparison improves anomaly localization.** VGG19 feature comparison reduces the prominence of widespread small pixel differences caused by lighting, reflections, noise and residual registration errors.
3. **The proposed method produces stronger MPI-PCB segmentation metrics.** It achieves average IoU 0.677, precision 0.785, recall 0.835 and F-score 0.811 across the six evaluated regions.
4. **Detection ROC-AUC is strong but not uniquely best in every region.** The proposed method reaches 1.0 in four regions, while PaDiM and SPTM also achieve very high scores in several cases.
5. **High ROC-AUC does not guarantee an accurate segmentation mask.** The paper demonstrates that pixel-class imbalance can yield high ROC-AUC despite false-positive regions or imperfect mask shapes.
6. **The approach performs more strongly on object anomalies than texture anomalies.** MVTec-AD results show competitive object segmentation, but weaker performance on textures.
7. **The loss has a trade-off.** MSE helps preserve pixel-level detail, while content loss helps preserve structure and edges; neither component alone is sufficient for all reconstruction characteristics.
8. **MPI-PCB has limited board-design diversity.** The dataset provides high-resolution images under varied capture conditions, but represents one gas-pump PCB design.

## 10. Advantages of the paper

The paper's main advantage is its practical one-class formulation: the model learns from normal PCB images and does not require a representative anomalous training set, which is valuable when modifications are rare, difficult to reproduce or unknown in advance. The method produces a spatial segmentation rather than only a board-level anomaly label, making its output more actionable for a human inspector. Patch-wise processing preserves local component details that could be lost by resizing the complete high-resolution board, while a separate CAE for each region allows the model to specialize in that region's normal appearance. The combined MSE and VGG19 content loss balances pixel-level reconstruction with higher-level structural similarity, and the VGG19-based anomaly comparison is less sensitive than raw pixel subtraction to some lighting, reflection, noise and registration differences. The paper evaluates both image-level detection and pixel-level segmentation, compares against four one-class baselines, includes qualitative mask comparisons and a loss ablation, and releases a dataset and source code. On MPI-PCB, the proposed method achieves the best average IoU, precision, recall and F-score among the compared methods, suggesting that its masks may more closely identify the modified component rather than only a broad suspicious area.

## 11. Disadvantages, limitations and evaluation gaps

### 11.1 Limitations acknowledged or discussed by the authors

The authors state that the approach detects only **visible modifications that occupy groups of pixels**. It may fail when images have very poor quality or low resolution, or when a modification is too small to form a sufficiently visible structure. It cannot detect modifications hidden beneath a chip, changes involving removal and resoldering that leave no visible evidence, replacement of memory units, or component cloning; these require electrical tests or physical disassembly rather than visual inspection. The authors also identify difficulty reconstructing random texture patterns. Their MVTec-AD results are weaker for texture anomalies, and the ablation study shows that the combined loss does not reliably reproduce textures such as carpet and hazelnut surfaces. The authors propose future work on a more varied modification dataset, very small modifications, transfer learning and fine-tuning to adapt models to other PCB designs, and a loss function that better learns texture information, potentially using adversarial learning.

### 11.2 Additional critical observations from the reported study

The main MPI-PCB dataset contains photographs of only one assembled PCB design. Although it includes many normal photographs and 55 manually modified images, the experiment does not establish generalization to different board layouts, manufacturers, component populations or substantially different PCB designs. The paper reports no cross-board train/test experiment. The 55 modified samples are a relatively small anomalous test set, and the article does not provide class-wise counts for each modification type. The approach depends on image registration and region-specific models; registration errors, board-layout changes and the need to define corresponding patch regions may complicate deployment on previously unseen designs. The use of 12 region-specific CAEs for the illustrated board also means model management and retraining may grow with the number of board layouts or regions. The article does not report model parameter counts, inference latency, throughput, memory consumption for the proposed method, or a real-time inspection test, so operational suitability cannot be inferred from the P100 hardware description alone. Test-time min–max normalization uses the entire test set and requires modified samples to establish the response range; this makes the reported procedure dependent on test-set composition and is not a fully specified calibration strategy for a live inspection setting. The paper reports best-threshold IoU and precision/recall/F-score but does not clearly establish a separate held-out threshold-calibration set for all reported results. This is a potential evaluation-protocol concern, not proof that the results are invalid. The ablation study is qualitative and does not quantify the effect of each loss component on the final anomaly metrics. Finally, the comparison is constrained by baseline memory compromises: PaDiM uses ResNet18 instead of Wide ResNet-50-2, and SPADE uses a reduced input resolution. The paper does not report repeated runs, confidence intervals or statistical significance tests.

## 12. Relevance to our proposed PCB inspection research

Our project direction is a **multi-agent framework for neural-network-based automated anomaly inspection in PCBs**, with specialized agents. This paper is relevant as a reference for visual anomaly localization in assembled PCBs and for normal-only training. It does not, however, propose or evaluate a multi-agent architecture.

### 12.1 Lessons that can inform our project

| Paper contribution | Possible relevance to our project |
|---|---|
| One-class training using normal images | Investigate normal-only anomaly detection when collecting all possible PCB defects is impractical |
| SIFT/RANSAC image registration | Consider alignment as a preprocessing or image-quality stage when reference-board alignment is required |
| Patch-wise processing | Preserve small component details by processing high-resolution images in regions |
| Region-specialized CAEs | Consider whether different PCB regions need specialized analysis, while evaluating the maintenance cost of separate models |
| Denoising autoencoder training | Investigate masking-based augmentation to improve reconstruction from partially occluded or corrupted patches |
| Combined MSE and perceptual loss | Treat as a candidate reconstruction objective and test its value on the selected PCB dataset |
| VGG19 perceptual anomaly map | Consider feature-space comparison as one candidate localization signal rather than relying only on raw pixel differences |
| Segmentation metrics | Evaluate IoU, precision, recall, F-score and pixel-level ROC-AUC in addition to image-level detection metrics |
| MPI-PCB dataset | Consider it as an additional benchmark or comparative reference, subject to its single-board-design limitation |

### 12.2 Possible multi-agent interpretation

The paper's processing stages can inform possible responsibilities in a specialized-agent framework, without implying that the paper itself uses agents. Candidate responsibilities to investigate include:

- **Image preparation / registration:** assess image quality and align the inspected PCB with an appropriate reference where required.
- **Regional inspection:** analyze image patches or board regions and produce localized anomaly evidence.
- **Anomaly-evidence assessment:** compare candidate detection or reconstruction signals and examine consistency of highlighted areas.
- **Result synthesis:** combine evidence into an inspection report that distinguishes detected regions, confidence and unresolved cases.

These are conceptual mappings from the paper's stages to a possible multi-agent workflow, not a final architecture recommendation. The actual number of agents, their tools, coordination mechanism and model assignments require decisions based on the wider literature and project requirements.

### 12.3 What should be evaluated beyond this paper

1. **Cross-board generalization:** evaluate training on one PCB design and testing on another.
2. **Broader anomaly coverage:** include multiple defect and modification types, including subtle and small anomalies, and report per-class performance.
3. **Architecture flexibility:** compare reconstruction-based methods with other candidate visual anomaly-detection or segmentation approaches.
4. **Robust calibration:** avoid relying on the full test set, especially anomalous test examples, to normalize anomaly scores or select thresholds.
5. **Quantitative ablation:** report how each loss component, preprocessing stage and region strategy changes detection and segmentation metrics.
6. **Operational measurements:** report inference time, throughput, memory use and model size on intended deployment hardware.
7. **Agent-level evaluation:** if a multi-agent design is used, evaluate individual agents and the contribution of coordination, evidence exchange, conflict resolution and report generation.
8. **Human interpretability:** assess whether the generated masks and reports help inspectors identify modified components, not merely whether pixel metrics improve.

### 12.4 What should not be assumed from this paper

- It does not use a multi-agent system.
- It does not use a vision transformer, Swin Transformer, YOLO or object-detection architecture as its proposed model.
- It does not perform semantic classification across a comprehensive set of PCB defect classes.
- It does not establish generalization across many PCB designs.
- It does not detect invisible electrical or internal component modifications.
- It does not report real-time deployment performance.

These distinctions matter when positioning our work. The paper supports motivation for automated visual anomaly localization and normal-only learning, but it cannot be cited as evidence for multi-agent coordination or architectures it does not use.

## 13. Research gaps that this paper helps identify

The following gaps are grounded in the paper's experiments, discussion or stated future directions. They identify questions not resolved by this study rather than proving that the proposed method fails.

| Research gap | Evidence or reason from the paper | Potential direction for further work |
|---|---|---|
| Generalization across PCB designs | MPI-PCB represents one gas-pump PCB design; the authors identify adaptation to other boards as future work | Evaluate across different PCB layouts; investigate transfer learning or fine-tuning |
| Greater diversity of modifications | The test set has 55 modified images; the authors propose a more varied dataset | Increase modification diversity and report per-type results |
| Very small or low-visibility modifications | The authors state that very small modifications and poor-quality/low-resolution images may limit detection | Evaluate anomaly size and image-quality sensitivity |
| Texture anomaly modelling | MVTec-AD texture results are weaker; authors note limitations of the MSE/content-loss combination | Investigate texture-aware objectives, including the authors' suggested adversarial-learning direction |
| Adaptation with limited retraining | Region-specific models are trained for the board; transfer learning and fine-tuning are proposed | Measure adaptation cost across new PCB designs |
| Deployment-oriented evaluation | Latency, throughput, model size and memory use are not reported | Benchmark on intended hardware under a defined inspection workload |
| Calibration for deployment | The anomaly map normalization uses the full test set, including modified samples | Develop a fixed calibration procedure independent of anomalous test-set composition |
| Integrated inspection architecture | The study evaluates standalone anomaly-detection methods | Investigate coordinated specialized agents and measure whether coordination improves outcomes |

A final research gap for the MCA dissertation should be established by synthesizing multiple papers, not by relying on this single reference.

## 14. What we can adopt, improve or avoid

| Aspect | Lesson for our project |
|---|---|
| Dataset preparation | Define anomaly categories, annotation rules and reproducible train/validation/test splits |
| Image alignment | Assess whether reference-based registration is appropriate for the selected PCB capture conditions |
| Patch processing | Preserve local details and report how regions are defined and handled |
| Model training | Consider normal-only learning where anomalous training examples are scarce |
| Loss design | Compare pixel and feature-space losses rather than assuming one objective is sufficient |
| Threshold calibration | Select and fix thresholds using a defined calibration protocol, not the final test set |
| Evaluation | Report both image-level detection and pixel-level segmentation metrics where applicable |
| Robustness | Evaluate multiple board designs, anomaly sizes, illumination and camera variation |
| Efficiency | Benchmark inference latency, throughput, model size and memory consumption |
| Multi-agent design | Evaluate each specialized agent and the integrated system; quantify any benefit from coordination |

## 15. Overall assessment and quick reference

### 15.1 Overall assessment

This paper is a relevant and technically detailed reference for image-based anomaly segmentation in assembled PCBs. Its main contribution is the combination of a one-class convolutional autoencoder, a mixed pixel/perceptual reconstruction loss and a feature-space anomaly comparison designed to reduce false-positive responses to nuisance variations. The MPI-PCB dataset is also a useful contribution because it provides high-resolution images, manually introduced modifications and segmentation masks under less controlled capture conditions.

The MPI-PCB results are strongest in localization quality: the proposed method achieves average IoU 0.677, precision 0.785, recall 0.835 and F-score 0.811 over the six evaluated regions. The paper also demonstrates why ROC-AUC alone is insufficient for anomaly segmentation when anomalous pixels form a very small portion of the image. The MVTec-AD experiment adds evidence that the method is more suited to object/structural changes than random texture anomalies.

The main limitation for broad PCB benchmarking is dataset diversity: MPI-PCB represents one gas-pump PCB design and contains 55 manually modified images. The paper does not establish cross-design generalization. The authors identify a more varied dataset, small modifications, transfer learning and texture-aware loss design as future work. Test-set-dependent normalization and the absence of deployment-performance measurements also require attention before translating the method into a practical inspection pipeline.

For our MCA research, this paper should be treated as a **core reference for one-class, reconstruction-based anomaly segmentation in assembled PCBs**, particularly for patch-wise processing, perceptual comparison and mask-quality evaluation. It does not provide evidence for a multi-agent architecture; any multi-agent contribution must be designed and evaluated independently.

### 15.2 Quick reference summary

| Item | Summary |
|---|---|
| Main objective | Detect and segment visible modifications in assembled PCBs |
| Main dataset | MPI-PCB |
| Additional dataset | MVTec-AD |
| MPI-PCB images | 1,742 normal and 55 modified; 1,797 total |
| MPI-PCB split | Train: 1,518 normal; validation: 169 normal; test: 55 normal + 55 modified |
| Board-design diversity | One assembled gas-pump controller PCB design |
| Input processing | 4096 × 2816 image; 1024 × 1024 patches resized to 256 × 256 |
| Model | Region-specific convolutional autoencoders |
| Latent dimension | 500 |
| Reconstruction loss | 0.01 × MSE + 1 × VGG19 perceptual/content loss |
| Anomaly map | VGG19 12th-layer feature comparison |
| Training | Adam, batch size 128, 1,000 epochs, warm-up and cosine learning-rate schedule |
| Hardware | Google Colab, NVIDIA Tesla P100, 16 GB GPU memory |
| Baselines | PaDiM, SPADE, SPTM and DFR |
| MPI-PCB average IoU | 0.677 |
| MPI-PCB average precision | 0.785 |
| MPI-PCB average recall | 0.835 |
| MPI-PCB average F-score | 0.811 |
| Main strength | Normal-only training with pixel-level anomaly localization |
| Main challenges | Cross-board generalization, small/low-visibility modifications and texture anomalies |
| Relevance to our research | Reference for anomaly localization, patch processing and evaluation; not a multi-agent study |

## 16. Reference

Candido de Oliveira, D., Nassu, B. T., & Wehrmeister, M. A. (2023). Image-Based Detection of Modifications in Assembled PCBs with Deep Convolutional Autoencoders. *Sensors, 23*, 1353. https://doi.org/10.3390/s23031353

**Associated code and dataset:** https://github.com/Diulhio/pcb_anomaly/

---

*Review note: The numerical results are transcribed from the paper's experimental tables and figures, including Tables 2 and 3 and Figures 8 and 9. Where the article does not report a configuration or experimental detail, this review says so rather than supplying an assumed value. Critical observations and project implications are distinguished from the authors' own statements.*