# Replicating FTHNet for Fundus Image Quality Assessment

A replication of the FTHNet paper using the authors' code: an overview of the paper, an evaluation of the released pretrained weights, and one round of retraining following the paper's training protocol, with every difference found between the paper and the code.

| | |
| --- | --- |
| **Paper** | Gong et al., *Acquire continuous and precise score for fundus image quality assessment: FTHNet and FQS dataset*, Scientific Reports 15:40524 (2025) |
| **Code** | BasiQA (the authors' repository), branch `feature/replicate-results` |
| **Dataset** | FQS (named FIQS in the download): 2,246 fundus images with continuous quality scores |
| **Date** | 14 October 2026 |

## Contents

- [At a glance](#at-a-glance)
- [1. Introduction: the FTHNet paper](#1-introduction-the-fthnet-paper)
  - [1.1 Problem](#11-problem)
  - [1.2 Dataset: Fundus Quality Score (FQS)](#12-dataset-fundus-quality-score-fqs)
  - [1.3 Model: FTHNet](#13-model-fthnet)
  - [1.4 Training setup](#14-training-setup)
  - [1.5 Testing setup and reported results](#15-testing-setup-and-reported-results)
- [2. What we did](#2-what-we-did)
  - [Evaluation protocol and metrics](#evaluation-protocol-and-metrics)
- [3. Testing the released pretrained weights](#3-testing-the-released-pretrained-weights)
- [4. Training FTHNet ourselves](#4-training-fthnet-ourselves)
  - [4.1 Training configuration: paper, repository and ours](#41-training-configuration-paper-repository-and-ours)
  - [4.2 Results](#42-results)
  - [4.3 Training progress](#43-training-progress)
  - [4.4 What the code does differently from the paper](#44-what-the-code-does-differently-from-the-paper)
  - [4.5 How the authors' code runs the 10 rounds](#45-how-the-authors-code-runs-the-10-rounds)
- [5. Inconsistencies within the paper](#5-inconsistencies-within-the-paper)
- [6. Limitations and next steps](#6-limitations-and-next-steps)
- [Appendices](#appendices)

---

## At a glance

Retraining FTHNet-L for one round, following the paper's training protocol, **matches the paper's reported performance**:

| Held-out test set | SRCC ↑ | PLCC ↑ | RMSE ↓ |
| --- | :---: | :---: | :---: |
| Paper, FTHNet-L (Table 1) | 0.9358 | 0.9442 | 7.024 |
| **Our replication** (336 images) | **0.9461** | **0.9543** | **6.81** |
| Difference | +0.010 | +0.010 | −0.21 |

| | Finding |
| :---: | --- |
| ✅ | **The paper's results are reproducible** with the authors' code, once the configuration is set to match the paper. |
| ⚠️ | **None of the 52 training configs in the repository matches the paper's training setup**, including the "standard" config the README recommends. We had to write a new one. |
| ⚠️ | **The implemented training pipeline differs from the one the paper describes**, most notably in data augmentation and in several training details the paper does not mention. |
| ⚠️ | **The authors' code has no separate test set.** Its "10-round cross-validation" scores each round on the same split it uses to pick the best checkpoint, and reports the median of those best validation scores (section 4.5). |
| ⚠️ | **The released pretrained weights cannot be tested cleanly.** They score SRCC ≈ 0.965 on FQS, above the paper, but we could not find which images they were trained on, so the test images were probably seen in training. |

> **Caveat.** Our result is one training round on one random split; the paper summarizes 10 rounds. It shows the paper's performance is reachable, not that our run is better.

---

## 1. Introduction: the FTHNet paper

### 1.1 Problem

Fundus (retina) photographs are widely used to diagnose diseases such as diabetic retinopathy, age-related macular degeneration and glaucoma. Image quality varies a lot with the camera and the operator's experience: in one cited screening study, about 12% of images were unreadable. Low-quality images can make a diagnosis unreliable, whether by an ophthalmologist or by an automated system. **Fundus image quality assessment (FIQA)** aims to detect such images automatically, for example to prompt an immediate retake.

The paper identifies two limitations of existing FIQA work:

1. **Coarse labels.** Most FIQA datasets and methods treat quality as a classification task with a few categories such as "Good", "Usable" and "Reject". Images of noticeably different quality end up in the same category, and results cannot be compared within a category.
2. **No public clinical benchmark.** Many methods are trained and tested on private datasets with their own labelling standards, which makes them hard to compare.

The paper's two contributions address these:

- **FQS**, a public clinical dataset with a **continuous quality score (0–100)** for every image, in addition to a three-level label.
- **FTHNet**, a model that treats FIQA as a **regression task** and predicts the continuous score directly.

### 1.2 Dataset: Fundus Quality Score (FQS)

| | |
| --- | --- |
| Source | Shenzhen Eye Hospital, December 2021 – June 2022 (over 10,000 eyes collected; duplicates and near-duplicates removed) |
| Images | 2,246 (1,141 right eye, 1,105 left eye); 92% routine clinical cases, 8% teen myopia screening |
| Cameras | ZEISS VISUCAM 200 and Canon fundus cameras |
| Preprocessing | 2656 × 1992 raw images; black borders cropped to 1942 × 1942; resized to 1024 × 1024 PNG |
| Labels | A continuous **mean opinion score (MOS)** from 0 to 100, and a three-level label: Good (516), Usable (793), Reject (937) |

**How the scores were produced.**

- **Score ranges per category:** ophthalmologists first agreed on ranges using 330 reference images: Good 80–100, Usable 60–79, Reject 0–59.
- **Sub-levels:** each category was then split into five sub-levels by severity of degradation, such as blur, haze or uneven lighting.
- **Fine adjustment:** each score could be adjusted by ±2 points based on visible structures and lesions.
- **Raters:** six raters (three ophthalmologists and three senior ophthalmologists) scored every image independently. The MOS in the released dataset is the **plain average** of the six scores. The paper describes a weighted average in which senior raters count double (section 5).
  In the released scores, many doc4–doc6 entries are not independent: 64%, 60% and 85% of them equal the
  mean of doc1–doc3 rounded up, so the median image has four independent scores, not six
  ([docs/phase1/label_checks.md](docs/phase1/label_checks.md), check 5).

**Score distribution.** Most images score between 60 and 80; very high (90–100) and very low scores are rare. Raters agree closely: half the images have a standard deviation below 4.34 points across the six raters. Part of this agreement comes from the copied scores above, which sit at the centre of doc1–doc3 by construction.

### 1.3 Model: FTHNet

FTHNet (*FIQA Transformer-based HyperNetwork*) has four parts:

```text
 Fundus image (384 × 384)
        │
        ▼
 ┌─────────────────────────────┐
 │ 1. Transformer backbone     │  4 stages of Swin-style blocks
 │    (stage 1 → 4)            │  (window attention + shifted windows)
 └──┬──────┬──────┬──────┬─────┘
    │      │      │      │ features from each stage
    ▼      ▼      ▼      ▼
 ┌─────────────────────────────┐      ┌───────────────────────────────┐
 │ 2. Distortion Perception    │      │ 3. Parameter Hypernetwork     │
 │    Network: one block per   │      │    takes the last stage and   │
 │    stage → distortion       │      │    GENERATES the weights and  │
 │    vector V                 │      │    biases of the target net   │
 └─────────────┬───────────────┘      └───────────────┬───────────────┘
               │ input                                │ parameters
               ▼                                      ▼
        ┌──────────────────────────────────────────────────┐
        │ 4. Target network: 5 linear layers → quality score│
        └──────────────────────────────────────────────────┘
```

1. **Transformer backbone.** A patch-embedding layer followed by four stages of Basic Transformer Blocks, each using window-based self-attention with alternating shifted windows. Each stage halves the resolution and doubles the number of channels.
2. **Distortion Perception Network.** One block per backbone stage (1 × 1 convolution, SoftPool, linear layer) turns that stage's features into a "distortion vector". The four vectors are concatenated into V. Using all four resolutions lets the model capture both local defects (spots, flares) and global ones (over-exposure, darkness).
3. **Parameter Hypernetwork.** Five stages, each a 1 × 1 convolution followed by a Parameter Generating Layer, which turns the deepest features into the **weights and biases of the target network**. The prediction rule therefore adapts to each image's content.
4. **Target network.** Five linear layers whose parameters come from the hypernetwork. It takes V as input and outputs the quality score.

**Model sizes:**

| | Backbone depths (N1–N4) | Channels C | Parameters |
| --- | :---: | :---: | :---: |
| FTHNet-S | (2, 4, 6, 2) | 32 | 5.66 M |
| FTHNet-L (best) | (2, 2, 6, 2) | 64 | 14.88 M |

### 1.4 Training setup

From the paper's "Implementation details" and "Loss function" sections:

| Setting | Paper |
| --- | --- |
| Data split | 80% train / 5% validation / 15% test, drawn randomly in each round |
| Repetitions | 10 rounds, each with a new random split |
| Input | Images resized to 384 × 384 |
| Augmentation | Horizontal and vertical flips, random crop |
| Optimizer | Adam |
| Learning rate | 5 × 10⁻⁵, with linear annealing |
| Warm-up | 1,000 iterations |
| Batch size | 16 |
| Iterations | 120,000 (stated as equivalent to 853 epochs) |
| Loss | Smooth L1 |
| Hardware | One NVIDIA RTX 3090, about 12 hours per training run |

> **Iterations vs. epochs.** An *iteration* is one training step on a batch of 16 images. An *epoch* is one full pass over the training set. With 1,798 training images, one epoch takes 113 iterations, so 120,000 iterations is about **1,062 epochs**. The paper's figure of 853 epochs corresponds to the whole dataset (2,246 images) rather than the 80% training split.

### 1.5 Testing setup and reported results

The model is tested on the 15% test split of each round. Three standard image-quality metrics compare predicted scores with the experts' MOS:

| Metric | Measures | Range | Better |
| --- | --- | :---: | :---: |
| **SRCC** (Spearman rank correlation) | Whether the model **ranks** images in the same order as the experts | −1 to 1 | Higher |
| **PLCC** (Pearson linear correlation) | Whether predicted and true scores follow a **straight-line relationship** | −1 to 1 | Higher |
| **RMSE** (root-mean-square error) | How many **MOS points** predictions are off, on average | 0 and up | Lower |

SRCC and PLCC show whether the model judges relative quality correctly; RMSE shows whether its scores can be read at face value.

**Reported results** (excerpt from the paper's Table 1, FQS dataset):

| Method | SRCC | PLCC | RMSE | Parameters |
| --- | :---: | :---: | :---: | :---: |
| BRISQUE (hand-crafted) | 0.9020 | 0.9220 | 8.039 | — |
| SaTQA | 0.9145 | 0.9256 | — | 50.55 M |
| GraphIQA | 0.9280 | 0.9355 | — | 51.52 M |
| HyperIQA | 0.9351 | 0.9305 | — | 28.28 M |
| FTHNet-S | 0.9330 | 0.9435 | 7.118 | 5.66 M |
| **FTHNet-L** | **0.9358** | **0.9442** | **7.024** | 14.88 M |

The paper also maps predicted scores to the three quality levels with the same thresholds, and tests the model on the external EyeQ dataset. We did not replicate those two experiments.

---

## 2. What we did

1. **Tested the authors' released pretrained weights** on FQS and compared the results with the paper (section 3).
2. **Trained FTHNet-L ourselves for one round**, following the paper's training setup, and compared training, validation and test results with the paper (section 4). This involved:
   - checking the repository's training configs against the paper (none matched);
   - writing a new config with two small code additions;
   - training, then testing on a held-out test split;
   - documenting where the code itself differs from the paper's description.

### Evaluation protocol and metrics

- **Protocol:** the model scores each image 10 times, from 10 random 384 × 384 crops, and the metrics are computed over all crops. This follows the repository's code.
- **Test images:** our test images were held out before training and used once, at the end.
- **SRCC:** does the model rank images in the same order as the experts? Higher is better; 1 is perfect.
- **PLCC:** do predicted and true scores follow a straight line? Higher is better; 1 is perfect.
- **RMSE:** the typical prediction error, in MOS points out of 100. Lower is better.

---

## 3. Testing the released pretrained weights

The authors provide trained FTHNet-L weights (`net_g_226264S4.pth`). We tested them on three image sets:

| Tested on | Images | SRCC | PLCC | RMSE |
| --- | :---: | :---: | :---: | :---: |
| Sample set shipped with the repository | 5 | 0.9436 | 0.9750 | 4.49 |
| Our held-out test split (section 4) | 336 | 0.9628 | 0.9726 | 5.27 |
| All FQS images (score averaged per image) | 2,246 | 0.9652 | 0.9729 | 5.28 |
| *Paper, FTHNet-L* | — | *0.9358* | *0.9442* | *7.024* |

**Comparison with the paper:** the released weights score about **0.03 higher in SRCC and PLCC** and **1.7 points lower in RMSE** than the paper reports.

> **These scores are not a valid test result.** The weights were trained on FQS, but we could not find which images were in their training split: it is not given in the paper, the repository or the dataset download, and the one set of split files provided does not match the weights (below). Many of the images tested above were therefore probably seen in training, which inflates the scores. The 5-image sample set is too small to judge quality at all; it only confirms the pipeline works.

**Can the training split be recovered?** The dataset ships with 10 fold files (`divisions/`). If the weights came from one of those folds, that fold's test images should show clearly higher error than the rest. They do not: error is uniform across every fold's train, validation and test images (SRCC 0.956–0.969, RMSE 5.0–5.6; [Appendix B](#appendix-b-released-weights-per-fold)). So the released weights' training split is unknown.

The pattern also differs from our own model, which reaches RMSE 1.5 on its training images and 6.5 on unseen ones. The released weights may come from a different training setup than the one described in the paper.

> **Recommendation:** use our retrained model, whose test split is known and was never seen in training, for comparisons in the thesis. Report the released weights' scores only together with this caveat.

---

## 4. Training FTHNet ourselves

### 4.1 Training configuration: paper, repository and ours

**None of the repository's training configs matches the paper's training setup.** `options/train/IQA/` contains 52 training configs:

| Setting | Paper | Repository configs |
| --- | --- | --- |
| Learning-rate schedule | Linear annealing | **All 52** use step halving; linear annealing did not exist in the code |
| Iterations | 120,000 | **None** uses 120,000; 42 use 100,000, others 110,000–140,000 |
| Data split | 80 / 5 / 15 with a held-out test set | **None** holds out a test set: 80 / 20 train / validation, or fixed 70 / 10 / 20 folds |
| Model | FTHNet-L | **48 of 52** use model classes that do not exist in the code, so they cannot run |

The config the README recommends for training on FQS, `train_fthnet_std_multi.yml`, is compared with the paper and our config below:

| Setting | Paper | Repository "standard" config | **Our config** |
| --- | --- | --- | --- |
| Model | FTHNet-L | ⚠️ `FTHNet3` (an older variant) | ✅ `FTHNet4`, (2, 2, 6, 2), C = 64, 14.88 M |
| Data split | Random 80 / 5 / 15 per round | ⚠️ One fixed 70 / 10 / 20 split; its file list doesn't match the image names | ✅ Random 80 / 5 / 15: 1,798 / 112 / 336 |
| Rounds | 10 | 10 (same split each time) | ⚠️ **1** (10 would take ≈ 7 days here) |
| Learning rate | 5 × 10⁻⁵, linear annealing | ⚠️ 1 × 10⁻⁵, step halving | ✅ 5 × 10⁻⁵, linear annealing to 0 |
| Warm-up | 1,000 iterations | ⚠️ None | ✅ 1,000 iterations |
| Batch size | 16 | ⚠️ 24 | ✅ 16 |
| Iterations (epochs) | 120,000 (853 epochs stated) | ⚠️ 125,000 | ✅ 120,000 (≈ 1,062 epochs) |
| Loss | Smooth L1 | ⚠️ MSE | ✅ Smooth L1 |
| Augmentation | Flips + random crop | Code default | Code default (differs from the paper; section 4.4) |
| Hardware | RTX 3090, ≈ 12 h per round | — | GTX 1660 Ti (6 GB), ≈ 17.5 h per round |

To express the paper's setup, we added two small pieces of code: a **linear-annealing learning-rate schedule** and an option to **hold out a test split** that is never used in training or validation.

### 4.2 Results

| Split | Images | SRCC ↑ | PLCC ↑ | RMSE ↓ |
| --- | :---: | :---: | :---: | :---: |
| Train | 1,798 | 0.9916 | 0.9955 | 2.06 |
| Validation | 112 | 0.9414 | 0.9559 | 6.64 |
| **Test (held out)** | **336** | **0.9461** | **0.9543** | **6.81** |
| *Paper, FTHNet-L (test)* | — | *0.9358* | *0.9442* | *7.024* |

**Comparison with the paper:**

- **Test performance matches the paper** on all three metrics: +0.010 SRCC, +0.010 PLCC and 0.21 points lower RMSE.
- **Validation and test agree closely**, so the small 5% validation split is a reasonable guide to test performance.
- **The model nearly memorizes its training images**: RMSE 2.1 on training images against 6.8 on unseen ones. This is expected for a 14.9 M-parameter model trained for about 1,062 epochs over 1,798 images.
- **The size of the difference is within noise.** Evaluating the same model twice on the same images, with different random crops, changed SRCC by up to 0.007 in our runs. Averaging each image's crops first gives slightly higher scores (test: SRCC 0.952, PLCC 0.959, RMSE 6.48).

### 4.3 Training progress

| Iteration | Epoch | Learning rate | Train loss | Val SRCC | Val PLCC | Val RMSE |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| 5,000 | 44 | 4.8 × 10⁻⁵ | 0.0064 | 0.8161 | 0.8409 | 12.09 |
| 10,000 | 88 | 4.6 × 10⁻⁵ | 0.0028 | 0.9082 | 0.9364 | 7.94 |
| 20,000 | 177 | 4.2 × 10⁻⁵ | 0.0020 | 0.9326 | 0.9496 | 6.93 |
| 30,000 | 265 | 3.8 × 10⁻⁵ | 0.0027 | 0.9427 | 0.9572 | 6.56 |
| 60,000 | 531 | 2.5 × 10⁻⁵ | 0.0011 | **0.9468** | 0.9566 | 6.59 |
| 90,000 | 796 | 1.3 × 10⁻⁵ | — | 0.9436 | 0.9527 | 6.83 |
| 120,000 | 1,062 | ≈ 0 | 0.0002 | 0.9366 | 0.9527 | 6.84 |

Validation performance **plateaus after about 25,000–30,000 iterations (220–265 epochs)**, staying between 0.940 and 0.947 SRCC. Most of the 120,000-iteration schedule therefore brings no further validation gain; the 120,000 reading (0.9366) is a low outlier caused by random crops.

### 4.4 What the code does differently from the paper

Even with a config that copies the paper's settings, **the code implements a different training pipeline from the one the paper describes.**

**Legend:** ✅ matches the paper · ⚠️ differs from the paper · ➕ in the code but not described in the paper

#### Data preprocessing and augmentation

| | Paper | Code | |
| --- | --- | --- | :---: |
| Input size | Images resized to 384 × 384 | Resized to **512 × 512**, then a random **384 × 384 crop**; each training sample covers about 56% of the image | ⚠️ |
| Flips | Horizontal **and vertical** | **Horizontal only** | ⚠️ |
| Random crop | Yes | Yes | ✅ |
| Normalization | Not mentioned | ImageNet mean / standard deviation | ➕ |
| Test-time input | Not described | 10 random crops per image, so results vary slightly between runs | ➕ |

#### Loss function

| | Paper | Code | |
| --- | --- | --- | :---: |
| Loss | Smooth L1: quadratic for errors below 1, linear above | Scores are scaled to 0–1, so errors are almost always below 1 and the loss acts as **0.5 × squared error (L2)** | ⚠️ |

Adam is largely insensitive to a constant factor on the loss, so in this code "Smooth L1" and L2 training should behave almost identically. This weakens the paper's loss comparison (Table 2), which presents them as different choices.

#### Optimization

| | Paper | Code | |
| --- | --- | --- | :---: |
| Learning rate per part | One learning rate | The hypernetwork learns at **0.1 ×** the backbone's rate | ➕ |
| Weight averaging | Not mentioned | An **exponential moving average** of the weights is used for validation and saved models | ➕ |
| Optimizer settings | Adam (settings not stated) | Adam with β₂ = 0.99 instead of the usual 0.999 | ➕ |
| Epochs | "120,000 iterations, equivalently 853 epochs" | 853 epochs matches the **whole** dataset; with an 80% training split, 120,000 iterations is about 1,062 epochs | ⚠️ |

#### Architecture

The code follows the paper's overall design and matches its parameter count (14.88 M), with some differences in detail:

| Component | Paper | Code | |
| --- | --- | --- | :---: |
| Downsampling between stages | 4 × 4 convolution, stride 2 | Swin patch merging (neighbouring patches concatenated, then a linear layer) | ⚠️ |
| Distortion Perception Block input | Stage feature map | Features reshaped without reordering their axes, so spatial positions and channels get mixed | ⚠️ |
| Last parameter-generating layer | Same structure as the other four | Two plain linear layers | ⚠️ |
| Target-network activations | Not specified | Sigmoid after each of the first four layers | ➕ |

### 4.5 How the authors' code runs the 10 rounds

The paper says only that "10-round cross-validation is applied". The released code (`basiqa/train_multi.py`) does the following:

| Step | Authors' code | Our run |
| --- | --- | --- |
| Split per round | New random **80 / 20** split into a training file and a file named `_test.csv`; there is no third split | Random 80 / 5 / 15, with a separate held-out test file |
| Use of the `_test.csv` split | Loaded as the **validation** set, scored every 5,000 iterations | Validation only; the held-out test split is scored once, at the end |
| Score kept per round | Each metric's **best** validation value, possibly from different iterations | Final weights, tested once |
| Summary across rounds | **Median** of the 10 best validation values; no mean, standard deviation or confidence interval | One round so far |
| Models combined? | No: no pooling or ensembling of the 10 models | — |

**Consequences:**

- **There's no independent test.** The same split chooses the best checkpoint and provides the reported score, so the result is optimistic: it is the best of about 24 noisy checks.
- **The splits overlap.** The 10 random splits are drawn independently, so some images are evaluated in several rounds and others never. The 10 `divisions/` folds in the dataset download (produced by its `dataset_fetch.py`) overlap too: 232 images appear in no fold's test set.
- **The released pipeline doesn't run on the released data.** The split function writes scores under `opinion_score`, but the dataset loader reads only `meanOpinionScore`, so every score becomes NaN. The configs also point to a split source file (`score_list_new.csv`) that isn't distributed. We fixed both in our version.
- **The paper's numbers cannot be traced.** The paper does not say whether its figures are this median, a mean or a single round, and no training logs are released.

---

## 5. Inconsistencies within the paper

| Topic | Inconsistency |
| --- | --- |
| FTHNet-L definition | The text defines FTHNet-L as depths (2, 4, 6, 2), but its parameter count in Tables 1 and 3 (14.88 M) belongs to the (2, 2, 6, 2) model; (2, 4, 6, 2) with C = 64 has 15.28 M. The released weights are (2, 2, 6, 2), which we used. |
| Headline numbers | The abstract reports SRCC 0.9488 and PLCC 0.9423; Table 1 reports 0.9358 and 0.9442 for FTHNet-L. |
| Table 2 | Three rows that all describe the final model ("BTB", "with WSO", "Smooth L1") report two different results: 0.9358 / 0.9442 / 7.024 and 0.9345 / 0.9447 / 6.581. |
| MOS calculation | The paper defines the MOS as a weighted average, with three senior raters at weight 2/9 and three others at 1/9. In the released dataset, every image's MOS equals the plain average of its six scores, and no choice of three double-weighted raters reproduces the values. |
| Split order | Given as train / validation / test = 80 / 5 / 15 in one section and train / test / validation = 80 / 15 / 5 in another; both mean 5% validation and 15% test. |

---

## 6. Limitations and next steps

| Limitation | Possible next step | Cost |
| --- | --- | --- |
| One round instead of 10, so the result depends on one random split | Run the remaining 9 rounds, each tested on its own held-out split; report mean ± standard deviation, plus the median for comparison with the authors' code | ≈ 7 days of GPU time |
| Augmentation follows the code, not the paper's description | Retrain with vertical flips and a direct resize to 384 | ≈ 18 h per round |
| Random-crop testing makes every result slightly noisy | Use a deterministic evaluation (whole resized image, or fixed crops) | Small code change |
| Three-level classification and the external EyeQ test were not replicated | Map predicted scores to Good / Usable / Reject, and test on EyeQ | Hours; EyeQ must be downloaded |

---

## Appendices

### Appendix A: Configuration and code used

- **Training config:** [options/train/IQA/train_fthnet_paper_multi.yml](options/train/IQA/train_fthnet_paper_multi.yml)
- **Test config:** [options/test/test_fthnet_paper_holdout.yml](options/test/test_fthnet_paper_holdout.yml)
- **Split files** (train / validation / test): `experiments/FTHNet_L_paper/models/0_train.csv`, `0_test.csv`, `0_holdout.csv`
- **Tested weights:** final moving-average weights after 120,000 iterations, `0_net_g_latest.pth`

| Setting | Value |
| --- | --- |
| Model | `FTHNet4`, depths (2, 2, 6, 2), embedding dimension 64, heads (2, 4, 8, 16), window 12; 14,877,933 parameters |
| Optimizer | Adam, learning rate 5 × 10⁻⁵, β = (0.9, 0.99), no weight decay; hypernetwork at 0.1 × |
| Schedule | 1,000-iteration linear warm-up, then linear annealing to 0 at 120,000 iterations; batch 16 |
| Loss | Smooth L1 |
| Augmentation | Resize to 512, random 384 crop, random horizontal flip, ImageNet normalization |
| Validation | Every 5,000 iterations |

Code additions:

- `LinearAnnealingLR` ([basiqa/models/lr_scheduler.py](basiqa/models/lr_scheduler.py)): decays the learning rate linearly to 0.
- `test_ratio` ([basiqa/train_multi.py](basiqa/train_multi.py)): holds out a test split each round and saves it as `<round>_holdout.csv`.

### Appendix B: Released weights per fold

Released weights on each fold's test split from `datasets/FIQSDataset/divisions/` (449 images each, scores averaged per image):

| Fold | SRCC | PLCC | RMSE |
| :---: | :---: | :---: | :---: |
| 0 | 0.9631 | 0.9709 | 5.40 |
| 1 | 0.9651 | 0.9734 | 5.17 |
| 2 | 0.9615 | 0.9743 | 5.02 |
| 3 | 0.9632 | 0.9719 | 5.27 |
| 4 | 0.9588 | 0.9733 | 5.31 |
| 5 | 0.9558 | 0.9668 | 5.60 |
| 6 | 0.9670 | 0.9758 | 5.09 |
| 7 | 0.9666 | 0.9774 | 5.12 |
| 8 | 0.9660 | 0.9713 | 5.50 |
| 9 | 0.9692 | 0.9754 | 5.15 |

The training and validation parts of every fold give the same range (RMSE 4.9–5.7), so no fold stands out as unseen.

### Appendix C: Reproducing the results

```bash
# Train (set `round: 1` in the config for a single round)
python ./basiqa/train_multi.py -opt ./options/train/IQA/train_fthnet_paper_multi.yml

# Test the trained model on its held-out split
python ./basiqa/test.py -opt ./options/test/test_fthnet_paper_holdout.yml

# Test the released weights on the sample set
python ./basiqa/test.py -opt ./options/test/test_FTHNet.yml
```

Each training run draws a new random split. To reuse ours, set `dataset_random_fetch: false` and point the train and validation `csv_path` at `experiments/FTHNet_L_paper/models/0_train.csv` and `0_test.csv`.
