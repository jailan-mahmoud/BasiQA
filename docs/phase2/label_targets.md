# Strategy 6.2 target and Strategy 6.3 weights

Label file `datasets/FIQSDataset/meta_data.xlsx`, 2246 images. Copied scores (doc4-doc6 equal to the doc1-doc3 mean rounded up, label check 5) are removed: 4682 of 6738 doc4-doc6 scores. Independent scores per image: median 4, mean 3.92.

## 6.2: raters measured from the data

Additive rater model on the independent scores: score = image quality + rater bias + noise with a rater-specific SD. Bias is severity relative to the average rater (negative = harsher). Weight share = 1/SD^2, normalised over the six raters; 95% bootstrap intervals over images in brackets.

| Rater | Independent scores | Bias | Noise SD | Weight share | Noise SD if copies are kept |
| --- | :---: | :---: | :---: | :---: | :---: |
| doc1 | 2246 | +1.32 [+0.90, +1.71] | 6.85 [6.57, 7.13] | 20.9% [19.2%, 22.4%] | 6.50 |
| doc2 | 2246 | -0.68 [-1.03, -0.42] | 6.25 [5.91, 6.54] | 25.2% [23.1%, 27.7%] | 5.86 |
| doc3 | 2246 | -0.36 [-0.68, -0.05] | 6.72 [6.37, 6.96] | 21.8% [20.1%, 23.8%] | 6.09 |
| doc4 | 808 | -1.94 [-2.47, -1.27] | 9.33 [8.57, 10.03] | 11.3% [9.7%, 13.1%] | 6.05 |
| doc5 | 899 | +2.45 [+1.81, +3.13] | 11.46 [10.96, 11.94] | 7.5% [6.7%, 8.3%] | 7.47 |
| doc6 | 349 | -0.79 [-1.70, -0.08] | 8.60 [7.85, 9.41] | 13.3% [11.4%, 15.5%] | 2.89 |

The paper weights three "experienced" raters 2/9 and three others 1/9 (22.2% and 11.1% shares), but does not say which columns are which, and the released MOS uses equal weights (16.7% each, label check 1). Kept copies make doc4-doc6 look far more consistent than they are (last column), because a copy of the others' mean agrees with them by construction.

### Target against the released MOS

| Statistic | Value |
| --- | :---: |
| Correlation (Pearson / Spearman) | 0.9991 / 0.9988 |
| Mean difference (target - MOS) | -0.21 |
| Mean / 95th percentile / largest absolute difference | 0.63 / 2.00 / 6.16 |
| Images that change category (Good / Usable / Reject by score) | 2.3% |
| Target standard error, median (range) | 3.61 (3.14 - 3.81) |

## 6.3: agreement weights

Spread = SD of an image's bias-corrected independent scores. Weight 1 up to spread 2, falling linearly to 0.25 at 5; then scaled to average 1.

| Statistic | Observed | If every image were equally easy (rater noise only) |
| --- | :---: | :---: |
| Spread, median | 6.19 | 6.46 |
| Images with spread <= 2 (full weight) | 9.6% | 4.6% |
| Images with spread > 5 (lowest weight) | 61.7% | 68.1% |
| Spread SD across images | 3.47 | 3.15 |

- Effective number of training images under these weights: 1600 of 2246 (71%).
- Mean weight by category (MOS): Good 1.23, Usable 1.01, Reject 0.89.
- Correlation between spread and |target - MOS|: 0.54.

**Spread depends on the score level.** Raters agree on very poor and on good images and disagree in between, so the weights largely reweight score regions (which interacts with Strategy 6.4):

| MOS band | Images | Median spread | Mean weight | Independent scores (mean) |
| --- | :---: | :---: | :---: | :---: |
| 0-19 | 155 | 3.97 | 1.43 | 3.54 |
| 20-39 | 221 | 8.87 | 0.75 | 3.90 |
| 40-59 | 518 | 7.60 | 0.79 | 3.97 |
| 60-69 | 444 | 7.16 | 0.83 | 4.02 |
| 70-79 | 553 | 4.83 | 1.16 | 3.94 |
| 80-89 | 324 | 4.15 | 1.27 | 3.73 |
| 90-100 | 31 | 6.29 | 0.91 | 5.13 |

**Reading the first table.** If the observed spread distribution is close to the rater-noise-only one, most of an image's spread is chance from having only 3-6 raters, and the weights mostly reshuffle images at random. The gap between the two columns is the image-specific part the weighting can use.

![Spread and weights](label_targets_spread.png)
