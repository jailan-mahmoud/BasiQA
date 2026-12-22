# FQS label checks

Label file: `datasets/FIQSDataset/meta_data.xlsx`, 2246 images.

## 0. Dataset statistics against the paper

| Statistic | Release | Paper |
| --- | :---: | :---: |
| Images | 2246 | 2,246 |
| Good / Usable / Reject (qualityLevel) | 514 / 794 / 938 | 516 / 793 / 937 |
| Images with MOS > 90 | 25 | 15 |
| Per-image SD quartiles (n-1) | 2.76 / 4.75 / 6.97 | 2.52 / 4.34 / 6.37 |
| Per-image SD quartiles (n) | 2.52 / 4.34 / 6.36 | |
| Uncertainty of the 6-rater mean (median SD / sqrt 6) | 1.94 | ~1.8 (proposal) |

## 1. How the MOS was computed

| Candidate | Largest difference from MOS | Images matched exactly |
| --- | :---: | :---: |
| plain mean of the six scores | 0.0000 | 100.0% |
| best weighted mean (2/9 for doc3, doc4, doc6) | 2.8333 | 4.6% |

- MOS values that are whole multiples of 1/6: 100.0%; of 1/9: 56.4%.
- Non-integer individual scores: {'doc1': 1, 'doc2': 0, 'doc3': 0, 'doc4': 0, 'doc5': 0, 'doc6': 0}.

**Result:** the MOS is the plain mean of the six scores; no seniority weighting reproduces it.

## 2. Were the scores consensus-adjusted?

Independent scoring is simulated with each rater's own bias and noise level, estimated from the data (two-way additive model), 200 times. If raters discussed and adjusted large disagreements, the observed spread has a shorter tail than the simulation and category agreement is higher.

Two noise models: one noise level per rater, and one per rater and per 10-point band of the image mean (raters agree more on very poor and very good images).

| Statistic | Observed | Independent, constant noise (95% range) | Independent, noise by score band (95% range) |
| --- | :---: | :---: | :---: |
| Spread (SD), 25th percentile | 2.76 | 4.21 – 4.40 | 3.77 – 3.98 |
| Spread (SD), median | 4.75 | 5.45 – 5.62 | 5.14 – 5.35 |
| Spread (SD), 75th percentile | 6.97 | 6.74 – 6.99 | 6.73 – 7.02 |
| Spread (SD), 95th percentile | 11.32 | 8.78 – 9.20 | 9.37 – 9.88 |
| Largest max - min | 39.00 | 33.58 – 44.58 | 38.03 – 49.82 |
| Images with max - min > 20 | 22.2% | 15.8% – 19.3% | 17.5% – 20.4% |
| Images with max - min > 30 | 4.5% | 0.4% – 1.2% | 1.3% – 2.4% |
| All six in the same category | 50.8% | 44.0% – 46.9% | 46.3% – 49.3% |

- Excess kurtosis of the rater residuals: 2.74 (0 for normal noise; negative means a shorter tail, as a cap on disagreement would produce).
- The paper reports SD quartiles 2.52 / 4.34 / 6.37.

![Rater spread](rater_spread_vs_independent.png)

## 3. Do individual scores cluster on the class anchors?

With anchors 5 points apart and a fine adjustment of at most +-2, every whole score is reachable, so a pile-up on multiples of 5 means raters mostly kept the anchor value. Uniform use would put 20% on each remainder.

| Rater | On a multiple of 5 | rem 0 | rem 1 | rem 2 | rem 3 | rem 4 | p (uniform) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| doc1 | 28.5% | 28.5% | 16.2% | 18.6% | 17.1% | 19.6% | 1.1e-22 |
| doc2 | 33.0% | 33.0% | 14.9% | 16.2% | 20.2% | 15.8% | 4.6e-54 |
| doc3 | 31.8% | 31.8% | 15.3% | 16.7% | 19.1% | 17.0% | 3.1e-43 |
| doc4 | 32.1% | 32.1% | 15.8% | 18.0% | 19.7% | 14.5% | 6.9e-47 |
| doc5 | 22.5% | 22.5% | 19.3% | 21.2% | 20.1% | 16.9% | 4.9e-04 |
| doc6 | 19.0% | 19.0% | 20.1% | 21.6% | 20.4% | 18.9% | 2.4e-01 |

All raters: 27.8% of scores are multiples of 5 (20% expected without clustering).

![Individual scores](individual_score_histogram.png)

## 4. Do the stored labels match the scores?

Share of images where a label column equals the category implied by each score column:

|      | level1   | level2   | level3   |
|:-----|:---------|:---------|:---------|
| doc1 | 70.0%    | 69.7%    | 70.6%    |
| doc2 | 65.8%    | 70.3%    | 73.6%    |
| doc3 | 67.2%    | 71.2%    | 72.7%    |
| doc4 | 73.6%    | 74.5%    | 73.7%    |
| doc5 | 69.6%    | 88.3%    | 71.7%    |
| doc6 | 72.0%    | 75.7%    | 77.6%    |

**level1 paired with doc4:** 593 of 2246 images (26.4%) disagree; median distance of a mismatched score from the nearest boundary (59.5 / 79.5): 4.5 points.

| from doc4 score   |   Good |   Reject |   Usable |
|:------------------|-------:|---------:|---------:|
| Good              |    344 |        1 |       10 |
| Reject            |      3 |      702 |      202 |
| Usable            |    352 |       25 |      607 |

**level2 paired with doc5:** 263 of 2246 images (11.7%) disagree; median distance of a mismatched score from the nearest boundary (59.5 / 79.5): 3.5 points.

| from doc5 score   |   Good |   Reject |   Usable |
|:------------------|-------:|---------:|---------:|
| Good              |    440 |        4 |       37 |
| Reject            |      1 |      823 |       55 |
| Usable            |     74 |       92 |      720 |

**level3 paired with doc6:** 502 of 2246 images (22.4%) disagree; median distance of a mismatched score from the nearest boundary (59.5 / 79.5): 5.5 points.

| from doc6 score   |   Good |   Reject |   Usable |
|:------------------|-------:|---------:|---------:|
| Good              |    392 |        0 |       17 |
| Reject            |      1 |      792 |       73 |
| Usable            |     63 |      348 |      560 |

**qualityLevel vs the category of the MOS:** 347 mismatches (15.4%).

| from MOS   |   Good |   Reject |   Usable |
|:-----------|-------:|---------:|---------:|
| Good       |    350 |        0 |        5 |
| Reject     |      0 |      827 |       67 |
| Usable     |    164 |      111 |      722 |

**qualityLevel vs the majority of level1-3:** 99.7% agree.

## Raters (input to Strategy 6.2)

Bias: average amount a rater scores above (+) or below (-) the image mean. Noise: spread of a rater's scores around image mean + own bias. Agreement with the other five is leave-one-out.

| rater   |   bias vs mean (points) |   noise SD (points) |   PLCC with mean of other 5 |   SRCC with mean of other 5 |   RMSE to mean of other 5 |
|:--------|------------------------:|--------------------:|----------------------------:|----------------------------:|--------------------------:|
| doc1    |                   1.110 |               6.521 |                       0.945 |                       0.926 |                     7.265 |
| doc2    |                  -0.877 |               6.130 |                       0.953 |                       0.934 |                     6.796 |
| doc3    |                  -0.575 |               6.338 |                       0.951 |                       0.931 |                     6.975 |
| doc4    |                  -0.669 |               5.515 |                       0.959 |                       0.955 |                     6.093 |
| doc5    |                   1.016 |               6.931 |                       0.939 |                       0.915 |                     7.688 |
| doc6    |                  -0.005 |               3.794 |                       0.982 |                       0.980 |                     4.156 |
