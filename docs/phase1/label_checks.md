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

Raters: doc1, doc2, doc3, doc4, doc5, doc6. Independent scoring is simulated with each rater's own bias and noise level, estimated from the data (two-way additive model), 200 times. If raters discussed and adjusted large disagreements, the observed spread has a shorter tail than the simulation and category agreement is higher.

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
| All 6 in the same category | 50.8% | 44.0% – 46.9% | 46.3% – 49.3% |

- Excess kurtosis of the rater residuals: 2.74 (0 for normal noise; negative means a shorter tail, as a cap on disagreement would produce).
- The paper reports SD quartiles 2.52 / 4.34 / 6.37.

**Caution:** check 5 finds that many doc4-doc6 scores are copied from the doc1-doc3 mean, which makes six-rater agreement look tighter than it is. Check 5 repeats this test on the independent raters only.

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

## 5. Are some scores copied from other raters?

Independent raters on a 0-100 scale rarely give exactly the same score. Share of images where two raters give the identical score:

|      | doc1   | doc2   | doc3   | doc4   | doc5   | doc6   |
|:-----|:-------|:-------|:-------|:-------|:-------|:-------|
| doc1 | 100.0% | 6.4%   | 6.2%   | 9.5%   | 9.1%   | 11.1%  |
| doc2 | 6.4%   | 100.0% | 6.8%   | 8.9%   | 8.0%   | 10.5%  |
| doc3 | 6.2%   | 6.8%   | 100.0% | 8.2%   | 7.3%   | 11.9%  |
| doc4 | 9.5%   | 8.9%   | 8.2%   | 100.0% | 50.2%  | 61.8%  |
| doc5 | 9.1%   | 8.0%   | 7.3%   | 50.2%  | 100.0% | 58.5%  |
| doc6 | 11.1%  | 10.5%  | 11.9%  | 61.8%  | 58.5%  | 100.0% |

For each rater, the share of images where its score equals the mean of three other raters, rounded down, rounded or rounded up (best combination shown):

| Rater | Mean of | Rule | Images matched |
| --- | --- | --- | :---: |
| doc1 | doc2, doc3, doc6 | rounded up | 10.1% |
| doc2 | doc1, doc3, doc6 | rounded up | 9.5% |
| doc3 | doc1, doc2, doc6 | rounded up | 8.1% |
| doc4 | doc1, doc2, doc3 | rounded up | 64.0% |
| doc5 | doc1, doc2, doc3 | rounded up | 60.0% |
| doc6 | doc1, doc2, doc3 | rounded up | 84.5% |

For raters not copying anyone the best rule matches at most 10.1% of images, which is the chance level. **doc4, doc5, doc6** match the rounded up mean of **doc1, doc2, doc3** far more often. A score counts as copied below when it equals that rounded mean; a few of these are genuine scores that match by chance.

- When doc4, doc5, doc6 all give the same score (45.4% of images), it equals the rounded up mean of doc1, doc2, doc3 on 99.2% of them.
- Copied scores per image: 0: 270 images (12.0%), 1: 282 images (12.6%), 2: 682 images (30.4%), 3: 1012 images (45.1%).
- Independent scores per image: median 4, mean 3.92 (of 6).

Share of copied scores per block of 150 images, in file order:

|           | doc4   | doc5   | doc6   |
|:----------|:-------|:-------|:-------|
| 0-149     | 42%    | 32%    | 81%    |
| 150-299   | 69%    | 44%    | 93%    |
| 300-449   | 77%    | 46%    | 97%    |
| 450-599   | 65%    | 49%    | 95%    |
| 600-749   | 77%    | 67%    | 95%    |
| 750-899   | 90%    | 77%    | 99%    |
| 900-1049  | 87%    | 82%    | 97%    |
| 1050-1199 | 80%    | 91%    | 97%    |
| 1200-1349 | 72%    | 97%    | 97%    |
| 1350-1499 | 81%    | 93%    | 98%    |
| 1500-1649 | 73%    | 81%    | 97%    |
| 1650-1799 | 85%    | 73%    | 97%    |
| 1800-1949 | 55%    | 59%    | 71%    |
| 1950-2099 | 5%     | 4%     | 47%    |
| 2100-2245 | 3%     | 4%     | 5%     |

![Copied scores](copied_scores_by_position.png)

Noise SD of each rater, estimated from its difference to the mean of the independent raters (doc1, doc2, doc3; for those three, the mean of the other two) with that mean's own noise removed:

| rater   | copied scores   |   own scores |   noise SD, all scores |   noise SD, own scores only |
|:--------|:----------------|-------------:|-----------------------:|----------------------------:|
| doc1    | 0.0%            |         2246 |                   6.75 |                        6.75 |
| doc2    | 0.0%            |         2246 |                   6.36 |                        6.36 |
| doc3    | 0.0%            |         2246 |                   6.73 |                        6.73 |
| doc4    | 64.0%           |          808 |                   4.97 |                        9.53 |
| doc5    | 60.0%           |          899 |                   6.93 |                       11.81 |
| doc6    | 84.5%           |          349 |                   0.00 |                        8.37 |

Two caveats on the last column: the own scores of the copying raters come from the images where they did not copy, which may not be a random subset; and dropping every score equal to the rounded mean also drops the genuine ones that match it by chance, which removes small differences and pushes the estimate up somewhat.

**Label uncertainty.** One independent rater has a noise SD of about 6.6 points (from doc1, doc2, doc3). Six independent scores would give the MOS an SD of 2.7. Each copy instead adds weight to doc1, doc2, doc3, so with the copies the MOS SD is about 3.4 for the median image and up to 3.8 for images with 3 copies, where the MOS is within 0.33 points of the mean of doc1, doc2, doc3. (Assumes every independent rater has the same noise; the own-score estimates above suggest the copying raters are noisier.)

### 5b. Check 2 repeated on the independent raters (doc1, doc2, doc3)

Raters: doc1, doc2, doc3. Independent scoring is simulated with each rater's own bias and noise level, estimated from the data (two-way additive model), 200 times. If raters discussed and adjusted large disagreements, the observed spread has a shorter tail than the simulation and category agreement is higher.

Two noise models: one noise level per rater, and one per rater and per 10-point band of the image mean (raters agree more on very poor and very good images).

| Statistic | Observed | Independent, constant noise (95% range) | Independent, noise by score band (95% range) |
| --- | :---: | :---: | :---: |
| Spread (SD), 25th percentile | 3.06 | 3.39 – 3.69 | 3.11 – 3.36 |
| Spread (SD), median | 5.29 | 5.37 – 5.67 | 5.06 – 5.38 |
| Spread (SD), 75th percentile | 8.14 | 7.61 – 7.99 | 7.47 – 7.84 |
| Spread (SD), 95th percentile | 11.93 | 11.09 – 11.84 | 11.54 – 12.46 |
| Largest max - min | 31.00 | 32.84 – 43.18 | 36.18 – 49.61 |
| Images with max - min > 20 | 9.6% | 7.2% – 9.6% | 8.1% – 10.6% |
| Images with max - min > 30 | 0.0% | 0.2% – 0.7% | 0.5% – 1.2% |
| All 3 in the same category | 59.9% | 57.4% – 60.7% | 59.1% – 62.2% |

- Excess kurtosis of the rater residuals: 0.12 (0 for normal noise; negative means a shorter tail, as a cap on disagreement would produce).
- The paper reports SD quartiles 2.52 / 4.34 / 6.37.

![Rater spread](rater_spread_independent_raters.png)

## Raters (input to Strategy 6.2)

**Caution:** computed on all scores, copies included (check 5). The low noise of doc6 in particular comes from its copied scores; check 5 gives the noise on each rater's own scores.

Bias: average amount a rater scores above (+) or below (-) the image mean. Noise: spread of a rater's scores around image mean + own bias. Agreement with the other five is leave-one-out.

| rater   |   bias vs mean (points) |   noise SD (points) |   PLCC with mean of other 5 |   SRCC with mean of other 5 |   RMSE to mean of other 5 |
|:--------|------------------------:|--------------------:|----------------------------:|----------------------------:|--------------------------:|
| doc1    |                   1.110 |               6.521 |                       0.945 |                       0.926 |                     7.265 |
| doc2    |                  -0.877 |               6.130 |                       0.953 |                       0.934 |                     6.796 |
| doc3    |                  -0.575 |               6.338 |                       0.951 |                       0.931 |                     6.975 |
| doc4    |                  -0.669 |               5.515 |                       0.959 |                       0.955 |                     6.093 |
| doc5    |                   1.016 |               6.931 |                       0.939 |                       0.915 |                     7.688 |
| doc6    |                  -0.005 |               3.794 |                       0.982 |                       0.980 |                     4.156 |
