# Phase 1 baseline: FTHNet-L over 10 rounds, with error bars

**Summary.** The replication matches the paper. On each round's held-out test images, FTHNet-L reaches
SRCC 0.944 ± 0.008, PLCC 0.948 ± 0.008 and RMSE 6.83 ± 0.53 (mean ± SD over 10 rounds). The paper
reports 0.936, 0.944 and 7.02, all inside our corrected 95% intervals.
Round 6's low score was confined to its validation split: it drew 9 of the dataset's hardest images
against 3.5 expected. Its held-out test score is normal.

Setup: the paper's protocol on 10 fixed 80 / 5 / 15 splits (1,798 train, 112 validation, 336 held-out
test per round), 120,000 iterations, EMA weights. Training settings are in [README.md](README.md) §2.
Each round is tested with its final weights on its own held-out images, which played no part in
training or in choosing a checkpoint. Input is 10 fixed crops (TenCrop of the 512 resize), averaged per
image.

## 1. Held-out test results

| Metric | Mean ± SD | Median | Range | 95% CI (corrected) | Paper |
| --- | :---: | :---: | :---: | :---: | :---: |
| SRCC | **0.9441 ± 0.0077** | 0.9434 | 0.9341 – 0.9567 | 0.9348 – 0.9534 | 0.9358 |
| PLCC | **0.9480 ± 0.0080** | 0.9505 | 0.9292 – 0.9553 | 0.9384 – 0.9577 | 0.9442 |
| RMSE | **6.834 ± 0.532** | 6.724 | 6.073 – 7.844 | 6.190 – 7.479 | 7.024 |

The corrected interval (Nadeau and Bengio) widens the usual t interval because the 10 training sets
overlap heavily; the plain t interval would understate the uncertainty. The paper's SRCC and PLCC sit at
the low end of our intervals and its RMSE inside, so our numbers are, if anything, slightly better. The
paper's figures come from the 112-image validation split (section 3), so this small edge is within what
that split's noise allows.

Per-round values: [baseline/test_final_per_round.csv](baseline/test_final_per_round.csv).

**Computed the authors' way.** The authors' code reports, for each round, the best validation value of
each metric at any of the 24 checks (each metric's best can come from a different checkpoint), then the
median over rounds. On our runs that gives SRCC 0.9387, PLCC 0.9506, RMSE 6.64, again matching the paper
(0.9358, 0.9442, 7.02). The comparison with the paper is the same either way.

**Crop-level metrics.** The authors' code pools all 10 crops instead of averaging them per image. Done
that way, our test numbers are SRCC 0.935 ± 0.007, PLCC 0.939 ± 0.008, RMSE 7.37 ± 0.48. Averaging the
crops is the better estimate of the model, and it is the one used for comparisons from here on. With
random crops, as the authors use, repeated evaluations of the same model vary by SD 0.001 in SRCC,
which is negligible.

**Differences between published methods.** The paper's Table 1 separates FTHNet-L from FTHNet-S by
0.0028 SRCC, from HyperIQA by 0.0007 and from GraphIQA by 0.0078. Our round-to-round SD is 0.0077, so
none of those gaps is larger than the variation of one model across random splits. Only the gaps to
SaTQA (2.8 SD) and BRISQUE (4.4 SD) stand out. Single-split comparisons on FQS cannot rank the neural
models.

![Validation and held-out test per round](baseline/val_vs_test.png)

## 2. Best-validation checkpoint vs final weights

Each round also kept the checkpoint with the best validation PRsum (SRCC + PLCC). These peaked between
35,000 and 105,000 iterations (median 52,500). On the held-out test the two are indistinguishable:

| Metric | Best checkpoint − final, mean over rounds | Best better in | Paired t |
| --- | :---: | :---: | :---: |
| SRCC | −0.0002 | 5 / 10 | p = 0.86 |
| PLCC | +0.0000 | 4 / 10 | p = 0.98 |
| RMSE | −0.014 | 7 / 10 | p = 0.79 |

The validation peak is a selection effect: with 112 images, the highest of 24 noisy checks is
optimistic, and it does not carry over to new images. **Decision: report final weights.** Training past
the validation peak does not hurt either, so the full schedule is safe. Whether a shorter schedule (with
the learning rate annealed over fewer iterations) does as well is a separate question, tested before
the strategies.

Per-round values: [baseline/test_best_per_round.csv](baseline/test_best_per_round.csv).

## 3. The validation split is too small to rank rounds

Scoring each round's 112 validation images with the same final weights and fixed crops
([baseline/validation_per_round.csv](baseline/validation_per_round.csv)):

| | Validation (112 images) | Held-out test (336 images) |
| --- | :---: | :---: |
| SD of SRCC across rounds | 0.031 | 0.008 |
| SD of RMSE across rounds | 0.84 | 0.53 |
| Rank agreement with the other split (Spearman r, SRCC) | 0.05 | |

A round's validation score says almost nothing about its test score (chart above). Validation SRCC varies
four times more than test SRCC, mostly because of which images each small split happens to draw.

**Consequences.** The paper's numbers rest on this split, so a published FTHNet-L figure from one split
varies by an SD of about 0.03 SRCC from split to split, far more than the third decimal the tables
suggest. The paper's median over 10 rounds narrows this, but the paper gives no spread. For this thesis, every
strategy is compared on the held-out test images, paired round by round, and validation is used only to
monitor training.

## 4. Round 6

Round 6 scored SRCC 0.844 and RMSE 9.14 on validation, far below every other round (0.915–0.952).
Training was normal: its loss fell just like round 5's, and its log has no errors. Its held-out test
score is ordinary (SRCC 0.937, PLCC 0.949, RMSE 6.29, the second-best RMSE of the 10). The cause is which images its
validation split drew.

**A few images cause the damage.** Round 6 has 9 validation images with an error above 20 points; the
other rounds have 0–3. Dropping its 5 worst images lifts validation SRCC from 0.844 to 0.892, and
dropping 10 lifts it to 0.918.

**The images are hard for every model, not just round 6's.** Most of these images were in other rounds'
held-out test splits, scored by models trained on different data. Those models make the same errors:

| Image | MOS | Round 6 prediction | Other rounds' predictions (held out) | Six rater scores |
| --- | :---: | :---: | --- | --- |
| 05862 | 27.7 | 55 | r1: 55 | 37 24 46 19 19 21 |
| 01787 | 19.7 | 46 | r0: 47, r8: 43 | 23 20 15 20 20 20 |
| 04884 | 55.0 | 80 | (never held out) | 67 55 56 40 56 56 |
| 05721 | 54.5 | 79 | r3: 80, r7: 76 | 68 65 57 33 33 71 |
| 04840 | 51.3 | 76 | r3: 76 | 50 58 50 37 63 50 |
| 01864 | 65.8 | 44 | r1: 46, r3: 47, r4: 44 | 54 71 72 66 66 66 |
| 02547 | 27.7 | 49 | r0: 38, r9: 41 | 32 20 30 28 28 28 |
| 09975 | 41.8 | 62 | r1: 61, r9: 60 | 27 40 39 50 59 36 |
| 05191 | 64.2 | 44 | r1: 46, r3: 47 | 55 57 69 64 71 69 |
| 06960 | 49.8 | 67 | (never held out) | 70 63 67 31 31 37 |

**Round 6 drew an unusual share of them.** Call an image *hard* if its mean absolute error, over the
rounds where it was held out, exceeds 15 points: 75 of the 1,796 images that were ever held out (4.2%).
A random 112-image validation split should contain about 3.5 of them. Round 6's contains 9. That happens
by chance with probability 0.0075 for a given split, or about 7% for at least one of 10 splits. Round 8,
the next-lowest on validation (SRCC 0.915), drew 8 (p = 0.035). Rounds 4 and 5, two of the three highest, drew 1 each.

**What makes an image hard.** Two things. First, the model over-predicts poor images: 56 of the 75 hard
images are scored too high. Second, the raters disagree more on them (mean range 17.2 points against
14.3). Several of the worst images split the raters into two camps, such as 05721 (68, 65, 57, 71 against
33, 33) and 06960 (70, 63, 67 against 31, 31, 37), so the mean lands where none of the raters put it.
Others, such as 01787 (all six raters near 20, predicted 46), are plain model errors on poor images.

**For the report of results.** Round 6 is a real draw from the protocol, not a failed run, and it stays
in. It shows why the median alone (as the paper reports) is not enough: the median hides it, the mean
and SD of the validation scores do not. The held-out test, three times larger, is not thrown off by it.

## 5. Errors grow as quality falls

Mean error and RMSE on held-out images, by MOS band (each image averaged over the rounds it was held out):

| MOS band | Images | Mean error (prediction − MOS) | RMSE |
| --- | :---: | :---: | :---: |
| 0 – 20 | 126 | +6.5 | 10.2 |
| 20 – 40 | 186 | +3.0 | 9.7 |
| 40 – 60 | 404 | +1.6 | 7.4 |
| 60 – 80 | 800 | −0.7 | 5.4 |
| 80 – 100 | 280 | −1.4 | 3.2 |

The model pulls predictions toward the middle-high range where most training images lie. Poor images
(MOS under 40) are 17% of the data but carry the largest errors, and the RMSE of 6.8 hides an error of
about 10 points on exactly the images where a quality score matters most clinically. This is the
imbalance Strategy 6.4 targets, and RMSE by band is worth reporting for every strategy.

## 6. A new label finding: many doc4–doc6 scores are copies of the doc1–doc3 mean

Raters doc4, doc5 and doc6 give exactly the same score far more often than any other pair (doc4 = doc5
50.2%, doc4 = doc6 61.8%, doc5 = doc6 58.5%, all three 45.4%; pairs involving doc1, doc2 or doc3 match
6.2–11.9% of the time). Looking closer, the shared score is not a joint opinion. It is **the mean of
doc1–doc3, rounded up**:

| Rater | Score equals the rounded-up mean of the other three in its group |
| --- | :---: |
| doc4 (mean of doc1–doc3) | 64.0% |
| doc5 (mean of doc1–doc3) | 60.0% |
| doc6 (mean of doc1–doc3) | 84.5% |
| doc1, doc2, doc3 (best possible choice of three other raters) | 8.1–10.1% (chance) |

When doc4–doc6 all agree, their score is that rounded mean on 99.2% of images. The copies appear across
the file up to about image 1950 and are almost absent in the last ~300 images. The most likely
explanation is that missing ratings were filled with the mean of the first three raters. That is a guess
until the dataset authors confirm it.

Consequences:

- The median image has **4 independent scores, not 6**, and 45% of images have only 3. On those, the
  MOS equals the mean of doc1–doc3 to within 0.33 points. The label noise is about 3.4 points (SD), not
  the 2.7 that six independent raters would give.
- **Label check 2 is corrected.** Its six-rater test was distorted by the copies. On the three
  independent raters, the spread matches independent scoring, so there is still no sign of consensus
  adjustment ([label_checks.md](label_checks.md), check 5b).
- **The rater profile changes.** doc6 looked by far the most consistent rater only because most of its
  scores are copies. On their own scores, doc4–doc6 look noisier than doc1–doc3.
- **Strategies 6.2 and 6.3** must drop copied scores before weighting raters or using their
  disagreement; with copies included, both would mostly learn the copying rule.
- It does not change the baseline numbers above: the model is trained and tested on the MOS as
  released, the same as the paper.

The full analysis is check 5 in [label_checks.md](label_checks.md), produced by
[tools/label_checks.py](../../tools/label_checks.py).

## Reproducing

```bash
python tools/evaluate_rounds.py --exp "experiments/FTHNet_L_baseline_r{r}" --rounds 0-9 \
    --opt options/train/IQA/train_fthnet_baseline.yml --out results/phase1_baseline/latest --random_repeats 3
python tools/evaluate_rounds.py ... --checkpoint best --out results/phase1_baseline/best
python tools/predict_validation.py --exp "experiments/FTHNet_L_baseline_r{r}" --rounds 0-9 \
    --opt options/train/IQA/train_fthnet_baseline.yml --out results/phase1_baseline/validation
uv run --no-project --with pandas --with scipy --with openpyxl --with matplotlib python tools/analyse_baseline.py
```

Trained 22–28 December 2026 on the local RTX 4050 (about 13.4 h per round). Round 0 was resumed at
iteration 20,000 to add best-checkpoint saving, and round 1 was resumed twice (a pause, and a GPU fault
after a system suspend). Resuming restores weights, EMA weights, optimiser and schedule; only the data
order after the resume differs.
