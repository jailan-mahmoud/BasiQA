# Phase 1: baseline with error bars, ensemble question, label checks

Proposal, section 9, months 1–3: *set up the environment, reproduce the original model, resolve the
single-model versus ensemble comparison, run the label checks.* Output: *a baseline matching the paper,
with error bars.*

| Task | Status |
| --- | --- |
| Environment | ✅ Done (below) |
| Single model vs ensemble | ✅ Resolved from the code: the paper's numbers come from single models |
| Label checks (proposal 5.2) | ✅ Done: [label_checks.md](label_checks.md). Check 5 (copied scores) added 29 Dec; it corrects check 2 |
| 10-round baseline | ✅ Done: 10 rounds trained 22–28 Dec 2026 on the local GPU |
| Error-bar summary | ✅ Done: [baseline_results.md](baseline_results.md). Held-out test SRCC 0.944 ± 0.008, PLCC 0.948 ± 0.008, RMSE 6.83 ± 0.53 (paper 0.936 / 0.944 / 7.02) |

---

## 1. Environment

| | |
| --- | --- |
| Machine | RTX 4050 Laptop (6 GB), 20 CPU threads, 23 GB RAM |
| Python env | conda `basiqa`, Python 3.10, PyTorch 2.11 (CUDA 13.0), requirements.txt |
| SoftPool | Built from <https://github.com/alexandrosstergiou/SoftPool> with `cuda-nvcc` 13.0 from conda (`nvidia/label/cuda-13.0.0`) |
| Dataset | FQS from figshare (doi:10.6084/m9.figshare.28129847), 9.74 GB zip, in `datasets/FIQSDataset/` |
| Image cache | `datasets/FIQSDataset/images_512/` (529 MB), made by [tools/cache_resized.py](../../tools/cache_resized.py) |
| Speed | 0.415 s per iteration at batch 16, so about 13.6 h per 120,000-iteration round; 4.3 GB GPU memory |

The dataset release, checked on download:

- `images/`: 2,246 PNGs at 1024 × 1024. (USAGE.md calls them "384-px"; they are not.)
- `full_size_images/`: 2,246 PNGs at 1944 × 1942, not square. This matters for Strategy 6.1.
- `meta_data.xlsx`: per image, six rater scores `doc1`–`doc6`, three rater labels `level1`–`level3`
  (0 Good, 1 Usable, 2 Reject), `qualityLevel` and `meanOpinionScore`.

The 512 cache is exact. The loader resizes every image to 512 × 512 before cropping, and PIL returns an
unchanged copy for a same-size resize, so the network sees identical pixels. The tool checks this on
every run. The cache removes the 1024-pixel decode from each step and makes the dataset small enough
for Kaggle.

## 2. How the baseline is run

The training settings are the paper's, unchanged from
[train_fthnet_paper_multi.yml](../../options/train/IQA/train_fthnet_paper_multi.yml), which matched the
paper in the earlier one-round replication ([REPLICATION_REPORT.md](../../REPLICATION_REPORT.md)).
What changes is how the 10 rounds are organized
([train_fthnet_baseline.yml](../../options/train/IQA/train_fthnet_baseline.yml)):

| Change | Why |
| --- | --- |
| **10 fixed splits**, drawn once with seed 2026 ([tools/make_splits.py](../../tools/make_splits.py)) into [splits/fqs_seed2026/](../../splits/fqs_seed2026/) | Every later strategy trains and tests on exactly these images, so each improvement is a paired comparison, round by round. A resumed round keeps its split. |
| **One round per job** (`round_ids=[k]`) | Rounds can run in parallel on different machines (local GPU, Kaggle). |
| **Seed per round** (2026 + k) | A round gives the same run whether it is trained alone or after others. |
| **Resumable checkpoints** every 5,000 iterations, newest only | Kaggle stops sessions at 12 h. Resuming was broken in the released code: it looked for `net_g_<iter>.pth`, but the code saves `<round>_net_g_<iter>.pth`. Fixed in [basiqa/train_multi.py](../../basiqa/train_multi.py). |
| **Best-validation checkpoint** `<round>_net_g_best.pth`, kept beside the regular ones | Allows a third result: the checkpoint with the best validation PRsum (SRCC + PLCC), scored on the held-out split. The authors' `save_best` mode is not used, because it replaces the regular checkpoints and so breaks resuming. |
| **Validation history** in `experiments/<name>/val_history.csv` | Rebuilds the authors' summary statistic (below) even across resumed sessions. |
| **Fixed ten-crop test input** (`fixed_crops: true`): 4 corners + centre, then mirrored, at 512 scale | The authors test on 10 *random* crops; in the earlier run, re-testing the same model moved SRCC by up to 0.007, the size of the published gaps between methods. |

Split sizes per round: 1,798 train, 112 validation, 336 test. Because the splits are random, as in the
paper, 450 images (20%) are in no test split and 119 are in four or more.

**Commands:**

```bash
tools/run_round_local.sh 0                        # train or resume round 0, detached; log in experiments/
tools/run_rounds_queue.sh 1 9                     # rounds 1–9 back to back, detached; skips finished rounds
python3 tools/watch_training.py                   # live progress bars read from the logs (Ctrl+C to quit)
python tools/evaluate_rounds.py --exp "experiments/FTHNet_L_baseline_r{r}" --rounds 0-9 \
    --opt options/train/IQA/train_fthnet_baseline.yml --out results/phase1_baseline --random_repeats 3
```

The queue waits for a running job first if `WAIT_PID=<pid>` is set, resumes an interrupted round, and
stops at the first round that ends without its final checkpoint. Its log is
`experiments/FTHNet_L_baseline_queue.log`. After a reboot, rerun the same command.

On Kaggle (not used for the baseline, see §5): [kaggle/fthnet_baseline_round.ipynb](../../kaggle/fthnet_baseline_round.ipynb),
one round per run, resuming from the previous run's output.

### What the summary reports

For each round, the final EMA weights are tested on the round's held-out split. The summary
([tools/evaluate_rounds.py](../../tools/evaluate_rounds.py)) reports:

- **Image-level** SRCC / PLCC / RMSE (mean of the 10 crops per image): the primary numbers.
- **Crop-level** metrics (all 10 × N predictions pooled), which is how the authors' code computes them.
- Across rounds: mean ± SD, median, range, a plain 95% t interval, and the **Nadeau–Bengio corrected**
  interval. The correction widens the variance by (1/k + n_test/n_train) because random splits share
  training images; the plain interval is too narrow.
- A bootstrap 95% interval over the test images of each round.
- With `--checkpoint best`, the same report for the best-validation checkpoints. Comparing it with the
  final weights shows whether choosing a checkpoint on 112 validation images helps.
- **The authors' statistic, from the same runs:** the best validation value of each metric in each round
  (at any of the 24 checks), then the median over rounds. It is optimistic, because the validation split
  both picks the value and reports it. Putting it next to the held-out test mean shows how much of the
  paper's number comes from that choice.
- **Published gaps against the round-to-round SD:** each gap in the paper's Table 1 (FTHNet-L vs
  FTHNet-S, HyperIQA, …) divided by our SD, to show which differences exceed random variation.
- With `--random_repeats`, the authors' random-crop evaluation repeated, to measure its noise.

## 3. Single model or ensemble?

The proposal (section 5.1) says the authors' evaluation script averages the predictions of all ten
cross-validation models into one ensemble. **The code does not do that.**

- The averaging script, [tools/result_combine.py](../../tools/result_combine.py), cuts a prediction file
  into 10 consecutive blocks and averages them (its variable is named `fold = 10`).
- Those blocks are not models. With `augment_ratio: 10`, `ScoreImageDataset3` repeats the image list
  10 times, and each copy gets a different random crop. A prediction file from one model therefore holds
  10 blocks of the same images: the script averages **10 crops of one model**, which is test-time
  augmentation.
- `basiqa/train_multi.py` keeps each round's best validation values and reports their median. No step
  pools the 10 models (REPLICATION_REPORT.md, section 4.5).

**Conclusion:** the published numbers are single-model numbers, so they can be compared directly with a
single model per round. The proposal's section 5.1 should be corrected.

**A 10-model ensemble cannot be tested on FQS.** With random splits every image is in the training
split of most other rounds, so no FQS image is unseen by all 10 models. An ensemble can only be tested
on an external set (EyeQ, DeepDRiD, DRIMDB). That belongs with the external testing in months 8–10 and
costs no extra training, since the 10 baseline models are reused.

## 4. Label checks

Full report: [label_checks.md](label_checks.md) ([tools/label_checks.py](../../tools/label_checks.py)).

| Check | Result | Consequence |
| --- | --- | --- |
| Paper's statistics | Spread quartiles match exactly (2.52 / 4.34 / 6.36) when the SD divides by n. Class counts differ by 1–2 (514 / 794 / 938). **25** images score above 90, not 15. | Small errors in the paper; the proposal's "15 images above 90" (section 6.4) should read 25. |
| 1. MOS aggregation | The MOS is the **plain mean** of the six scores for 100% of images. No choice of three double-weighted raters fits (best: 4.6% of images). | The seniority weighting the paper describes was not applied. Strategy 6.2 starts from a plain mean, not a seniority-weighted one. |
| 2. Consensus adjustment | **Corrected by check 5.** On all six raters the test showed a longer tail of disagreement than independent scoring, but that comparison is distorted by copied scores (check 5). On the three independent raters (doc1–doc3) the spread matches independent scoring (median SD 5.29, expected 5.06–5.67; residuals close to normal). The one hint of a cap: no image has doc1–doc3 more than 30 points apart, against 0.2–1.2% (about 5–25 images) expected. | No sign that doc1–doc3 discussed their scores, so their disagreement is a genuine signal for Strategies 6.2 and 6.3. The six-rater disagreement is not: copies shrink it. |
| 3. Anchor clustering | Mild: 27.8% of scores fall on multiples of 5 (20% without clustering). doc6 shows none, and doc5 little, because most of their scores are copied means (check 5). | Raters used the ±2 fine adjustment most of the time. Score resolution is about 1 point, not 5, so the label floor is the rater noise (SD of the MOS about 3.4 once copied scores are accounted for, check 5), not 5-point steps. |
| 4. Labels vs scores | Only **three** label columns exist. Only `level2` matches a rater's scores well (doc5, 88%); `level1` and `level3` match no rater's scores above 78%. `qualityLevel` is the majority of the three labels (99.7%) and **disagrees with the category of the MOS for 15.4% of images**, mostly MOS-Usable images labelled Good (164) or Reject (111). | The three-class labels follow a different judgement than the score thresholds 80 / 60. Mapping even perfect score predictions to classes would top out near 85% agreement with `qualityLevel`. This matters for the paper's three-class results and for the thresholds in section 8. |
| 5. Copied scores | Many doc4–doc6 scores are **the mean of doc1–doc3 rounded up**: 64%, 60% and 85% of their scores, against 8–10% for the same rule on doc1–doc3 (chance). When doc4–doc6 agree (45% of images) their score is that rounded mean 99% of the time. Copies run through the file up to about image 1950; the last ~300 images are almost free of them. The median image has **4 independent scores, not 6**; 45% of images have only 3, and their MOS is the mean of doc1–doc3 to within 0.33. | The MOS is noisier than six raters suggest (SD about 3.4 instead of 2.7) and leans on doc1–doc3. Strategies 6.2 and 6.3 must drop copied scores before weighting raters or using their disagreement. Likely cause: missing ratings filled with the mean of doc1–doc3. To confirm with the dataset authors. |

**Preview for Strategy 6.2.** The earlier reading, that doc6 is by far the most consistent rater, was an artifact: 85% of doc6's scores are copies of the doc1–doc3 mean, which naturally tracks the other raters closely. Measured on their own scores only, doc4–doc6 look *noisier* than doc1–doc3 (noise SD 8.4–11.8 against 6.4–6.8), with the caveats in check 5. Biases are within ±1.1 points. A data-derived weighting still has something to find, but it has to work from independent scores only.

## 5. Compute plan

One round takes about 13.5 h on the local GPU, so all 10 rounds run there back to back: round 0 started
22 Dec 2026 and round 9 should finish about 28 Dec. The laptop must stay on, plugged in and awake (lid
open) until then.

Kaggle was the original plan for rounds 7–9 but would finish last. Its T4 is slower than the local GPU
(roughly 20–25 h a round), and 30 GPU-hours a week with 12-hour sessions allow about one round a week,
so three rounds would take about three weeks. Kaggle has no paid tier. Colab's free tier disconnects
unpredictably and has no background runs. A paid Colab A100 (Pro or Pro+ compute units) would run a
round in an estimated 3–4 h, saving only about two days here; it becomes worth it for later phases that
need several more sets of 10 rounds. The Kaggle notebook stays as a fallback; resuming works, so a
cut-off session loses at most 5,000 iterations.

**Schedule.** Months 1–3 ended in November. Finishing the baseline in about a week keeps Strategy 6.1
(months 4–5) inside January. Later strategies are compared on the same 10 splits, but they may not need
all 10 rounds of 120,000 iterations each. Validation plateaued after about 30,000 iterations in the
earlier run, so a shorter schedule, applied equally to the baseline and each strategy, is an option to
decide on once the 10 full rounds show the variance.
