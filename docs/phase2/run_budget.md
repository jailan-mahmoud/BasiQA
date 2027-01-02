# Phase 2 run budget: training length and number of rounds

Phase 2 must fit before the **results freeze at the end of February** (proposal section 9): about 60
days from 30 Dec 2026, on one RTX 4050 laptop GPU. Before the freeze it covers Strategies 6.1
(full-resolution patches) and 6.5 (pretrained weights), then 6.2 (measured expert target) and 6.3
(agreement weighting). The baseline schedule of 10 rounds × 120,000 iterations takes **134 GPU-hours
(5.6 days) per strategy**. This note works out where that can be cut without losing the ability to
show an improvement.

All numbers come from the 10-round baseline and are reproduced by
[tools/run_budget.py](../../tools/run_budget.py).

> **Update, 1 Jan 2027: reference baseline changed.** Phase 2 strategies are compared against the
> paper's full-length **120k baseline** (the Phase 1 runs), not a 60k re-run. The 60k re-run stopped
> after 3 rounds and is not used. Strategies still train for 60k iterations: the shorter schedule can
> only work against them, so a gain over the 120k baseline cannot come from extra training. The
> 60k-vs-120k checks in the sections below are superseded; the rest (round count, detectable
> difference, the corrected test) still applies. Comparisons are run with
> [tools/compare_rounds.py](../../tools/compare_rounds.py).

**Recommendation in short:**

- Train for **60,000 iterations** instead of 120,000, after confirming it with a 60k re-run of the
  baseline.
- Keep **10 rounds** for any reported result.
- Use 5-round screens (rounds 0–4, extended to 10 if promising) only for go/no-go decisions.

This brings one strategy down to 67 GPU-hours (2.8 days), and the pre-freeze plan to about 21 GPU-days
out of 60.

## 1. How long to train

![Validation error by iteration](validation_vs_iteration.png)

The validation error stops improving by about 30,000 iterations, and the last 60,000 iterations add
nothing. The table pairs each round with its own value at 120k, so differences between rounds cancel:

| Iteration | Validation SRCC (mean of 10) | Change vs 120k (95% CI) | Validation RMSE (mean of 10) | Change vs 120k (95% CI) |
| ---: | :---: | :---: | :---: | :---: |
| 10,000 | 0.869 | −0.056 (−0.115 to +0.003) | 8.96 | +1.83 (+0.24 to +3.41) |
| 20,000 | 0.922 | −0.004 (−0.008 to +0.001) | 7.21 | +0.08 (−0.21 to +0.36) |
| 30,000 | 0.925 | −0.000 (−0.003 to +0.003) | 7.14 | +0.01 (−0.22 to +0.24) |
| 40,000 | 0.927 | +0.002 (−0.001 to +0.005) | 7.02 | −0.12 (−0.29 to +0.06) |
| 60,000 | 0.927 | +0.002 (+0.001 to +0.004) | 7.01 | −0.12 (−0.23 to −0.01) |
| 80,000 | 0.925 | +0.000 (−0.002 to +0.002) | 7.11 | −0.03 (−0.11 to +0.06) |
| 120,000 | 0.925 | 0 | 7.13 | 0 |

The weights at 40k–60k are, if anything, slightly better than at 120k. The test set agrees: the
best-validation checkpoints, saved at 35k–105k (median 52k), score the same as the final weights on the
held-out test images (RMSE difference −0.01 on average, SD 0.16 across rounds).

Two caveats point to 60k rather than 40k:

- **The weights at 40k were still training at a high learning rate.** The schedule anneals the
  learning rate linearly to zero at 120k, so a 60k schedule finishes its annealing by 60k. It should
  end at least as well as the 60k weights above, but that is an expectation, not a measurement.
- **Strategies may converge at different speeds.** Pretrained weights (6.5) likely converge faster.
  Full-resolution patches (6.1) show the network more varied input and may need longer. 60k leaves a
  margin that 40k does not; its validation curve will show whether a strategy is still improving at
  the end.

**The baseline must be re-run at 60k.** Every strategy has to be compared against a baseline trained
on the same schedule. The 60k re-run (10 rounds, 67 h) does three jobs at once:

1. It confirms the shorter schedule: adopt it if its test RMSE is within about 0.2 of the 120k
   baseline.
2. It becomes the baseline that all Phase 2 strategies are compared against.
3. It measures the noise between two training runs on the same split, which section 2 needs and no
   existing run provides.

## 2. How many rounds

A strategy and the baseline are trained on the same 10 splits, so the comparison is paired per round.
The Nadeau–Bengio correction for overlapping training sets multiplies the variance of the mean
difference by **1/k + 336/1798 = 1/k + 0.187**. The second term does not shrink as rounds are added:
going from 10 rounds to 20 lowers the factor only from 0.287 to 0.237. More rounds therefore buy little,
and fewer rounds cost more than the 1/k term suggests.

The smallest true RMSE improvement the corrected test detects with 80% power (α = 0.05), by the SD of
the per-round difference between strategy and baseline:

| Rounds | SD 0.25 | SD 0.40 | SD 0.55 | SD 0.75 |
| ---: | :---: | :---: | :---: | :---: |
| 3 | 1.02 | 1.63 | 2.24 | 3.06 |
| 5 | 0.58 | 0.94 | 1.29 | 1.75 |
| 8 | 0.46 | 0.73 | 1.00 | 1.37 |
| **10** | **0.42** | **0.67** | **0.93** | **1.27** |
| 15 | 0.38 | 0.61 | 0.83 | 1.14 |
| 20 | 0.36 | 0.58 | 0.79 | 1.08 |

**Which SD applies is not yet known.** The test RMSE varies with SD 0.53 across rounds. About 0.41 of
that is finite-test-set noise (the per-round bootstrap), and that part largely cancels when two
models are scored on the same images. The remaining 0.34 covers split and training-run effects; only
the training-run part fails to cancel in a paired comparison. Two runs that share their training
(best vs final checkpoint) differ with SD 0.16, which is a lower bound. A plausible range is 0.25–0.55,
so 10 rounds detect an RMSE improvement of roughly **0.4–0.9 points**, about 6–13% of the paper's
7.02. The 60k baseline re-run will narrow this, because its per-round difference from the 120k
baseline is exactly this kind of two-run noise.

Decisions:

- **Reported results use all 10 rounds.** They stay comparable with the paper's table and the Phase 1
  baseline, and 10 is near the point where more rounds stop helping.
- **Screens use 5 rounds (0–4)** for go/no-go choices within a strategy, such as which weighting curve
  6.3 uses. A screen detects differences about 40% larger. A promising screen is extended with rounds
  5–9, so no GPU time is wasted.
- **3 rounds are too few** for any comparison (only differences above about 1 point show).

## 3. The plan in GPU time

At 0.40 s per iteration (measured, validation included):

| Schedule | Per round | Per 10 rounds |
| --- | :---: | :---: |
| 120,000 iterations | 13.4 h | 134 h (5.6 days) |
| 80,000 | 8.9 h | 89 h (3.7 days) |
| **60,000** | **6.7 h** | **67 h (2.8 days)** |
| 40,000 | 4.5 h | 45 h (1.9 days) |

Pre-freeze runs at 60k:

| Run | Rounds | GPU time |
| --- | :---: | :---: |
| Baseline re-run at 60k | 10 | 67 h |
| 6.5 pretrained weights: 1-round pilot (weight mapping), then the run | 1 + 10 | 74 h |
| 6.1 full-resolution patches: 1-round pilot (speed, memory), then the run | 1 + 10 | 74 h (more if slower per iteration) |
| 6.2 measured expert target | 10 | 67 h |
| 6.3 agreement weighting: two 5-round screens, then the chosen variant | 10 + 10 | 134 h |
| Combination of the winners | 10 | 67 h |
| **Total** | | **about 480 h (20 days)** |

That leaves about two-thirds of the 60 days for writing the code for each strategy, reruns after bugs,
and anything that turns out slower. The GPU sits idle while each next strategy is being coded, so the
slack is needed. At 120k the same plan needs about 960 h (40 days) of GPU time, which only fits if the
GPU never waits for code.

**Not yet known:** 6.1's speed per iteration and evaluation cost, since a full-resolution image yields
many patches. Its 1-round pilot measures both before its 10-round run is scheduled.

## 4. Checks this plan depends on

- **60k baseline vs 120k baseline:** adopt 60k only if the test RMSE matches within about 0.2. If it
  is worse, use 80k (89 h per run, about 640 h in total, still within the window).
- **Per-round SD of the 60k-vs-120k difference:** this is the noise estimate that picks the column in
  section 2. If it is above 0.55, consider adding 5 rounds on new splits for the final comparisons.
- **Each strategy's validation curve:** if a strategy is still improving at 60k, re-run it and its
  baseline longer rather than reporting an under-trained result.
