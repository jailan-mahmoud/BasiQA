"""Build the Strategy 6.2 target and the Strategy 6.3 image weights from the individual scores.

6.2, measured rater weights. The released MOS is the plain mean of six scores (label check 1), and
many doc4-doc6 scores are copies of the doc1-doc3 mean rounded up (label check 5). Copied scores are
removed first; a copied score carries no opinion of its own. The remaining, independent scores are
fitted with an additive rater model

    score(image i, rater j) = quality(i) + bias(j) + noise,   noise SD = sigma(j)

where bias is the rater's severity (harsher or more lenient) and sigma its inconsistency. Each
image's target is the bias-corrected mean of its independent scores, weighted by 1 / sigma(j)^2.
Sigma is estimated from each rater's distance to the other raters on the same image (leave-one-out,
with the noise of the others' mean removed), so a rater does not judge itself. Bootstrap over
images gives intervals for the rater weights.

6.3, agreement weights. The spread of an image is the SD of its bias-corrected independent scores.
Following the scoring protocol (a fine adjustment of at most +-2 within a class), a spread up to
about 2 means the raters agreed on the class; above about 5 they disagreed on the class. The weight
is 1 up to spread 2, falls linearly to w_min at spread 5, and stays there; weights are then scaled
to average 1. The report also checks how much of the spread is image-specific rather than chance:
with only 3-6 raters, pure rater noise alone produces spreads above 5 on many images.

Outputs:
    <out_csv>: file_name, mos, target_62, target_se, n_indep, spread, weight_63, copied_<rater>
    <report>:  markdown report (rater table, target vs MOS, weight distribution) and a figure.

Usage:
    python tools/build_targets.py --labels datasets/FIQSDataset/meta_data.xlsx \
        --out_csv datasets/FIQSDataset/targets.csv --report docs/phase2/label_targets.md
"""
import argparse
import os
import os.path as osp

import numpy as np
import pandas as pd

DOCS = [f'doc{i}' for i in range(1, 7)]
INDEPENDENT = ['doc1', 'doc2', 'doc3']   # never copy (label check 5)
COPYING = ['doc4', 'doc5', 'doc6']
BLUE, ORANGE, GREY = '#2f6fd6', '#e07b28', '#8a8f98'


def copied_mask(scores):
    """True where a doc4-doc6 score equals the doc1-doc3 mean rounded up (label check 5)."""
    ref = np.ceil(scores[INDEPENDENT].mean(axis=1))
    mask = pd.DataFrame(False, index=scores.index, columns=DOCS)
    for d in COPYING:
        mask[d] = scores[d] == ref
    return mask


def fit_raters(x, obs, iters=100):
    """Additive rater model on observed scores. x, obs: (images, raters) arrays.

    Returns quality (images), bias (raters), sigma (raters), target SE (images).
    """
    n, k = x.shape
    bias = np.zeros(k)
    sigma = np.full(k, 6.5)
    for _ in range(iters):
        w = obs / sigma ** 2                                   # (n, k) weights, 0 where missing
        adj = np.where(obs, x - bias, 0.0)
        tot_w, tot = w.sum(1), (w * adj).sum(1)
        # leave-one-out quality and its variance for every (image, rater)
        loo_w = tot_w[:, None] - w
        loo = (tot[:, None] - w * adj) / np.where(loo_w > 0, loo_w, np.nan)
        loo_var = 1 / np.where(loo_w > 0, loo_w, np.nan)
        resid = np.where(obs, x - loo, np.nan)
        bias = np.nanmean(resid, axis=0)
        bias -= bias.mean()                                    # severity relative to the average rater
        r = resid - bias
        sigma = np.sqrt(np.maximum(np.nanmean(r ** 2 - loo_var, axis=0), 1.0))
    w = obs / sigma ** 2
    quality = (w * np.where(obs, x - bias, 0.0)).sum(1) / w.sum(1)
    return quality, bias, sigma, 1 / np.sqrt(w.sum(1))


def ramp(spread, lo, hi, w_min):
    t = np.clip((spread - lo) / (hi - lo), 0, 1)
    return 1 - t * (1 - w_min)


def spread_of(x, obs, bias):
    adj = np.where(obs, x - bias, np.nan)
    return np.nanstd(adj, axis=1, ddof=1)


def chance_spread(obs, sigma, n_sim=50, seed=0):
    """Spreads if every image were equally easy: each rater's own noise only, same missing pattern."""
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(n_sim):
        e = rng.normal(size=obs.shape) * sigma
        sims.append(np.nanstd(np.where(obs, e, np.nan), axis=1, ddof=1))
    return np.stack(sims)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--labels', default='datasets/FIQSDataset/meta_data.xlsx')
    parser.add_argument('--out_csv', default='datasets/FIQSDataset/targets.csv')
    parser.add_argument('--report', default='docs/phase2/label_targets.md')
    parser.add_argument('--lo', type=float, default=2.0, help='spread up to which an image has full weight')
    parser.add_argument('--hi', type=float, default=5.0, help='spread from which an image has weight w_min')
    parser.add_argument('--w_min', type=float, default=0.25)
    parser.add_argument('--boot', type=int, default=200)
    args = parser.parse_args()

    df = pd.read_excel(args.labels)
    scores = df[DOCS].astype(float)
    copied = copied_mask(scores)
    x = scores.to_numpy()
    obs = ~copied.to_numpy()
    mos = df['meanOpinionScore'].to_numpy(float)

    quality, bias, sigma, se = fit_raters(x, obs)
    target = np.clip(quality, 0, 100)
    spread = spread_of(x, obs, bias)
    weight = ramp(spread, args.lo, args.hi, args.w_min)
    weight /= weight.mean()
    n_indep = obs.sum(1)

    # the same model on all six scores, copies included (what a naive fit would report)
    q_all, b_all, s_all, _ = fit_raters(x, np.ones_like(obs))
    # bootstrap over images for the rater weights
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(args.boot):
        i = rng.integers(0, len(x), len(x))
        _, b_, s_, _ = fit_raters(x[i], obs[i], iters=40)
        boot.append(np.r_[b_, s_, (1 / s_ ** 2) / (1 / s_ ** 2).sum()])
    boot = np.array(boot)
    lo_ci, hi_ci = np.percentile(boot, [2.5, 97.5], axis=0)
    share = (1 / sigma ** 2) / (1 / sigma ** 2).sum()

    out = pd.DataFrame({'file_name': df['file_name'], 'mos': mos, 'target_62': target, 'target_se': se,
                        'n_indep': n_indep, 'spread': spread, 'weight_63': weight})
    for d in COPYING:
        out[f'copied_{d}'] = copied[d].to_numpy()
    os.makedirs(osp.dirname(args.out_csv) or '.', exist_ok=True)
    out.to_csv(args.out_csv, index=False)

    # ---------------- report ----------------
    cat = lambda s: np.select([s >= 80, s >= 60], ['Good', 'Usable'], 'Reject')  # noqa: E731
    diff = target - mos
    same_cat = (cat(target) == cat(mos)).mean()
    sims = chance_spread(obs, sigma)
    frac_hi_obs, frac_hi_sim = (spread > args.hi).mean(), (sims > args.hi).mean()
    frac_lo_obs, frac_lo_sim = (spread <= args.lo).mean(), (sims <= args.lo).mean()
    # how much of the spread is image-specific: variance of observed spread beyond chance
    r_spread_sd = np.corrcoef(spread[n_indep >= 3], np.abs(diff)[n_indep >= 3])[0, 1]

    lines = ['# Strategy 6.2 target and Strategy 6.3 weights', '',
             f'Label file `{args.labels}`, {len(df)} images. Copied scores (doc4-doc6 equal to the doc1-doc3 mean '
             f'rounded up, label check 5) are removed: {copied[COPYING].to_numpy().sum()} of {3 * len(df)} doc4-doc6 '
             f'scores. Independent scores per image: median {np.median(n_indep):.0f}, mean {n_indep.mean():.2f}.', '',
             '## 6.2: raters measured from the data', '',
             'Additive rater model on the independent scores: score = image quality + rater bias + noise with a '
             'rater-specific SD. Bias is severity relative to the average rater (negative = harsher). Weight share '
             '= 1/SD^2, normalised over the six raters; 95% bootstrap intervals over images in brackets.', '',
             '| Rater | Independent scores | Bias | Noise SD | Weight share | Noise SD if copies are kept |',
             '| --- | :---: | :---: | :---: | :---: | :---: |']
    k = len(DOCS)
    for j, d in enumerate(DOCS):
        lines.append(f'| {d} | {obs[:, j].sum()} | {bias[j]:+.2f} [{lo_ci[j]:+.2f}, {hi_ci[j]:+.2f}] | '
                     f'{sigma[j]:.2f} [{lo_ci[k + j]:.2f}, {hi_ci[k + j]:.2f}] | '
                     f'{share[j]:.1%} [{lo_ci[2 * k + j]:.1%}, {hi_ci[2 * k + j]:.1%}] | {s_all[j]:.2f} |')
    lines += ['', 'The paper weights three "experienced" raters 2/9 and three others 1/9 (22.2% and 11.1% shares), but '
              'does not say which columns are which, and the released MOS uses equal weights (16.7% each, label check 1). '
              'Kept copies make doc4-doc6 look far more consistent than they are (last column), because a copy '
              'of the others\' mean agrees with them by construction.', '',
              '### Target against the released MOS', '',
              '| Statistic | Value |', '| --- | :---: |',
              f'| Correlation (Pearson / Spearman) | {np.corrcoef(target, mos)[0, 1]:.4f} / '
              f'{pd.Series(target).corr(pd.Series(mos), method="spearman"):.4f} |',
              f'| Mean difference (target - MOS) | {diff.mean():+.2f} |',
              f'| Mean / 95th percentile / largest absolute difference | {np.abs(diff).mean():.2f} / '
              f'{np.percentile(np.abs(diff), 95):.2f} / {np.abs(diff).max():.2f} |',
              f'| Images that change category (Good / Usable / Reject by score) | {1 - same_cat:.1%} |',
              f'| Target standard error, median (range) | {np.median(se):.2f} ({se.min():.2f} - {se.max():.2f}) |',
              '', '## 6.3: agreement weights', '',
              f'Spread = SD of an image\'s bias-corrected independent scores. Weight 1 up to spread {args.lo:g}, '
              f'falling linearly to {args.w_min:g} at {args.hi:g}; then scaled to average 1.', '',
              '| Statistic | Observed | If every image were equally easy (rater noise only) |',
              '| --- | :---: | :---: |',
              f'| Spread, median | {np.nanmedian(spread):.2f} | {np.nanmedian(sims):.2f} |',
              f'| Images with spread <= {args.lo:g} (full weight) | {frac_lo_obs:.1%} | {frac_lo_sim:.1%} |',
              f'| Images with spread > {args.hi:g} (lowest weight) | {frac_hi_obs:.1%} | {frac_hi_sim:.1%} |',
              f'| Spread SD across images | {np.nanstd(spread):.2f} | {np.nanstd(sims):.2f} |', '',
              f'- Effective number of training images under these weights: {weight.sum() ** 2 / (weight ** 2).sum():.0f} '
              f'of {len(weight)} ({weight.sum() ** 2 / (weight ** 2).sum() / len(weight):.0%}).',
              f'- Mean weight by category (MOS): ' + ', '.join(
                  f'{c} {weight[cat(mos) == c].mean():.2f}' for c in ['Good', 'Usable', 'Reject']) + '.',
              f'- Correlation between spread and |target - MOS|: {r_spread_sd:.2f}.', '',
              '**Spread depends on the score level.** Raters agree on very poor and on good images and disagree '
              'in between, so the weights largely reweight score regions (which interacts with Strategy 6.4):', '',
              '| MOS band | Images | Median spread | Mean weight | Independent scores (mean) |',
              '| --- | :---: | :---: | :---: | :---: |']
    bands = pd.cut(mos, [0, 20, 40, 60, 70, 80, 90, 101], right=False)
    tab = pd.DataFrame({'band': bands, 'spread': spread, 'w': weight, 'n': n_indep}).groupby('band', observed=True)
    for b, g in tab:
        lines.append(f'| {int(b.left)}-{int(b.right) - 1 if b.right < 101 else 100} | {len(g)} | '
                     f'{g.spread.median():.2f} | {g.w.mean():.2f} | {g.n.mean():.2f} |')
    lines += ['',
              '**Reading the first table.** If the observed spread distribution is close to the rater-noise-only one, most '
              'of an image\'s spread is chance from having only 3-6 raters, and the weights mostly reshuffle images '
              'at random. The gap between the two columns is the image-specific part the weighting can use.', '',
              '![Spread and weights](label_targets_spread.png)']
    os.makedirs(osp.dirname(args.report) or '.', exist_ok=True)
    with open(args.report, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.5, 5), sharex=True, gridspec_kw={'height_ratios': [2.2, 1]})
    bins = np.linspace(0, 20, 41)
    ax.hist(spread[np.isfinite(spread)], bins=bins, density=True, color=BLUE, alpha=0.85, label='Observed')
    ax.hist(sims[np.isfinite(sims)].ravel(), bins=bins, density=True, histtype='step', lw=2, color=ORANGE,
            label='Rater noise only (simulated)')
    ax.set_ylabel('Share of images')
    ax.legend(frameon=False, loc='upper right')
    g = np.linspace(0, 20, 200)
    ax2.plot(g, ramp(g, args.lo, args.hi, args.w_min), color=GREY, lw=2)
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel('Weight\n(before scaling)')
    ax2.set_xlabel('Spread of independent scores (SD, points)')
    for a_ in (ax, ax2):
        a_.spines[['top', 'right']].set_visible(False)
        a_.grid(axis='y', color='#e5e5e5', lw=0.8)
        a_.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(osp.join(osp.dirname(args.report), 'label_targets_spread.png'), dpi=150)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
