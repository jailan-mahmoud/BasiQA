"""Label checks on the FQS release (proposal section 5.2), run before the labels are used.

meta_data.xlsx holds, per image: six rater scores doc1..doc6 (0-100), three rater labels
level1..level3 (0 = Good, 1 = Usable, 2 = Reject), an overall qualityLevel and meanOpinionScore.

Checks:
  0. The paper's dataset statistics (class counts, images above 90, spread quartiles).
  1. Aggregation: is the MOS a plain mean of six (values in sixths) or the paper's
     seniority-weighted mean (weights 2/9 for three raters, 1/9 for three: values in ninths)?
  2. Consensus adjustment: is the agreement between raters tighter than independent scoring
     with the same rater biases and noise levels would give?
  3. Anchor clustering: do individual scores pile up on multiples of 5 (class anchors) or
     spread over the +-2 fine adjustment?
  4. Label versus score: does each stored Good / Usable / Reject label match the category its
     score falls in (Good >= 80, Usable 60-79, Reject < 60)?
  Also: per-rater bias, noise and agreement with the other five (input to Strategy 6.2).

Usage:
    python tools/label_checks.py --meta datasets/FIQSDataset/meta_data.xlsx --out results/label_checks
"""
import argparse
import itertools
import os
import os.path as osp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

DOCS = [f'doc{i}' for i in range(1, 7)]
LEVELS = ['level1', 'level2', 'level3']
NAMES = {0: 'Good', 1: 'Usable', 2: 'Reject'}
BLUE, ORANGE, GRAY, TEXT, TEXT2 = '#257de0', '#f47230', '#b8b8b8', '#191919', '#666666'


def category(score):
    """Category implied by a score under the protocol's ranges (0 Good, 1 Usable, 2 Reject)."""
    s = np.asarray(score, float)
    return np.where(s >= 80, 0, np.where(s >= 60, 1, 2))


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color='#ececec', linewidth=0.8)
    ax.set_axisbelow(True)


def check_aggregation(df, out):
    scores = df[DOCS].to_numpy(float)
    mos = df['meanOpinionScore'].to_numpy(float)
    plain = scores.mean(1)
    rows = [('plain mean of the six scores', np.abs(plain - mos).max(), np.isclose(plain, mos, atol=1e-6).mean())]
    best = None
    for senior in itertools.combinations(range(6), 3):
        w = np.full(6, 1 / 9)
        w[list(senior)] = 2 / 9
        diff = np.abs(scores @ w - mos)
        if best is None or diff.max() < best[1]:
            best = (senior, diff.max(), np.isclose(scores @ w, mos, atol=1e-6).mean())
    rows.append((f'best weighted mean (2/9 for doc{best[0][0] + 1}, doc{best[0][1] + 1}, doc{best[0][2] + 1})',
                 best[1], best[2]))
    sixths = np.isclose(mos * 6, np.round(mos * 6), atol=1e-6).mean()
    ninths = np.isclose(mos * 9, np.round(mos * 9), atol=1e-6).mean()
    non_int = {d: int((~np.isclose(df[d], np.round(df[d]))).sum()) for d in DOCS}
    lines = ['## 1. How the MOS was computed', '',
             '| Candidate | Largest difference from MOS | Images matched exactly |', '| --- | :---: | :---: |']
    lines += [f'| {n} | {d:.4f} | {m:.1%} |' for n, d, m in rows]
    lines += ['', f'- MOS values that are whole multiples of 1/6: {sixths:.1%}; of 1/9: {ninths:.1%}.',
              f'- Non-integer individual scores: {non_int}.', '',
              f'**Result:** {"the MOS is the plain mean of the six scores" if rows[0][2] > 0.999 else "the MOS is not the plain mean"}'
              f'{"; no seniority weighting reproduces it" if best[2] < 0.5 else ""}.']
    return lines


def rater_noise_model(scores):
    """Two-way additive model: score = image effect + rater bias + noise (rater-specific SD)."""
    img_mean = scores.mean(1, keepdims=True)
    bias = (scores - img_mean).mean(0)
    resid = scores - img_mean - bias
    k = scores.shape[1]
    sd = resid.std(0, ddof=1) * np.sqrt(k / (k - 1))  # residuals around a mean that includes the rater
    return img_mean, bias, sd, resid


def banded_noise(scores, img_mean, bias, width=10):
    """Noise SD per rater and per band of the image mean (raters agree more near 0 and 100)."""
    band = np.minimum((img_mean[:, 0] // width).astype(int), 100 // width - 1)
    k = scores.shape[1]
    resid = scores - img_mean - bias
    sd = np.zeros((band.max() + 1, k))
    for b in range(band.max() + 1):
        sel = band == b
        sd[b] = resid[sel].std(0, ddof=1) * np.sqrt(k / (k - 1)) if sel.sum() > 5 else resid.std(0, ddof=1)
    return sd[band]  # (images, raters)


def check_consensus(df, out, n_sim=200, seed=0):
    scores = df[DOCS].to_numpy(float)
    img_mean, bias, sd, resid = rater_noise_model(scores)
    sd_banded = banded_noise(scores, img_mean, bias)
    rng = np.random.default_rng(seed)
    true = img_mean - bias.mean()

    def describe(x):
        s = x.std(1, ddof=1)
        r = x.max(1) - x.min(1)
        cats = category(x)
        return {'sd_q1': np.quantile(s, .25), 'sd_median': np.median(s), 'sd_q3': np.quantile(s, .75),
                'sd_p95': np.quantile(s, .95), 'range_max': r.max(), 'range_gt_20': (r > 20).mean(),
                'range_gt_30': (r > 30).mean(), 'same_category_all_six': (cats == cats[:, :1]).all(1).mean()}

    obs = describe(scores)
    sims = pd.DataFrame([describe(np.clip(true + bias + rng.normal(0, sd, scores.shape), 0, 100))
                         for _ in range(n_sim)])
    sims_b = pd.DataFrame([describe(np.clip(true + bias + rng.normal(0, 1, scores.shape) * sd_banded, 0, 100))
                           for _ in range(n_sim)])
    labels = {'sd_q1': 'Spread (SD), 25th percentile', 'sd_median': 'Spread (SD), median',
              'sd_q3': 'Spread (SD), 75th percentile', 'sd_p95': 'Spread (SD), 95th percentile',
              'range_max': 'Largest max - min', 'range_gt_20': 'Images with max - min > 20',
              'range_gt_30': 'Images with max - min > 30', 'same_category_all_six': 'All six in the same category'}
    pct = {'range_gt_20', 'range_gt_30', 'same_category_all_six'}
    f = lambda k, v: f'{v:.1%}' if k in pct else f'{v:.2f}'  # noqa: E731
    lines = ['## 2. Were the scores consensus-adjusted?', '',
             'Independent scoring is simulated with each rater\'s own bias and noise level, estimated from the '
             f'data (two-way additive model), {n_sim} times. If raters discussed and adjusted large disagreements, '
             'the observed spread has a shorter tail than the simulation and category agreement is higher.', '',
             'Two noise models: one noise level per rater, and one per rater and per 10-point band of the image '
             'mean (raters agree more on very poor and very good images).', '',
             '| Statistic | Observed | Independent, constant noise (95% range) | Independent, noise by score band (95% range) |',
             '| --- | :---: | :---: | :---: |']
    for k, name in labels.items():
        lines.append(f'| {name} | {f(k, obs[k])} | {f(k, sims[k].quantile(.025))} – {f(k, sims[k].quantile(.975))} '
                     f'| {f(k, sims_b[k].quantile(.025))} – {f(k, sims_b[k].quantile(.975))} |')
    kurt = stats.kurtosis(resid.ravel())
    lines += ['', f'- Excess kurtosis of the rater residuals: {kurt:.2f} (0 for normal noise; negative means a '
              'shorter tail, as a cap on disagreement would produce).',
              '- The paper reports SD quartiles 2.52 / 4.34 / 6.37.']

    # figure: per-image SD, observed vs one simulated independent-scoring draw (pooled over simulations)
    obs_sd = scores.std(1, ddof=1)
    sim_sd = np.concatenate([np.clip(true + bias + rng.normal(0, 1, scores.shape) * sd_banded, 0, 100).std(1, ddof=1)
                             for _ in range(20)])
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    bins = np.arange(0, max(obs_sd.max(), sim_sd.max()) + 1, 1)
    ax.hist(sim_sd, bins=bins, density=True, histtype='step', color=ORANGE, linewidth=2,
            label='Independent scoring, noise by score band (simulated)')
    ax.hist(obs_sd, bins=bins, density=True, color=BLUE, alpha=0.85, rwidth=0.9, label='Observed')
    style(ax)
    ax.set_xlabel('Standard deviation of the six scores for one image', color=TEXT, fontsize=10)
    ax.set_ylabel('Share of images', color=TEXT, fontsize=10)
    ax.set_title('Disagreement between raters per image', color=TEXT, fontsize=11, loc='left')
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(osp.join(out, 'rater_spread_vs_independent.png'))
    plt.close(fig)
    lines += ['', '![Rater spread](rater_spread_vs_independent.png)']
    return lines, bias, sd


def check_anchors(df, out):
    vals = df[DOCS].to_numpy(float).ravel()
    vals = vals[np.isclose(vals, np.round(vals))].astype(int)
    on5 = (vals % 5 == 0).mean()
    rows = []
    for d in DOCS:
        v = df[d].round().astype(int)
        counts = np.bincount(v % 5, minlength=5)
        chi2, p = stats.chisquare(counts)
        rows.append(f'| {d} | {(v % 5 == 0).mean():.1%} | ' + ' | '.join(f'{c / counts.sum():.1%}' for c in counts)
                    + f' | {p:.1e} |')
    lines = ['## 3. Do individual scores cluster on the class anchors?', '',
             'With anchors 5 points apart and a fine adjustment of at most +-2, every whole score is reachable, so '
             'a pile-up on multiples of 5 means raters mostly kept the anchor value. Uniform use would put 20% on '
             'each remainder.', '',
             '| Rater | On a multiple of 5 | rem 0 | rem 1 | rem 2 | rem 3 | rem 4 | p (uniform) |',
             '| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |'] + rows
    lines += ['', f'All raters: {on5:.1%} of scores are multiples of 5 (20% expected without clustering).']

    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    counts = np.bincount(vals, minlength=101)
    x = np.arange(101)
    m5 = x % 5 == 0
    ax.bar(x[~m5], counts[~m5], width=0.8, color=GRAY, label='Other scores')
    ax.bar(x[m5], counts[m5], width=0.8, color=BLUE, label='Multiples of 5')
    style(ax)
    ax.set_xlabel('Individual rater score', color=TEXT, fontsize=10)
    ax.set_ylabel('Ratings', color=TEXT, fontsize=10)
    ax.set_title('Individual scores, all six raters', color=TEXT, fontsize=11, loc='left')
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(osp.join(out, 'individual_score_histogram.png'))
    plt.close(fig)
    lines += ['', '![Individual scores](individual_score_histogram.png)']
    return lines


def check_labels(df):
    # which score column does each label column belong to? pick the best-matching one
    agree = pd.DataFrame({lv: {d: (category(df[d]) == df[lv]).mean() for d in DOCS} for lv in LEVELS})
    lines = ['## 4. Do the stored labels match the scores?', '',
             'Share of images where a label column equals the category implied by each score column:', '',
             agree.map(lambda v: f'{v:.1%}').to_markdown(), '']
    for lv in LEVELS:
        d = agree[lv].idxmax()
        implied = category(df[d])
        mism = implied != df[lv]
        tab = pd.crosstab(pd.Series(implied, name=f'from {d} score').map(NAMES),
                          df[lv].rename(f'{lv} label').map(NAMES))
        dist = np.abs(df.loc[mism, d].to_numpy(float)[:, None] - np.array([59.5, 79.5])).min(1)
        lines += [f'**{lv} paired with {d}:** {mism.sum()} of {len(df)} images ({mism.mean():.1%}) disagree; '
                  f'median distance of a mismatched score from the nearest boundary (59.5 / 79.5): '
                  f'{np.median(dist) if len(dist) else 0:.1f} points.', '', tab.to_markdown(), '']
    implied = category(df['meanOpinionScore'])
    mism = (implied != df['qualityLevel'])
    majority = df[LEVELS].mode(axis=1)[0]
    lines += [f'**qualityLevel vs the category of the MOS:** {mism.sum()} mismatches ({mism.mean():.1%}).', '',
              pd.crosstab(pd.Series(implied, name='from MOS').map(NAMES),
                          df['qualityLevel'].rename('qualityLevel').map(NAMES)).to_markdown(), '',
              f'**qualityLevel vs the majority of level1-3:** {(majority == df["qualityLevel"]).mean():.1%} agree.']
    return lines


def dataset_stats(df):
    sd = df[DOCS].std(1, ddof=1)
    sd0 = df[DOCS].std(1, ddof=0)
    counts = df['qualityLevel'].map(NAMES).value_counts()
    return ['## 0. Dataset statistics against the paper', '',
            '| Statistic | Release | Paper |', '| --- | :---: | :---: |',
            f'| Images | {len(df)} | 2,246 |',
            f'| Good / Usable / Reject (qualityLevel) | {counts.get("Good", 0)} / {counts.get("Usable", 0)} / '
            f'{counts.get("Reject", 0)} | 516 / 793 / 937 |',
            f'| Images with MOS > 90 | {(df["meanOpinionScore"] > 90).sum()} | 15 |',
            f'| Per-image SD quartiles (n-1) | {sd.quantile(.25):.2f} / {sd.median():.2f} / {sd.quantile(.75):.2f} '
            f'| 2.52 / 4.34 / 6.37 |',
            f'| Per-image SD quartiles (n) | {sd0.quantile(.25):.2f} / {sd0.median():.2f} / {sd0.quantile(.75):.2f} '
            f'| |',
            f'| Uncertainty of the 6-rater mean (median SD / sqrt 6) | {sd.median() / np.sqrt(6):.2f} | ~1.8 (proposal) |']


def rater_table(df, bias, sd):
    rows = []
    for i, d in enumerate(DOCS):
        others = df[[o for o in DOCS if o != d]].mean(1)
        rows.append({'rater': d, 'bias vs mean (points)': bias[i], 'noise SD (points)': sd[i],
                     'PLCC with mean of other 5': stats.pearsonr(df[d], others)[0],
                     'SRCC with mean of other 5': stats.spearmanr(df[d], others)[0],
                     'RMSE to mean of other 5': np.sqrt(np.mean((df[d] - others) ** 2))})
    return ['## Raters (input to Strategy 6.2)', '',
            'Bias: average amount a rater scores above (+) or below (-) the image mean. Noise: spread of a '
            'rater\'s scores around image mean + own bias. Agreement with the other five is leave-one-out.', '',
            pd.DataFrame(rows).to_markdown(index=False, floatfmt='.3f')]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--meta', default='datasets/FIQSDataset/meta_data.xlsx')
    parser.add_argument('--out', default='results/label_checks')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = pd.read_excel(args.meta)

    lines = ['# FQS label checks', '', f'Label file: `{args.meta}`, {len(df)} images.', '']
    lines += dataset_stats(df) + ['']
    lines += check_aggregation(df, args.out) + ['']
    consensus, bias, sd = check_consensus(df, args.out)
    lines += consensus + ['']
    lines += check_anchors(df, args.out) + ['']
    lines += check_labels(df) + ['']
    lines += rater_table(df, bias, sd)
    with open(osp.join(args.out, 'label_checks.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
