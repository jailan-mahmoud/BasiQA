"""Phase 2 run budget: how long to train, and how many rounds a strategy needs.

Inputs are the 10-round baseline outputs:
  - experiments/FTHNet_L_baseline_r{r}/val_history.csv: validation metrics every 5,000 iterations
    (112 images per round, random crops, EMA weights)
  - docs/phase1/baseline/test_{final,best}_per_round.csv: held-out test metrics (336 images per round)
  - experiments/FTHNet_L_baseline_r{r}/models/{r}_net_g_best.json: iteration of the best checkpoint

Outputs: printed tables (copied into docs/phase2/run_budget.md) and
docs/phase2/validation_vs_iteration.png.

Usage:
    uv run --no-project --with pandas --with scipy --with matplotlib --with tabulate python tools/run_budget.py
"""
import argparse
import json
import os
import os.path as osp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize, stats  # noqa: E402

BLUE, GRAY, TEXT, TEXT2 = '#257de0', '#b8b8b8', '#191919', '#666666'
N_TEST, N_TRAIN = 336, 1798  # Nadeau-Bengio correction uses n_test / n_train
SEC_PER_ITER = 13.4 * 3600 / 120000  # measured on the RTX 4050, validation included


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color='#ececec', linewidth=0.8)
    ax.set_axisbelow(True)


def validation_curve(exp, rounds, out):
    hist = pd.concat([pd.read_csv(osp.join(exp.format(r=r), 'val_history.csv')) for r in rounds])
    hist['RMSE'] *= 100  # stored on the 0-1 label scale
    final = hist[hist.iter == hist.iter.max()].set_index('round')
    rows = []
    for it, g in hist.groupby('iter'):
        g = g.set_index('round')
        row = {'iteration': it}
        for m in ('SRCC', 'RMSE'):
            d = g[m] - final[m]  # paired with the same round's final value
            half = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            row[f'{m} mean'] = g[m].mean()
            row[f'{m} minus final'] = d.mean()
            row[f'{m} 95% CI'] = f'{d.mean() - half:+.4f} to {d.mean() + half:+.4f}' if m == 'SRCC' else \
                f'{d.mean() - half:+.2f} to {d.mean() + half:+.2f}'
        rows.append(row)
    table = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    piv = hist.pivot(index='iter', columns='round', values='RMSE')
    piv = piv[piv.index >= 10000]
    for r in piv.columns:
        ax.plot(piv.index / 1000, piv[r], color=GRAY, linewidth=0.8, alpha=0.7)
    ax.plot(piv.index / 1000, piv.mean(axis=1), color=BLUE, linewidth=2.2, label='Mean of 10 rounds')
    ax.plot([], [], color=GRAY, linewidth=0.8, label='Single round (112 images)')
    style(ax)
    ax.set_xlabel('Training iteration (thousands)', color=TEXT, fontsize=10)
    ax.set_ylabel('Validation RMSE (points)', color=TEXT, fontsize=10)
    ax.set_title('Validation error during the 120,000-iteration baseline', color=TEXT, fontsize=11, loc='left')
    ax.set_xlim(10, 120)
    ax.legend(frameon=False, fontsize=9, loc='upper right')
    fig.tight_layout()
    fig.savefig(osp.join(out, 'validation_vs_iteration.png'))
    plt.close(fig)
    return table


def best_vs_final(exp, rounds, base):
    fin = pd.read_csv(osp.join(base, 'test_final_per_round.csv')).set_index('round')
    best = pd.read_csv(osp.join(base, 'test_best_per_round.csv')).set_index('round')
    its = {r: json.load(open(osp.join(exp.format(r=r), 'models', f'{r}_net_g_best.json')))['iter'] for r in rounds}
    t = pd.DataFrame({'best iteration': pd.Series(its),
                      'test RMSE, best': best.image_RMSE, 'test RMSE, final': fin.image_RMSE,
                      'difference': best.image_RMSE - fin.image_RMSE})
    return t, fin


def min_detectable(sd_diff, k, power=0.8, alpha=0.05):
    """Smallest true paired difference the corrected resampled t-test detects with the given power."""
    df = k - 1
    se = sd_diff * np.sqrt(1 / k + N_TEST / N_TRAIN)
    tc = stats.t.ppf(1 - alpha / 2, df)
    f = lambda d: (1 - stats.nct.cdf(tc, df, d / se) + stats.nct.cdf(-tc, df, d / se)) - power  # noqa: E731
    return optimize.brentq(f, 1e-6, 8 * se)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp', default='experiments/FTHNet_L_baseline_r{r}')
    p.add_argument('--rounds', default='0-9')
    p.add_argument('--baseline', default='docs/phase1/baseline')
    p.add_argument('--out', default='docs/phase2')
    a = p.parse_args()
    lo, hi = map(int, a.rounds.split('-'))
    rounds = list(range(lo, hi + 1))
    os.makedirs(a.out, exist_ok=True)

    curve = validation_curve(a.exp, rounds, a.out)
    print('## Validation metrics by iteration (10-round mean; difference paired with each round\'s 120k value)\n')
    show = curve[curve.iteration.isin([10000, 20000, 30000, 40000, 50000, 60000, 80000, 100000, 120000])]
    print(show.to_markdown(index=False, floatfmt='.4f'))

    bvf, fin = best_vs_final(a.exp, rounds, a.baseline)
    print('\n## Test RMSE at the best-validation iteration vs at 120k\n')
    print(bvf.to_markdown(floatfmt='.3f'))
    early = bvf['best iteration'] <= 50000
    print(f'\nRounds whose best iteration is <= 50k: {list(bvf.index[early])}; mean difference '
          f'{bvf.difference[early].mean():+.3f} (SD {bvf.difference[early].std(ddof=1):.3f}). '
          f'All rounds: SD of the difference {bvf.difference.std(ddof=1):.3f}.')

    # sources of the round-to-round spread
    lo_hi = fin.image_RMSE_ci.str.split(' - ', expand=True).astype(float)
    test_se = ((lo_hi[1] - lo_hi[0]) / (2 * 1.96)).mean()
    total = fin.image_RMSE.std(ddof=1)
    rest = np.sqrt(max(total ** 2 - test_se ** 2, 0))
    print(f'\n## Spread of test RMSE across rounds\n\nTotal SD {total:.2f}; finite-test-set SE within one round '
          f'(bootstrap) {test_se:.2f}; remainder (split + training run) {rest:.2f}.')
    srcc_total = fin.image_SRCC.std(ddof=1)
    print(f'SRCC: total SD {srcc_total:.4f}.')

    print('\n## Smallest RMSE difference detectable with 80% power (corrected resampled t-test, alpha 0.05)\n')
    sds = [0.25, 0.4, 0.55, 0.75]
    ks = [3, 5, 8, 10, 15, 20]
    mdd = pd.DataFrame({f'SD of paired difference {s}': [min_detectable(s, k) for k in ks] for s in sds},
                       index=pd.Index(ks, name='rounds'))
    print(mdd.to_markdown(floatfmt='.2f'))
    print(f'\nCorrection factor 1/k + {N_TEST}/{N_TRAIN} = 1/k + {N_TEST / N_TRAIN:.3f}: the second term does not '
          'shrink with more rounds.')

    print('\n## Hours per 10-round run on the RTX 4050\n')
    sched = [120000, 80000, 60000, 40000]
    print(pd.DataFrame({'iterations': sched,
                        'hours per round': [s * SEC_PER_ITER / 3600 for s in sched],
                        'hours per 10 rounds': [10 * s * SEC_PER_ITER / 3600 for s in sched],
                        'days per 10 rounds': [10 * s * SEC_PER_ITER / 86400 for s in sched]})
          .to_markdown(index=False, floatfmt='.1f'))


if __name__ == '__main__':
    main()
