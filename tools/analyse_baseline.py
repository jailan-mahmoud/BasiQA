"""Analyses behind docs/phase1/baseline_results.md, from the outputs of evaluate_rounds.py and
predict_validation.py (results/phase1_baseline/{latest,best,validation}).

    uv run --no-project --with pandas --with scipy --with openpyxl --with matplotlib \
        python tools/analyse_baseline.py

Prints: best vs final checkpoint (paired over rounds), validation vs held-out test agreement, error by
MOS band, hard images (mean |error| > 15 points whenever held out) and how many fall in each round's
validation split, round 6's worst validation images, and rater pairs that give identical scores.
Draws docs/phase1/baseline/val_vs_test.png and copies the per-round tables to docs/phase1/baseline/.
"""
import json
import os
import shutil

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

RES = 'results/phase1_baseline'
DOC = 'docs/phase1/baseline'
SPLITS = 'splits/fqs_seed2026'
META = 'datasets/FIQSDataset/meta_data.xlsx'
DOCS = [f'doc{i}' for i in range(1, 7)]
HARD = 15  # points of mean absolute error, over the rounds where the image was held out
PAPER = {'SRCC': 0.9358, 'PLCC': 0.9442, 'RMSE': 7.024}


def metrics(pred, gt):
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    return stats.spearmanr(pred, gt)[0], stats.pearsonr(pred, gt)[0], float(np.sqrt(np.mean((pred - gt) ** 2)))


def load_meta():
    meta = pd.read_excel(META)
    meta['range'] = meta[DOCS].max(axis=1) - meta[DOCS].min(axis=1)
    return meta.set_index('file_name')


def held_out_errors():
    errs = []
    for r in range(10):
        p = pd.read_csv(f'{RES}/latest/round{r}_predictions.csv')
        errs.append(pd.DataFrame({'file_name': p['file_name'], 'round': r, 'gt': p['ground_truth'],
                                  'err': p.filter(like='crop').mean(axis=1) - p['ground_truth']}))
    return pd.concat(errs)


def checkpoints():
    L = pd.read_csv(f'{RES}/latest/per_round.csv').set_index('round')
    B = pd.read_csv(f'{RES}/best/per_round.csv').set_index('round')
    print('== Best-validation checkpoint minus final weights, held-out test, paired over 10 rounds')
    for m in ('SRCC', 'PLCC', 'RMSE'):
        d = B[f'image_{m}'] - L[f'image_{m}']
        better = (d < 0).sum() if m == 'RMSE' else (d > 0).sum()
        p = stats.ttest_rel(B[f'image_{m}'], L[f'image_{m}']).pvalue
        print(f'  {m}: mean {d.mean():+.4f}, SD {d.std():.4f}, best better in {better}/10, paired t p = {p:.2f}')
    iters = [json.load(open(f'experiments/FTHNet_L_baseline_r{r}/models/{r}_net_g_best.json'))['iter']
             for r in range(10)]
    print(f'  best-checkpoint iterations: {iters}')
    return L


def validation_vs_test(L):
    V = pd.read_csv(f'{RES}/validation/val_metrics.csv')
    V = V[V['checkpoint'] == 'latest'].set_index('round')
    print('== Validation (112) vs held-out test (336), final weights, fixed TenCrop')
    for m in ('SRCC', 'PLCC', 'RMSE'):
        r = stats.spearmanr(V[m], L[f'image_{m}'])[0]
        print(f'  {m}: across-round Spearman r = {r:+.2f}; SD validation {V[m].std():.4f}, test {L[f"image_{m}"].std():.4f}')
    return V


def error_by_band(E):
    H = E.groupby('file_name').agg(err=('err', 'mean'), gt=('gt', 'first'))
    H['band'] = pd.cut(H['gt'], [0, 20, 40, 60, 80, 101], right=False)
    print('== Held-out error by MOS band (mean over the rounds each image was held out)')
    t = H.groupby('band', observed=True)['err'].agg(images='size', mean_error='mean',
                                                    rmse=lambda s: np.sqrt((s ** 2).mean()))
    print(t.round(2).to_string())
    return H


def hard_images(H, meta):
    hard = set(H.index[H['err'].abs() > HARD])
    seen = set(H.index)
    print(f'== Hard images: mean |error| > {HARD} when held out: {len(hard)} of {len(seen)} '
          f'({100 * len(hard) / len(seen):.1f}%); over-predicted {(H.loc[list(hard), "err"] > 0).sum()}')
    for r in range(10):
        s = set(pd.read_csv(f'{SPLITS}/{r}_val.csv')['file_name']) & seen
        k = len(s & hard)
        p = stats.hypergeom.sf(k - 1, len(seen), len(hard), len(s))
        print(f'  round {r} validation: {k} hard of {len(s)} (expected {len(s) * len(hard) / len(seen):.1f}), '
              f'P(at least this many) = {p:.3g}')
    M = meta.loc[list(seen)]
    M = M.assign(hard=M.index.isin(hard))
    print(M.groupby('hard').agg(images=('range', 'size'), rater_range=('range', 'mean'),
                                mos=('meanOpinionScore', 'mean')).round(2).to_string())


def round6(meta):
    d = pd.read_csv(f'{RES}/validation/latest/round6_val_predictions.csv')
    d['err'] = d['prediction'] - d['ground_truth']
    d = d.reindex(d['err'].abs().sort_values(ascending=False).index)
    print('== Round 6 validation: SRCC %.4f, PLCC %.4f, RMSE %.2f' % metrics(d['prediction'], d['ground_truth']))
    for k in (3, 5, 10):
        print(f'  without the worst {k}: SRCC %.4f, PLCC %.4f, RMSE %.2f' % metrics(d['prediction'][k:], d['ground_truth'][k:]))
    held = held_out_errors()
    held['pred'] = held['gt'] + held['err']
    rows = []
    for _, x in d.head(10).iterrows():
        other = held[held['file_name'] == x['file_name']]
        rows.append({'image': x['file_name'], 'MOS': round(x['ground_truth'], 1), 'round 6': round(x['prediction']),
                     'other rounds (held out)': ', '.join(f'r{int(o["round"])}: {o["pred"]:.0f}' for _, o in other.iterrows()) or '-',
                     'raters': ' '.join(str(int(v)) for v in meta.loc[x['file_name'], DOCS])})
    print(pd.DataFrame(rows).to_string(index=False))
    print('  validation images with |error| > 20, per round:', [
        int((pd.read_csv(f'{RES}/validation/latest/round{r}_val_predictions.csv').eval('prediction - ground_truth').abs() > 20).sum())
        for r in range(10)])


def identical_raters(meta):
    print('== Share of images where two raters give exactly the same score')
    for a in range(1, 7):
        print('  ' + '  '.join(f'doc{a}=doc{b} {100 * (meta[f"doc{a}"] == meta[f"doc{b}"]).mean():4.1f}%'
                               for b in range(a + 1, 7)))
    all3 = ((meta['doc4'] == meta['doc5']) & (meta['doc5'] == meta['doc6'])).mean()
    print(f'  doc4 = doc5 = doc6: {100 * all3:.1f}%')


def figure(L, V):
    BLUE, ORANGE, GRAY, INK, MUTED = '#257de0', '#f47230', '#b8b8b8', '#1f1f1f', '#6b6b6b'
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRAY, 'axes.labelcolor': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, m, lab in ((axes[0], 'SRCC', 'SRCC (higher is better)'), (axes[1], 'RMSE', 'RMSE (lower is better)')):
        ax.plot([-0.6, 9.45], [PAPER[m]] * 2, color=GRAY, lw=1.5, ls='--', zorder=1)
        ax.text(9.55, PAPER[m], 'paper', va='center', ha='left', color=MUTED, fontsize=9)
        ax.plot(V.index, V[m], 'o', ms=8, color=ORANGE, mec='white', mew=2, zorder=3, label='validation (112 images)')
        ax.plot(L.index, L[f'image_{m}'], 'o', ms=8, color=BLUE, mec='white', mew=2, zorder=4,
                label='held-out test (336 images)')
        ax.set_xticks(range(10)); ax.set_xlabel('round'); ax.set_title(lab, loc='left', color=INK, fontsize=11)
        ax.grid(axis='y', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlim(-0.6, 10.6)
    axes[0].annotate('round 6', xy=(6, V.loc[6, 'SRCC']), xytext=(7.2, V.loc[6, 'SRCC'] + 0.008), color=MUTED,
                     fontsize=9, arrowprops=dict(arrowstyle='-', color=GRAY))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=2, frameon=False, fontsize=9)
    fig.suptitle('FTHNet-L, final weights, fixed TenCrop input: each round scored on its validation and '
                 'held-out test images', x=0.01, ha='left', fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f'{DOC}/val_vs_test.png', dpi=150)


def main():
    os.makedirs(DOC, exist_ok=True)
    meta = load_meta()
    L = checkpoints()
    V = validation_vs_test(L)
    H = error_by_band(held_out_errors())
    hard_images(H, meta)
    round6(meta)
    identical_raters(meta)
    figure(L, V)
    for sub, name in (('latest', 'test_final_per_round.csv'), ('best', 'test_best_per_round.csv')):
        shutil.copy(f'{RES}/{sub}/per_round.csv', f'{DOC}/{name}')
    shutil.copy(f'{RES}/validation/val_metrics.csv', f'{DOC}/validation_per_round.csv')
    shutil.copy(f'{RES}/latest/authors_statistic_per_round.csv', f'{DOC}/authors_statistic_per_round.csv')


if __name__ == '__main__':
    main()
