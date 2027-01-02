"""Paired comparison of two models over the same cross-validation rounds (Phase 2).

Both models must have been scored on the same held-out test split of each round by
tools/evaluate_rounds.py, which writes <dir>/round<r>_predictions.csv. The image score is the
'prediction' column when present (patch models), otherwise the mean of the 10 crop columns.

Per round: SRCC, PLCC and RMSE of both models, their difference (candidate - reference), a 95%
paired bootstrap interval for the difference over the round's test images, and the share of images
whose absolute error the candidate reduces.

Across rounds: the mean difference, how many rounds favour the candidate, and a paired t test on the
per-round differences in two forms: the plain one, and the Nadeau-Bengio corrected one, which widens
the variance by (1/k + n_test/n_train) because the rounds' training sets overlap. The corrected
test is the one to report; the plain one is shown for reference.

Usage:
    python tools/compare_rounds.py --candidate results/phase2_swinT_select60k \
        --reference results/phase1_baseline/latest --names "Swin-Tiny init (60k)" "Baseline (120k)" \
        --out docs/phase2/swinT_select_vs_baseline.md
"""
import argparse
import glob
import os
import os.path as osp
import re

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ['SRCC', 'PLCC', 'RMSE']
HIGHER_BETTER = {'SRCC': True, 'PLCC': True, 'RMSE': False}


def load(folder, r):
    df = pd.read_csv(osp.join(folder, f'round{r}_predictions.csv')).set_index('file_name')
    crops = [c for c in df.columns if re.fullmatch(r'crop\d+', c)]
    pred = df['prediction'] if 'prediction' in df.columns else df[crops].mean(axis=1)
    return pred.astype(float), df['ground_truth'].astype(float)


def metrics(pred, gt):
    return {'SRCC': stats.spearmanr(pred, gt)[0], 'PLCC': stats.pearsonr(pred, gt)[0],
            'RMSE': float(np.sqrt(np.mean((pred - gt) ** 2)))}


def paired_bootstrap(a, b, gt, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    diffs = {m: [] for m in METRICS}
    for _ in range(n):
        i = rng.integers(0, len(gt), len(gt))
        ma, mb = metrics(a[i], gt[i]), metrics(b[i], gt[i])
        for m in METRICS:
            diffs[m].append(ma[m] - mb[m])
    return {m: np.percentile(v, [2.5, 97.5]) for m, v in diffs.items()}


def paired_t(d, n_test, n_train):
    d = np.asarray(d, float)
    k = len(d)
    if k < 2:
        return {}
    mean, sd = d.mean(), d.std(ddof=1)
    tcrit = stats.t.ppf(0.975, k - 1)
    out = {}
    for name, factor in (('plain', 1 / k), ('corrected', 1 / k + n_test / n_train)):
        se = sd * np.sqrt(factor)
        t = mean / se if se > 0 else np.inf * np.sign(mean)
        out[name] = {'ci': (mean - tcrit * se, mean + tcrit * se), 'p': float(2 * stats.t.sf(abs(t), k - 1))}
    return out


def fmt(m, x):
    return f'{x:+.3f}' if m == 'RMSE' else f'{x:+.4f}'


def val(m, x):
    return f'{x:.3f}' if m == 'RMSE' else f'{x:.4f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--candidate', required=True, help='evaluate_rounds.py output folder of the new model')
    parser.add_argument('--reference', required=True, help='evaluate_rounds.py output folder of the baseline')
    parser.add_argument('--names', nargs=2, default=['Candidate', 'Reference'])
    parser.add_argument('--rounds', default=None, help='e.g. 0-9; default: every round both folders have')
    parser.add_argument('--n_train', type=int, default=1798, help='training images per round (for the correction)')
    parser.add_argument('--out', default=None, help='markdown report; printed as well')
    args = parser.parse_args()

    def rounds_in(folder):
        return {int(re.search(r'round(\d+)_', p).group(1)) for p in glob.glob(osp.join(folder, 'round*_predictions.csv'))}
    rounds = sorted(rounds_in(args.candidate) & rounds_in(args.reference))
    if args.rounds:
        a_, _, b_ = args.rounds.partition('-')
        rounds = [r for r in rounds if int(a_) <= r <= int(b_ or a_)]
    if not rounds:
        raise SystemExit('no round is in both folders')

    rows, n_test = [], None
    for r in rounds:
        pa, gt = load(args.candidate, r)
        pb, gtb = load(args.reference, r)
        if set(pa.index) != set(pb.index):
            raise SystemExit(f'round {r}: the two folders scored different test images')
        pb, gtb = pb.loc[pa.index], gtb.loc[pa.index]
        if not np.allclose(gt.values, gtb.values):
            raise SystemExit(f'round {r}: ground truth differs between the folders')
        a, b, y = pa.values, pb.values, gt.values
        n_test = len(y)
        ma, mb = metrics(a, y), metrics(b, y)
        ci = paired_bootstrap(a, b, y)
        row = {'round': r}
        for m in METRICS:
            row[f'{m}_cand'], row[f'{m}_ref'], row[f'{m}_diff'] = ma[m], mb[m], ma[m] - mb[m]
            row[f'{m}_lo'], row[f'{m}_hi'] = ci[m]
        row['images_improved'] = float(np.mean(np.abs(a - y) < np.abs(b - y)))
        rows.append(row)
    per = pd.DataFrame(rows)
    k = len(per)

    ca, rn = args.names
    lines = [f'# {ca} vs {rn}', '',
             f'{k} rounds ({", ".join(map(str, rounds))}), {n_test} held-out test images per round, '
             f'paired on the same images. Difference = {ca} - {rn}; for RMSE, negative favours {ca}.', '',
             '## Across rounds', '',
             f'| Metric | {ca} (mean) | {rn} (mean) | Mean difference | Rounds favouring {ca} | '
             '95% CI (corrected) | p (corrected) | p (plain) |',
             '| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |']
    for m in METRICS:
        d = per[f'{m}_diff']
        wins = int(((d > 0) if HIGHER_BETTER[m] else (d < 0)).sum())
        t = paired_t(d, n_test, args.n_train)
        if t:
            lo, hi = t['corrected']['ci']
            cells = f'{fmt(m, lo)} to {fmt(m, hi)} | {t["corrected"]["p"]:.3f} | {t["plain"]["p"]:.3f}'
        else:
            cells = 'n/a | n/a | n/a'
        lines.append(f'| {m} | {val(m, per[f"{m}_cand"].mean())} | {val(m, per[f"{m}_ref"].mean())} | '
                     f'{fmt(m, d.mean())} | {wins} of {k} | {cells} |')
    lines += ['', f'Images whose absolute error {ca} reduces: {per["images_improved"].mean():.1%} on average.',
              '', '## Per round', '',
              '| Round | ' + ' | '.join(f'{m} {ca} / {rn}' for m in METRICS) +
              ' | RMSE difference (95% bootstrap) | SRCC difference (95% bootstrap) | Images improved |',
              '| --- |' + ' :---: |' * (len(METRICS) + 3)]
    for _, r in per.iterrows():
        cells = [f'{val(m, r[f"{m}_cand"])} / {val(m, r[f"{m}_ref"])}' for m in METRICS]
        cells += [f'{fmt("RMSE", r.RMSE_diff)} ({fmt("RMSE", r.RMSE_lo)} to {fmt("RMSE", r.RMSE_hi)})',
                  f'{fmt("SRCC", r.SRCC_diff)} ({fmt("SRCC", r.SRCC_lo)} to {fmt("SRCC", r.SRCC_hi)})',
                  f'{r.images_improved:.0%}']
        lines.append(f'| {int(r["round"])} | ' + ' | '.join(cells) + ' |')
    lines += ['', f'Corrected test: Nadeau & Bengio (2003), variance x (1/k + n_test/n_train) with n_test = {n_test}, '
              f'n_train = {args.n_train}.']
    text = '\n'.join(lines) + '\n'
    if args.out:
        os.makedirs(osp.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w') as f:
            f.write(text)
        per.to_csv(osp.splitext(args.out)[0] + '_per_round.csv', index=False)
    print(text)


if __name__ == '__main__':
    main()
