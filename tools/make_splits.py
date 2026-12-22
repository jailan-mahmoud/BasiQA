"""Draw the 10 train / validation / test splits once, with a fixed seed.

The paper draws a new random 80 / 5 / 15 split in each of its 10 rounds. Drawing them
here, once, and saving them means:

- a round that is interrupted (for example by a Kaggle session limit) resumes on the
  same images it started with;
- rounds can run on different machines;
- every later experiment (each enhancement strategy) trains and tests on exactly the
  same images as the baseline, so the comparison is paired, round by round.

Writes <out_dir>/<k>_train.csv, <k>_val.csv and <k>_test.csv for k = 0..rounds-1, each
with columns file_name, meanOpinionScore, opinion_score, plus a short summary.

Usage:
    python tools/make_splits.py --meta datasets/FIQSDataset/meta_data.xlsx \
        --out splits/fqs_seed2026 --seed 2026
"""
import argparse
import os
import os.path as osp

import numpy as np
import pandas as pd


def read_table(path):
    if path.lower().endswith(('.xlsx', '.xls')):
        return pd.read_excel(path)
    return pd.read_csv(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--meta', required=True, help='label file with file_name and meanOpinionScore columns')
    parser.add_argument('--out', required=True, help='output folder for the split CSVs')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--rounds', type=int, default=10)
    parser.add_argument('--val_ratio', type=float, default=0.05)
    parser.add_argument('--test_ratio', type=float, default=0.15)
    args = parser.parse_args()

    meta = read_table(args.meta)
    score_col = 'meanOpinionScore' if 'meanOpinionScore' in meta.columns else 'opinion_score'
    data = pd.DataFrame({'file_name': meta['file_name'], 'meanOpinionScore': meta[score_col]})
    data['opinion_score'] = data['meanOpinionScore']
    if data['file_name'].duplicated().any():
        raise ValueError('duplicate file names in the label file')

    total = len(data)
    # same rounding as train_multi.py: int() of the ratio times the total
    n_test = int(args.test_ratio * total)
    n_val = int(args.val_ratio * total)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    test_count = pd.Series(0, index=data['file_name'])
    for k in range(args.rounds):
        order = rng.permutation(total)
        test = data.iloc[order[:n_test]]
        val = data.iloc[order[n_test:n_test + n_val]]
        train = data.iloc[order[n_test + n_val:]]
        for part, frame in (('train', train), ('val', val), ('test', test)):
            frame.to_csv(osp.join(args.out, f'{k}_{part}.csv'), index=False)
        test_count[test['file_name']] += 1

    lines = [
        f'label file: {args.meta}',
        f'seed: {args.seed}, rounds: {args.rounds}',
        f'per round: train {total - n_test - n_val}, val {n_val}, test {n_test} (total {total})',
        'times each image is in a test split: '
        + ', '.join(f'{c}x: {n}' for c, n in test_count.value_counts().sort_index().items()),
    ]
    with open(osp.join(args.out, 'README.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
