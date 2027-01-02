"""Evaluate the 10 baseline rounds on their held-out test splits and summarize with error bars.

For each round r it loads the final EMA weights (<exp>/models/<r>_net_g_latest.pth; with
--checkpoint best, the best-validation weights <r>_net_g_best.pth instead), scores every
image of the round's held-out test split (<exp>/models/<r>_holdout.csv) and reports:

- image level (primary): the mean of the 10 fixed TenCrop predictions per image, so each image
  counts once and repeated evaluations give the same numbers;
- crop level: SRCC / PLCC / RMSE over all 10 x N crop predictions, which is how the authors' code
  computes its metrics (with random crops; --random_repeats measures that noise separately);
- a 95% bootstrap interval over the test images of each round.

Patch models (model_type HyperIQAPatchModel, Strategy 6.1) are scored with their own fixed test
views (PatchScoreDataset, fixed_views): the image score is the model's fusion of the 10 global
TenCrop views and the full-resolution patches. Crop-level metrics then use the global views only.

Across rounds it reports mean, standard deviation, median, range and two 95% intervals for the mean:
a plain t interval and the Nadeau-Bengio corrected interval, which widens the variance by
(1/k + n_test/n_train) because repeated random splits share training images.

It also rebuilds the authors' own summary from <exp>/val_history.csv: the best validation value of
each metric in each round (any iteration), then the median over rounds (basiqa/train_multi.py).

Usage:
    python tools/evaluate_rounds.py --exp "experiments/FTHNet_L_baseline_r{r}" --rounds 0-9 \
        --opt options/train/IQA/train_fthnet_baseline.yml --out results/phase1_baseline
"""
import argparse
import json
import os
import os.path as osp
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

ROOT = osp.abspath(osp.join(osp.dirname(__file__), osp.pardir))
sys.path.insert(0, osp.join(ROOT, 'basiqa'))

from archs import build_network  # noqa: E402
from data.score_csv3_dataset import ScoreImageDataset3  # noqa: E402
from models.hyperiqa_model import TargetNet  # noqa: E402
from data.patch_score_dataset import PatchScoreDataset  # noqa: E402

# Table 1 of Gong et al. (2025), FQS dataset
PAPER = {'FTHNet-L': {'SRCC': 0.9358, 'PLCC': 0.9442, 'RMSE': 7.024},
         'FTHNet-S': {'SRCC': 0.9330, 'PLCC': 0.9435, 'RMSE': 7.118},
         'HyperIQA': {'SRCC': 0.9351, 'PLCC': 0.9305},
         'GraphIQA': {'SRCC': 0.9280, 'PLCC': 0.9355},
         'SaTQA': {'SRCC': 0.9145, 'PLCC': 0.9256},
         'BRISQUE': {'SRCC': 0.9020, 'PLCC': 0.9220, 'RMSE': 8.039}}
METRICS = ['SRCC', 'PLCC', 'RMSE']


def metrics(pred, gt):
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    return {'SRCC': stats.spearmanr(pred, gt)[0], 'PLCC': stats.pearsonr(pred, gt)[0],
            'RMSE': float(np.sqrt(np.mean((pred - gt) ** 2)))}


def bootstrap_ci(pred, gt, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gt), size=(n, len(gt)))
    draws = pd.DataFrame([metrics(pred[i], gt[i]) for i in idx])
    return {m: (draws[m].quantile(0.025), draws[m].quantile(0.975)) for m in METRICS}


def parse_rounds(text):
    out = []
    for part in text.split(','):
        a, _, b = part.partition('-')
        out.extend(range(int(a), int(b or a) + 1))
    return out


@torch.no_grad()
def predict(net, dataset, num_unique, batch_size, device):
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    preds = []
    for batch in loader:
        out = net(batch['image'].to(device))
        preds.append(TargetNet(out).to(device)(out['target_in_vec']).view(-1).cpu().numpy())
    preds = np.concatenate(preds) * 100.0
    return preds.reshape(-1, num_unique).T  # (images, copies): copy k of image i is dataset index k*N + i


@torch.no_grad()
def predict_patch(net, dataset, global_weight, device):
    """Per image: the 10 global view scores, the mean patch score and the fused score (x 100)."""
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
    crops, patch_mean, n_patch, fused = [], [], [], []
    for batch in loader:
        img, is_global = batch['image'][0].to(device), batch['is_global'][0]
        out = net(img)
        s = TargetNet(out).to(device)(out['target_in_vec']).view(-1).cpu().numpy() * 100.0
        g, p = s[is_global.numpy()], s[~is_global.numpy()]
        crops.append(g)
        patch_mean.append(p.mean() if len(p) else np.nan)
        n_patch.append(len(p))
        fused.append(global_weight * g.mean() + (1 - global_weight) * p.mean() if len(p) else g.mean())
    return np.stack(crops), np.array(patch_mean), np.array(n_patch), np.array(fused)


def patch_dataset_opt(val_opt, csv_path):
    opt = dict(val_opt, csv_path=csv_path, fixed_views=True, augment_ratio=None)
    opt['io_backend'] = {'type': 'disk'}
    return opt


def dataset_opt(csv_path, images, fixed):
    return {'name': 'holdout', 'type': 'ScoreImageDataset3', 'image_folder': images, 'csv_path': csv_path,
            'io_backend': {'type': 'disk'}, 'full_score': 100, 'image_size': 384, 'flip': False,
            'square_cut': True, 'augment_ratio': 10, 'fixed_crops': fixed,
            'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}


def summarize(values, n_test, n_train):
    v = np.asarray(values, float)
    k = len(v)
    mean, sd = v.mean(), v.std(ddof=1) if k > 1 else float('nan')
    t = stats.t.ppf(0.975, k - 1) if k > 1 else float('nan')
    half_plain = t * sd / np.sqrt(k)
    half_nb = t * sd * np.sqrt(1 / k + n_test / n_train)  # Nadeau & Bengio (2003) corrected resampled t
    return {'mean': mean, 'sd': sd, 'median': np.median(v), 'min': v.min(), 'max': v.max(),
            'ci_plain': (mean - half_plain, mean + half_plain), 'ci_corrected': (mean - half_nb, mean + half_nb)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exp', required=True, help='experiment folder; {r} is replaced by the round number')
    parser.add_argument('--rounds', default='0-9')
    parser.add_argument('--opt', required=True, help='training config (for network_g)')
    parser.add_argument('--images', default='datasets/FIQSDataset/images_512')
    parser.add_argument('--out', required=True)
    parser.add_argument('--checkpoint', choices=['latest', 'best'], default='latest',
                        help='latest: final weights; best: weights with the best validation PRsum')
    parser.add_argument('--random_repeats', type=int, default=0,
                        help='also run the authors\' random-crop evaluation this many times per round')
    parser.add_argument('--batch_size', type=int, default=20)
    parser.add_argument('--title', default='Phase 1 baseline: FTHNet-L', help='heading of summary.md')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    full_opt = yaml.safe_load(open(args.opt))
    net_opt = full_opt['network_g']
    is_patch = full_opt.get('model_type') == 'HyperIQAPatchModel'
    global_weight = float((full_opt.get('patch_fusion') or {}).get('global_weight', 0.5))

    rows, author_rows = [], []
    sizes = {}
    for r in parse_rounds(args.rounds):
        exp = args.exp.format(r=r)
        weights = osp.join(exp, 'models', f'{r}_net_g_{args.checkpoint}.pth')
        test_csv = osp.join(exp, 'models', f'{r}_holdout.csv')
        if not osp.exists(weights):
            print(f'round {r}: no {args.checkpoint} weights at {weights}, skipped')
            continue
        net = build_network(dict(net_opt)).to(device).eval()
        net.load_state_dict(torch.load(weights, map_location=device)['params_ema'], strict=True)

        test = pd.read_csv(test_csv)
        gt = test['meanOpinionScore'].to_numpy(float)
        n_unique = len(test)
        sizes = {'n_test': n_unique, 'n_train': len(pd.read_csv(osp.join(exp, 'models', f'{r}_train.csv')))}

        table = None
        if is_patch:
            crops, patch_mean, n_patch, image_pred = predict_patch(
                net, PatchScoreDataset(patch_dataset_opt(full_opt['datasets']['val'], test_csv)), global_weight, device)
            table = pd.DataFrame(crops, columns=[f'crop{k}' for k in range(10)]).assign(
                patch_mean=patch_mean, n_patches=n_patch, prediction=image_pred)
        else:
            crops = predict(net, ScoreImageDataset3(dataset_opt(test_csv, args.images, True)), n_unique,
                            args.batch_size, device)
            image_pred = crops.mean(1)
            table = pd.DataFrame(crops, columns=[f'crop{k}' for k in range(10)])
        table.assign(file_name=test['file_name'], ground_truth=gt).to_csv(
            osp.join(args.out, f'round{r}_predictions.csv'), index=False)
        image_level = metrics(image_pred, gt)
        crop_level = metrics(crops.T.reshape(-1), np.tile(gt, 10))
        ci = bootstrap_ci(image_pred, gt)
        row = {'round': r, **{f'image_{m}': v for m, v in image_level.items()},
               **{f'crop_{m}': v for m, v in crop_level.items()},
               **{f'image_{m}_ci': f'{lo:.4f} - {hi:.4f}' for m, (lo, hi) in ci.items()}}

        for rep in range(0 if is_patch else args.random_repeats):
            torch.manual_seed(1000 + rep)
            rand = predict(net, ScoreImageDataset3(dataset_opt(test_csv, args.images, False)), n_unique,
                           args.batch_size, device)
            for m, v in metrics(rand.T.reshape(-1), np.tile(gt, 10)).items():
                row[f'random{rep}_crop_{m}'] = v
        rows.append(row)
        print(f'round {r}: ' + ', '.join(f'{m} {image_level[m]:.4f}' for m in METRICS), flush=True)

        hist_path = osp.join(exp, 'val_history.csv')
        if osp.exists(hist_path):
            hist = pd.read_csv(hist_path)
            hist = hist[hist['round'] == r]
            author_rows.append({'round': r, 'SRCC': hist['SRCC'].max(), 'PLCC': hist['PLCC'].max(),
                                'RMSE': 100 * hist['RMSE'].min(), 'checks': len(hist)})

    if not rows:
        sys.exit('no rounds evaluated')
    per_round = pd.DataFrame(rows)
    per_round.to_csv(osp.join(args.out, 'per_round.csv'), index=False)
    authors = pd.DataFrame(author_rows)
    if len(authors):
        authors.to_csv(osp.join(args.out, 'authors_statistic_per_round.csv'), index=False)

    summary = {}
    for level in ('image', 'crop'):
        summary[level] = {m: summarize(per_round[f'{level}_{m}'], **sizes) for m in METRICS}
    rep_cols = [c for c in per_round.columns if c.startswith('random') and c.endswith('_crop_SRCC')]
    eval_noise = None
    if len(rep_cols) > 1:
        # spread of SRCC between repeated random-crop evaluations of the same model, averaged over rounds
        eval_noise = float(per_round[rep_cols].std(axis=1, ddof=1).mean())

    # --- markdown report ---
    k = len(per_round)
    fmt = lambda m, x: f'{x:.3f}' if m == 'RMSE' else f'{x:.4f}'  # noqa: E731
    lines = [f'# {args.title}, {k} rounds', '',
             f'Held-out test split per round: {sizes["n_test"]} images; training: {sizes["n_train"]}. ' +
             ('Final EMA weights after the full schedule' if args.checkpoint == 'latest' else
              'EMA weights from the checkpoint with the best validation PRsum in each round') +
             '; fixed TenCrop test input.', '',
             ('## Test results (image level: fused global views and patches)' if is_patch else
              '## Test results (image level: mean of 10 crops per image)'), '',
             '| Metric | Mean ± SD | Median | Range | 95% CI (plain t) | 95% CI (corrected) | Paper |',
             '| --- | :---: | :---: | :---: | :---: | :---: | :---: |']
    for m in METRICS:
        s = summary['image'][m]
        lines.append(f'| {m} | {fmt(m, s["mean"])} ± {fmt(m, s["sd"])} | {fmt(m, s["median"])} | '
                     f'{fmt(m, s["min"])} – {fmt(m, s["max"])} | {fmt(m, s["ci_plain"][0])} – {fmt(m, s["ci_plain"][1])} | '
                     f'{fmt(m, s["ci_corrected"][0])} – {fmt(m, s["ci_corrected"][1])} | {fmt(m, PAPER["FTHNet-L"][m])} |')
    lines += ['', '## Test results (crop level, as the authors\' code computes metrics)', '',
              '| Metric | Mean ± SD | Median | Range |', '| --- | :---: | :---: | :---: |']
    for m in METRICS:
        s = summary['crop'][m]
        lines.append(f'| {m} | {fmt(m, s["mean"])} ± {fmt(m, s["sd"])} | {fmt(m, s["median"])} | '
                     f'{fmt(m, s["min"])} – {fmt(m, s["max"])} |')
    if len(authors):
        lines += ['', '## The authors\' statistic, recomputed from the same runs', '',
                  'Best validation value of each metric in each round (any of the validation checks), '
                  'then the median over rounds, as basiqa/train_multi.py reports it. Validation split: '
                  '5%; it also chooses the reported value, so this is optimistic.', '',
                  '| Metric | Median of per-round best (validation) | Test, image level (mean) | Paper |',
                  '| --- | :---: | :---: | :---: |']
        for m in METRICS:
            lines.append(f'| {m} | {fmt(m, authors[m].median())} | {fmt(m, summary["image"][m]["mean"])} | '
                         f'{fmt(m, PAPER["FTHNet-L"][m])} |')
    lines += ['', '## Are the published differences larger than round-to-round variation?', '',
              'Gap between FTHNet-L and each method in the paper\'s Table 1, divided by the standard deviation '
              'of our FTHNet-L across rounds (image level). Gaps under about 2 SD are within the variation '
              'one model shows across random splits.', '',
              '| Method | SRCC gap | gap / SD | PLCC gap | gap / SD |', '| --- | :---: | :---: | :---: | :---: |']
    for name, vals in PAPER.items():
        if name == 'FTHNet-L':
            continue
        cells = []
        for m in ('SRCC', 'PLCC'):
            gap = PAPER['FTHNet-L'][m] - vals[m]
            cells += [f'{gap:+.4f}', f'{gap / summary["image"][m]["sd"]:.1f}']
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    if eval_noise is not None:
        lines += ['', f'Random-crop evaluation noise (authors\' protocol): SD of crop-level SRCC between '
                  f'{len(rep_cols)} repeated evaluations of the same model, averaged over rounds: {eval_noise:.4f}.']
    lines += ['', '## Per round', '', per_round.to_markdown(index=False, floatfmt='.4f')]
    with open(osp.join(args.out, 'summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    with open(osp.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=lambda x: list(x) if isinstance(x, tuple) else float(x))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
