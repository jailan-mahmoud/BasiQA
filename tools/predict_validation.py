"""Predict each round's validation split (the 112 images the authors' code calls "test") with fixed crops.

The authors' numbers come from this split, scored with random crops during training. Scoring it again
with the same fixed TenCrop input as the held-out test makes the two splits directly comparable and
gives per-image predictions for looking at a round's errors.

    python tools/predict_validation.py --exp "experiments/FTHNet_L_baseline_r{r}" --rounds 0-9 \
        --opt options/train/IQA/train_fthnet_baseline.yml --out results/phase1_baseline/validation

Writes <out>/<checkpoint>/round<r>_val_predictions.csv and <out>/val_metrics.csv.
"""
import argparse
import os
import os.path as osp
import sys

import pandas as pd
import torch
import yaml

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from evaluate_rounds import build_network, dataset_opt, metrics, parse_rounds, predict, ScoreImageDataset3  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--exp', required=True)
    p.add_argument('--rounds', default='0-9')
    p.add_argument('--opt', required=True)
    p.add_argument('--images', default='datasets/FIQSDataset/images_512')
    p.add_argument('--out', required=True)
    p.add_argument('--batch_size', type=int, default=20)
    args = p.parse_args()

    with open(args.opt) as f:
        net_opt = yaml.safe_load(f)['network_g']
    device = torch.device('cuda')
    rows = []
    for r in parse_rounds(args.rounds):
        exp = args.exp.format(r=r)
        val_csv = osp.join(exp, 'models', f'{r}_test.csv')  # the authors' name for the validation split
        val = pd.read_csv(val_csv)
        gt = val['meanOpinionScore'].to_numpy(float)
        for ckpt in ('latest', 'best'):
            net = build_network(dict(net_opt)).to(device).eval()
            state = torch.load(osp.join(exp, 'models', f'{r}_net_g_{ckpt}.pth'), map_location=device)
            net.load_state_dict(state['params_ema'], strict=True)
            crops = predict(net, ScoreImageDataset3(dataset_opt(val_csv, args.images, True)), len(val),
                            args.batch_size, device)
            os.makedirs(osp.join(args.out, ckpt), exist_ok=True)
            pd.DataFrame({'file_name': val['file_name'], 'ground_truth': gt, 'prediction': crops.mean(1),
                          'crop_sd': crops.std(1)}).to_csv(
                osp.join(args.out, ckpt, f'round{r}_val_predictions.csv'), index=False)
            m = metrics(crops.mean(1), gt)
            rows.append({'round': r, 'checkpoint': ckpt, **m})
            print(f'round {r} {ckpt}: ' + ', '.join(f'{k} {v:.4f}' for k, v in m.items()), flush=True)
    pd.DataFrame(rows).to_csv(osp.join(args.out, 'val_metrics.csv'), index=False)


if __name__ == '__main__':
    main()
