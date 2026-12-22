"""Cache the FQS images at 512 x 512, the size the training and test loaders resize to first.

ScoreImageDataset3 resizes every 1024 x 1024 image to 512 x 512 (torchvision Resize, PIL
bilinear) before cropping. Doing that once here and saving lossless PNGs gives the loader
identical input (PIL returns an unchanged copy when asked to resize to the current size),
removes the 1024-pixel decode from every training step, and shrinks the dataset from about
9 GB to about 1 GB, small enough to upload to Kaggle.

Usage:
    python tools/cache_resized.py --src datasets/FIQSDataset/images --dst datasets/FIQSDataset/images_512
"""
import argparse
import os
import os.path as osp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torchvision
from PIL import Image

RESIZE = torchvision.transforms.Resize((512, 512))


def convert(args):
    src, dst = args
    if not osp.exists(dst):
        RESIZE(Image.open(src).convert('RGB')).save(dst)
    return dst


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--src', required=True)
    parser.add_argument('--dst', required=True)
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    args = parser.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    names = sorted(n for n in os.listdir(args.src) if n.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp')))
    # keep each file name exactly (FQS uses upper-case .PNG) so the label files still match; PNG is lossless
    if any(not n.lower().endswith('.png') for n in names):
        raise ValueError('non-PNG source images: saving them as PNG would need new names; extend this tool first')
    jobs = [(osp.join(args.src, n), osp.join(args.dst, n)) for n in names]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(convert, jobs, chunksize=16), 1):
            if i % 250 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)}', flush=True)

    # check: loading a cached image through the loader's resize gives the on-the-fly pixels exactly
    for src, dst in jobs[:: max(1, len(jobs) // 20)]:
        on_the_fly = np.asarray(RESIZE(Image.open(src).convert('RGB')))
        cached = np.asarray(RESIZE(Image.open(dst).convert('RGB')))
        if not np.array_equal(on_the_fly, cached):
            raise RuntimeError(f'cached image differs from on-the-fly resize: {dst}')
    print('check passed: cached images match the on-the-fly resize exactly')


if __name__ == '__main__':
    main()
