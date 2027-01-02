"""Locate the field of view, optic disc and macula in every FQS image (Strategy 6.1 preprocessing).

Patch training samples more patches near the optic disc and macula. This tool finds them with
classic image processing, so no extra labels or models are needed:

- field of view (FOV): the camera's circular aperture, from the non-black pixels;
- optic disc: the strongest bright blob of disc size inside the FOV (difference of Gaussians);
- macula: the strongest dark blob at the anatomical distance from the disc (about 2-3.5 disc
  diameters, roughly level with it, towards the FOV centre).

Each landmark gets a contrast score (a robust z-score of the blob response within the FOV). The disc is
marked found above a contrast threshold; the macula is often faint, so its position comes mostly
from the anatomical rule and it is marked found whenever the disc is found off-centre and the
spot shows at least slight darkening. Many Reject images show neither structure (blur, haze,
artefacts); their patches then fall back to a uniform grid, as the proposal describes.

Coordinates are written as fractions of image width and height, so they apply to any resized copy
(the 512 cache, or the full-size originals used for patches).

Usage:
    python tools/locate_landmarks.py --images datasets/FIQSDataset/images_512 \
        --out datasets/FIQSDataset/landmarks.csv --sheet results/landmarks_check.png
"""
import argparse
import os
import os.path as osp
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

WORK = 512            # processing size (pixels)
DISC_FRAC = 1 / 7     # disc diameter as a fraction of the FOV diameter (typical for 45-degree cameras)
DISC_MIN_Z = 5.0      # contrast needed to accept a disc (checked by eye on a contact sheet)
MAC_MIN_Z = 0.5       # the macula is often faint: its position mostly comes from the disc, and this
                      # only rejects places with no darkening at all


def fov_circle(img):
    """Centre (x, y) and radius of the camera aperture, from the non-black pixels."""
    mask = (img.max(axis=2) > 20).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    area = mask.sum()
    if area < 0.05 * mask.size:
        h, w = mask.shape
        return w / 2, h / 2, min(h, w) / 2, mask
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean(), np.sqrt(area / np.pi), mask


def robust_z(resp, inside):
    vals = resp[inside]
    med = np.median(vals)
    mad = np.median(np.abs(vals - med)) * 1.4826 + 1e-6
    return (resp - med) / mad


def dog(gray, s1, s2):
    return cv2.GaussianBlur(gray, (0, 0), s1) - cv2.GaussianBlur(gray, (0, 0), s2)


def locate(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    h0, w0 = bgr.shape[:2]
    img = cv2.resize(bgr, (WORK, WORK), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32)
    cx, cy, rad, mask = fov_circle(img)
    yy, xx = np.mgrid[:WORK, :WORK]
    dist_c = np.hypot(xx - cx, yy - cy)
    dd = 2 * rad * DISC_FRAC  # expected disc diameter in pixels

    # disc: bright blob of disc size; red + green carry it (blue is noisy), edge glare is excluded
    gray = 0.5 * img[:, :, 0] + 0.5 * img[:, :, 1]
    inner = (dist_c < 0.88 * rad) & (mask > 0)
    dz = robust_z(dog(gray, dd / 4, dd), inner)
    dz[~inner] = -np.inf
    dy_, dx_ = np.unravel_index(np.argmax(dz), dz.shape)
    disc_z = float(dz[dy_, dx_])

    # macula: dark blob 2-3.5 disc diameters from the disc, roughly level with it, on the FOV-centre side
    green = img[:, :, 1]
    mz = -robust_z(dog(green, dd / 3, dd * 1.5), inner)
    d_disc = np.hypot(xx - dx_, yy - dy_)
    side = np.sign(cx - dx_) if abs(cx - dx_) > 0.1 * rad else 0
    ok = inner & (d_disc > 2.0 * dd) & (d_disc < 3.5 * dd) & (np.abs(yy - dy_) < 1.2 * dd)
    if side != 0:
        ok &= np.sign(xx - dx_) == side
    if ok.any():
        mz_ok = np.where(ok, mz, -np.inf)
        my_, mx_ = np.unravel_index(np.argmax(mz_ok), mz_ok.shape)
        mac_z = float(mz_ok[my_, mx_])
    else:
        my_, mx_, mac_z = cy, cx, float('nan')

    disc_found = disc_z >= DISC_MIN_Z
    # the side is ambiguous when the disc sits near the FOV centre; that case falls back to the grid
    mac_found = bool(disc_found and side != 0 and np.isfinite(mac_z) and mac_z >= MAC_MIN_Z
                     and np.hypot(mx_ - cx, my_ - cy) < 0.8 * rad)  # not at the FOV edge
    return {'file_name': osp.basename(path), 'width': w0, 'height': h0,
            'fov_x': cx / WORK, 'fov_y': cy / WORK, 'fov_r': rad / WORK,
            'disc_x': dx_ / WORK, 'disc_y': dy_ / WORK, 'disc_z': disc_z, 'disc_found': bool(disc_found),
            'macula_x': mx_ / WORK, 'macula_y': my_ / WORK, 'macula_z': mac_z, 'macula_found': mac_found}


def contact_sheet(df, images, out, n=40, size=200, seed=0):
    """Random images with the FOV circle, disc (cyan) and macula (yellow); dashed = not found."""
    rows = df.sample(min(n, len(df)), random_state=seed)
    cols = 8
    sheet = np.zeros((size * int(np.ceil(len(rows) / cols)), size * cols, 3), np.uint8)
    for k, (_, r) in enumerate(rows.iterrows()):
        im = cv2.resize(cv2.imread(osp.join(images, r.file_name)), (size, size))
        cv2.circle(im, (int(r.fov_x * size), int(r.fov_y * size)), int(r.fov_r * size), (128, 128, 128), 1)
        for name, color in (('disc', (255, 255, 0)), ('macula', (0, 255, 255))):
            p = (int(r[f'{name}_x'] * size), int(r[f'{name}_y'] * size))
            cv2.circle(im, p, int(r.fov_r * size * DISC_FRAC * 1.2), color, 2 if r[f'{name}_found'] else 1)
            if not r[f'{name}_found']:
                cv2.drawMarker(im, p, color, cv2.MARKER_TILTED_CROSS, 10, 1)
        cv2.putText(im, f'{r.file_name[:5]} d{r.disc_z:.0f} m{r.macula_z:.1f}', (3, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        y, x = divmod(k, cols)
        sheet[y * size:(y + 1) * size, x * size:(x + 1) * size] = im
    os.makedirs(osp.dirname(out) or '.', exist_ok=True)
    cv2.imwrite(out, sheet)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--images', default='datasets/FIQSDataset/images_512')
    parser.add_argument('--out', default='datasets/FIQSDataset/landmarks.csv')
    parser.add_argument('--sheet', default=None, help='optional PNG of random images with the landmarks drawn')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=0, help='process only the first N images (for testing)')
    args = parser.parse_args()

    names = sorted(n for n in os.listdir(args.images) if n.lower().endswith('.png'))
    if args.limit:
        names = names[:args.limit]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(locate, [osp.join(args.images, n) for n in names], chunksize=16))
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f'{len(df)} images: disc found {df.disc_found.mean():.1%}, macula found {df.macula_found.mean():.1%}')
    if args.sheet:
        contact_sheet(df, args.images, args.sheet)
        print(f'check sheet: {args.sheet}')


if __name__ == '__main__':
    main()
