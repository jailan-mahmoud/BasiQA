"""Whole-image view plus full-resolution patches (Strategy 6.1).

Each item holds several views of one image, stacked into one tensor of shape (V, 3, S, S):

- global views: the baseline input, a crop of the image resized to 512 x 512. They keep brightness,
  colour and framing, and show whether the optic disc is in the picture at all;
- patches: S x S crops cut from the full-size original (about 1942 pixels high), which keep the
  focus and texture detail that resizing removes.

The model scores every view and combines them into one image score (HyperIQAPatchModel).

Training (fixed_views false): one random global crop, exactly as in the baseline, plus num_patches
patches. A patch is centred near the optic disc or macula with probability landmark_prob (when the
landmark was found, see tools/locate_landmarks.py), otherwise anywhere in the central part of the
field of view. Images where neither landmark was found use only the uniform sampling.

Test (fixed_views true): the baseline's 10 fixed TenCrop views, plus a fixed set of patches: one on
the disc and one on the macula when found, and a grid covering the field of view. The same image
always gives the same views.

Options (in addition to those of ScoreImageDataset3):
    full_image_folder (str): folder of the full-size originals (same file names).
    landmarks_csv (str): output of tools/locate_landmarks.py.
    patch_size (int): patch side in full-size pixels. Default: image_size.
    num_patches (int): patches per image in training. Default: 1.
    landmark_prob (float): chance that a training patch is centred on a landmark. Default: 0.5.
    jitter (float): random shift of a landmark patch, as a fraction of the patch size. Default: 0.25.
    fixed_views (bool): deterministic test views (see above). Default: false.
    grid (int): test grid of grid x grid candidate centres, kept inside the FOV. Default: 4.
"""
import os

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch.utils import data as data
from torchvision.transforms.functional import normalize

from utils.registry import DATASET_REGISTRY
from .transforms import augment3
from .label_file import apply_label_file

FOV_SAMPLE = 0.75   # uniform patch centres lie within this fraction of the FOV radius
FOV_GRID = 0.6      # outermost test-grid centre, as a fraction of the FOV radius


@DATASET_REGISTRY.register()
class PatchScoreDataset(data.Dataset):

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.mean, self.std = opt.get('mean'), opt.get('std')
        self.size = opt['image_size']
        self.patch = opt.get('patch_size', self.size)
        self.num_patches = opt.get('num_patches', 1)
        self.landmark_prob = opt.get('landmark_prob', 0.5)
        self.jitter = opt.get('jitter', 0.25)
        self.fixed = opt.get('fixed_views', False)
        self.grid = opt.get('grid', 4)
        self.flip = opt.get('flip', False)
        self.global_folder = opt['image_folder']
        self.full_folder = opt['full_image_folder']

        csv_path = opt['csv_path']
        table = pd.read_excel(csv_path) if csv_path.lower().endswith(('.xlsx', '.xls')) else pd.read_csv(csv_path)
        names = table['file_name'].tolist()
        scores = (table['meanOpinionScore'].to_numpy(float)
                  if 'meanOpinionScore' in table.columns else np.full(len(names), np.nan))
        scores, weights = apply_label_file(opt, names, list(scores))  # Strategies 6.2, 6.3; off by default
        scores = np.asarray(scores, float) / opt['full_score']
        repeat = opt.get('augment_ratio') or 1
        if self.fixed:
            repeat = 1  # every view of an image is already in its one item
        self.names = names * repeat
        self.scores = np.tile(scores, repeat)
        self.weights = None if weights is None else np.tile(weights, repeat)

        lm = pd.read_csv(opt['landmarks_csv']).set_index('file_name')
        missing = set(names) - set(lm.index)
        if missing:
            raise ValueError(f'{len(missing)} images have no landmarks in {opt["landmarks_csv"]}, e.g. {sorted(missing)[:3]}')
        self.landmarks = lm.loc[sorted(set(names))].to_dict('index')

    # ---- patch geometry (in full-size pixels) ----
    def _landmark_centres(self, lm, w, h):
        out = []
        for name in ('disc', 'macula'):
            if lm[f'{name}_found']:
                out.append((lm[f'{name}_x'] * w, lm[f'{name}_y'] * h))
        return out

    def _fov(self, lm, w, h):
        # the FOV is a circle in the original; fov_r is a fraction of the (square) 512 working image,
        # so scale it by the height (the originals are about square, width 1942-2005, height 1942)
        return lm['fov_x'] * w, lm['fov_y'] * h, lm['fov_r'] * h

    def _crop(self, img, cx, cy):
        w, h = img.size
        p = self.patch
        x0 = int(round(min(max(cx - p / 2, 0), w - p)))
        y0 = int(round(min(max(cy - p / 2, 0), h - p)))
        return img.crop((x0, y0, x0 + p, y0 + p))

    def _train_centres(self, lm, w, h, rng):
        fx, fy, fr = self._fov(lm, w, h)
        marks = self._landmark_centres(lm, w, h)
        centres = []
        for _ in range(self.num_patches):
            if marks and rng.random() < self.landmark_prob:
                mx, my = marks[rng.integers(len(marks))]
                j = self.jitter * self.patch
                centres.append((mx + rng.uniform(-j, j), my + rng.uniform(-j, j)))
            else:
                r = FOV_SAMPLE * fr * np.sqrt(rng.random())  # uniform over the disc-shaped area
                a = rng.uniform(0, 2 * np.pi)
                centres.append((fx + r * np.cos(a), fy + r * np.sin(a)))
        return centres

    def _test_centres(self, lm, w, h):
        fx, fy, fr = self._fov(lm, w, h)
        centres = self._landmark_centres(lm, w, h)
        steps = np.linspace(-FOV_GRID, FOV_GRID, self.grid)
        for dy in steps:
            for dx in steps:
                if np.hypot(dx, dy) <= FOV_SAMPLE:
                    centres.append((fx + dx * fr, fy + dy * fr))
        return centres

    # ---- items ----
    def _to_tensor(self, img):
        t = torchvision.transforms.functional.to_tensor(img)
        if self.mean is not None or self.std is not None:
            normalize(t, self.mean, self.std, inplace=True)
        return t

    def __getitem__(self, index):
        name = self.names[index]
        score = float(self.scores[index])
        small = Image.open(os.path.join(self.global_folder, name)).convert('RGB')
        full = Image.open(os.path.join(self.full_folder, name)).convert('RGB')
        lm = self.landmarks[name]
        w, h = full.size

        if self.fixed:
            small = torchvision.transforms.Resize((512, 512))(small)
            globals_ = list(torchvision.transforms.TenCrop(self.size)(small))
            patches = [self._crop(full, cx, cy) for cx, cy in self._test_centres(lm, w, h)]
        else:
            rng = np.random.default_rng(torch.randint(0, 2 ** 31, (1,)).item())  # follows the worker seed
            globals_ = [augment3(small, resize=True, flip=self.flip, patch_size=self.size)]
            patches = [self._crop(full, cx, cy) for cx, cy in self._train_centres(lm, w, h, rng)]
            if self.flip:
                patches = [p.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else p for p in patches]
        if self.patch != self.size:
            patches = [p.resize((self.size, self.size), Image.BICUBIC) for p in patches]

        views = [g if torch.is_tensor(g) else torchvision.transforms.functional.to_tensor(g) for g in globals_]
        if self.mean is not None or self.std is not None:
            views = [normalize(v, self.mean, self.std) for v in views]
        views += [self._to_tensor(p) for p in patches]
        is_global = torch.zeros(len(views), dtype=torch.bool)
        is_global[:len(globals_)] = True
        item = {'image': torch.stack(views), 'is_global': is_global, 'score': score,
                'img_path': os.path.join(self.full_folder, name)}
        if self.weights is not None:
            item['weight'] = float(self.weights[index])
        return item

    def __len__(self):
        return len(self.names)
