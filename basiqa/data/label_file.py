"""Optional training labels from a separate file (Strategies 6.2 and 6.3).

The per-round split files carry the released MOS. A dataset can instead take its target and a
per-image loss weight from another table, matched by file name (tools/build_targets.py writes one):

    label_file: ./datasets/FIQSDataset/targets.csv
    target_column: target_62    # optional: replaces the MOS as the training target
    weight_column: weight_63    # optional: per-image loss weight

Set these on the training dataset only, so validation and test keep measuring against the MOS.
"""
import numpy as np
import pandas as pd


def apply_label_file(opt, names, scores):
    """Return (scores, weights) for the image names; weights is None when no weight column is set."""
    path = opt.get('label_file')
    target_col, weight_col = opt.get('target_column'), opt.get('weight_column')
    if not path:
        if target_col or weight_col:
            raise ValueError('target_column / weight_column need label_file')
        return scores, None
    table = pd.read_csv(path).set_index('file_name')
    missing = [n for n in names if n not in table.index]
    if missing:
        raise ValueError(f'{len(missing)} images are not in {path}, e.g. {missing[:3]}')
    rows = table.loc[names]
    if target_col:
        scores = rows[target_col].to_numpy(float).tolist()
    weights = rows[weight_col].to_numpy(float) if weight_col else None
    if weights is not None and (not np.all(np.isfinite(weights)) or (weights < 0).any()):
        raise ValueError(f'{weight_col} in {path} has missing or negative values')
    return scores, weights
