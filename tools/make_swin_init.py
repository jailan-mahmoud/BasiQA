"""Initial weights for FTHNet's Swin backbone from ImageNet-pretrained Swin-Tiny (Strategy 6.5).

FTHNet-L's backbone has Swin-Tiny's layout (depths 2/2/6/2, 32 channels per attention head) but is
64 channels wide instead of 96, with 2/4/8/16 heads instead of 3/6/12/24. The weights are fitted by
weight selection (Xu et al., "Initializing Models with Larger Ones", ICLR 2024): every pretrained
tensor is cut down to the smaller shape by keeping a fixed, evenly spaced subset along each axis.
The subset is chosen consistently, so that the pieces still form a working network:

  - residual channels: in stage s the same 64*2^s of the 96*2^s channels everywhere (patch
    embedding, norms, attention and MLP inputs and outputs, patch merging, final norm)
  - attention: whole heads are kept (2 of 3 in stage 0, then 4 of 6, 8 of 12, 16 of 24), each
    with all 32 channels, for q, k and v alike and for the matching inputs of the projection
  - MLP hidden units: the same 256*2^s of the 384*2^s units in fc1's output and fc2's input
  - patch merging: the residual subset within each of the four concatenated neighbours
  - relative position bias: the kept heads, resized from window 7 (13 x 13) to the model's window
    (bicubic, as Swin itself does when fine-tuning at another window size)

With --embed_dim 96 the model is Swin-Tiny's width and every tensor is copied whole (only the
position bias is resized). Only backbone weights are written; FTHNet's own layers keep their random
initialisation. Load with path.pretrain_network_g and strict_load_g: false.

Usage:
    python tools/make_swin_init.py --out pretrained_weight/net_g_swinT_selected_C64.pth
"""
import argparse
import json
import os
import os.path as osp
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..', 'basiqa'))
from archs.fthnet4_arch import FTHNet4  # noqa: E402

TEACHER_C, TEACHER_HEADS, HEAD_DIM, DEPTHS = 96, 3, 32, (2, 2, 6, 2)


def even(n_big, n_small):
    """n_small evenly spaced indices out of n_big (all of them if equal)."""
    return torch.round(torch.linspace(0, n_big - 1, n_small)).long()


def heads_to_channels(heads, n_groups, group_size):
    """Channel indices of the kept heads, repeated for n_groups concatenated groups (q, k, v)."""
    per = (heads[:, None] * HEAD_DIM + torch.arange(HEAD_DIM)[None]).reshape(-1)
    return torch.cat([g * group_size + per for g in range(n_groups)])


def take(t, *idx):
    """Index t along its leading axes (None keeps an axis whole)."""
    for dim, i in enumerate(idx):
        if i is not None:
            t = t.index_select(dim, i)
    return t


def resize_bias(table, heads, window):
    old = int(round(table.shape[0] ** 0.5))
    new = 2 * window - 1
    t = table[:, heads].T.reshape(1, len(heads), old, old)
    if old != new:
        t = F.interpolate(t, size=(new, new), mode='bicubic', align_corners=False)
    return t.reshape(len(heads), new * new).T.contiguous()


def select(sd, c, window):
    ratio = c / TEACHER_C
    out = {}
    res = []  # residual channel subset per stage
    for s in range(4):
        cb, cs = TEACHER_C * 2 ** s, c * 2 ** s
        hb, hs = TEACHER_HEADS * 2 ** s, int(round(TEACHER_HEADS * ratio)) * 2 ** s
        r = even(cb, cs)
        res.append(r)
        heads = even(hb, hs)
        att = heads_to_channels(heads, 1, cb)
        qkv = heads_to_channels(heads, 3, cb)
        hid = even(4 * cb, 4 * cs)
        if s == 0:
            out['patch_embed.proj.weight'] = take(sd['patch_embed.proj.weight'], r)
            for k in ('patch_embed.proj.bias', 'patch_embed.norm.weight', 'patch_embed.norm.bias'):
                out[k] = take(sd[k], r)
        else:
            pb, pr = TEACHER_C * 2 ** (s - 1), res[s - 1]
            merged = torch.cat([g * pb + pr for g in range(4)])
            p = f'layers.{s}.downsample.'
            out[p + 'norm.weight'] = take(sd[p + 'norm.weight'], merged)
            out[p + 'norm.bias'] = take(sd[p + 'norm.bias'], merged)
            out[p + 'reduction.weight'] = take(sd[p + 'reduction.weight'], r, merged)
        for b in range(DEPTHS[s]):
            p = f'layers.{s}.blocks.{b}.'
            for n in ('norm1', 'norm2'):
                out[p + n + '.weight'] = take(sd[p + n + '.weight'], r)
                out[p + n + '.bias'] = take(sd[p + n + '.bias'], r)
            out[p + 'attn.qkv.weight'] = take(sd[p + 'attn.qkv.weight'], qkv, r)
            out[p + 'attn.qkv.bias'] = take(sd[p + 'attn.qkv.bias'], qkv)
            out[p + 'attn.proj.weight'] = take(sd[p + 'attn.proj.weight'], r, att)
            out[p + 'attn.proj.bias'] = take(sd[p + 'attn.proj.bias'], r)
            out[p + 'attn.relative_position_bias_table'] = resize_bias(
                sd[p + 'attn.relative_position_bias_table'], heads, window)
            out[p + 'mlp.fc1.weight'] = take(sd[p + 'mlp.fc1.weight'], hid, r)
            out[p + 'mlp.fc1.bias'] = take(sd[p + 'mlp.fc1.bias'], hid)
            out[p + 'mlp.fc2.weight'] = take(sd[p + 'mlp.fc2.weight'], r, hid)
            out[p + 'mlp.fc2.bias'] = take(sd[p + 'mlp.fc2.bias'], r)
    out['norm.weight'] = take(sd['norm.weight'], res[3])
    out['norm.bias'] = take(sd['norm.bias'], res[3])
    return {'bbone.' + k: v for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--teacher', default='swin_tiny_patch4_window7_224.ms_in1k', help='timm model name')
    p.add_argument('--embed_dim', type=int, default=64)
    p.add_argument('--window_size', type=int, default=12)
    p.add_argument('--out', default='pretrained_weight/net_g_swinT_selected_C64.pth')
    a = p.parse_args()
    import timm
    sd = timm.create_model(a.teacher, pretrained=True).state_dict()

    weights = select(sd, a.embed_dim, a.window_size)
    heads = [int(round(TEACHER_HEADS * a.embed_dim / TEACHER_C)) * 2 ** s for s in range(4)]
    net = FTHNet4(embed_dim=a.embed_dim, depths=list(DEPTHS), num_heads=heads, window_size=a.window_size)
    target = net.state_dict()
    bad = {k: (tuple(v.shape), tuple(target[k].shape)) for k, v in weights.items()
           if k not in target or v.shape != target[k].shape}
    if bad:
        raise SystemExit(f'shape mismatch: {bad}')
    missing = net.load_state_dict(weights, strict=False).missing_keys
    swin_missing = [k for k in missing if k.startswith(('bbone.patch_embed', 'bbone.layers', 'bbone.norm'))
                    and not k.endswith(('relative_position_index', 'attn_mask'))]
    if swin_missing:
        raise SystemExit(f'Swin weights not covered: {swin_missing}')
    n_loaded = sum(v.numel() for v in weights.values())
    n_total = sum(v.numel() for v in net.parameters())

    os.makedirs(osp.dirname(a.out) or '.', exist_ok=True)
    torch.save({'params': weights}, a.out)
    info = {'teacher': a.teacher, 'embed_dim': a.embed_dim, 'num_heads': heads, 'window_size': a.window_size,
            'tensors': len(weights), 'parameters_initialised': n_loaded, 'parameters_total': n_total,
            'method': 'weight selection (Xu et al., ICLR 2024), consistent evenly spaced subsets'}
    with open(osp.splitext(a.out)[0] + '.json', 'w') as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
