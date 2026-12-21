"""E-D (inference only): can the source model's own features separate the pixels that a residual class absorbs?
Plan and decision rules: docs/PROBES_GENERALIZATION.md. Default: LoveDA rural->urban, absorber = background (0).
Run from code/ with PYTHONPATH=. (run_all.sh does this):

  python scripts/probe_residual.py --data-root <data>/rs_bench_v2/benchmarks/loveda_r2u \
      --source <runs_v2>/loveda_r2u/source/last.pth --output <repo>/probes_v2/ed_loveda_r2u

1. Fit on target_train, label-free: decoder features (768-d, 1/4 resolution, L2-normalised) of pixels the source
   model predicts as the absorber -> k-means with K clusters. Null descriptor for the same pixels: mean and std of
   the RGB values in each 4x4 cell (standardised) -> k-means with the same K. Class prototypes: mean normalised
   feature of pixels predicted with probability > 0.9.
2. Oracle headroom on target_eval (labels used; cross-fitted by image): each cluster takes the majority true class
   of its absorber-predicted pixels in one half of the images; that relabelling is scored on the other half.
3. Label-free separability on target_eval: AUROC of per-pixel scores for "true class != absorber" among the pixels
   predicted as absorber: runner-up probability, minus the margin, entropy, prototype-similarity gap. The rule uses
   the confidently predicted ones (absorber probability >= --confident): on all of them the scores mostly find
   boundary errors, which any segmenter shows, and the hosts already drop unconfident pixels.
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import benchmark
from benchmark import num_classes as NC
from scripts.dtst_phenology import _pixels
from scripts.probe_acquisition import miou_of, uniform
from train_SRMP_remote import ManifestDataset, load_checkpoint, make_model

SCORES = ('runner_up_prob', 'minus_margin', 'entropy', 'prototype_gap')


# ---------- pure helpers (tested in tests/test_probes.py) ----------
def kmeans(x, k, iters=50, seed=0):
    """k-means++ initialisation and Lloyd iterations; x (N, D) float tensor. Returns centres (k, D)."""
    gen = torch.Generator().manual_seed(seed)
    n = x.shape[0]
    first = int(torch.randint(n, (1,), generator=gen))
    centres = [x[first]]
    d2 = ((x - x[first]) ** 2).sum(1)
    for _ in range(1, k):
        i = int(torch.multinomial((d2 / d2.sum().clamp_min(1e-12)).cpu(), 1, generator=gen))
        centres.append(x[i])
        d2 = torch.minimum(d2, ((x - x[i]) ** 2).sum(1))
    centres = torch.stack(centres).clone()
    for _ in range(iters):
        assign = torch.cdist(x, centres).argmin(1)
        for j in range(k):
            members = assign == j
            if members.any():
                centres[j] = x[members].mean(0)
    return centres


def relabel(base, counts, absorber):
    """Cross-fitted oracle relabelling. counts (2, K, C): true-class counts of absorber-predicted pixels per image
    half and cluster. Each cluster of half h takes the majority class of the same cluster in the other half (no
    evidence there: it stays the absorber). Returns the new confusion matrix (true x predicted)."""
    new = base.copy()
    for h in (0, 1):
        other = counts[1 - h]
        for k in range(counts.shape[1]):
            if other[k].sum() == 0:
                continue
            target = int(other[k].argmax())
            new[:, absorber] -= counts[h, k]
            new[:, target] += counts[h, k]
    return new


def average_ranks(x):
    order = np.argsort(x, kind='mergesort')
    _, first, size = np.unique(x[order], return_index=True, return_counts=True)
    ranks = np.empty(len(x), float)
    ranks[order] = np.repeat(first + (size + 1) / 2.0, size)
    return ranks


def auroc(score, positive):
    """Mann-Whitney AUROC with average ranks for ties; None when one class is empty."""
    positive = positive.astype(bool)
    n1 = int(positive.sum()); n0 = len(score) - n1
    if n1 == 0 or n0 == 0:
        return None
    return float((average_ranks(score)[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def image_half(chip_path):
    """Deterministic half (0/1) of the image a chip comes from ('<image>_<x>_<y>.png')."""
    image_id = Path(chip_path).stem.rsplit('_', 2)[0]
    return zlib.crc32(image_id.encode()) % 2


def null_descriptor(t):
    """Mean and std of the RGB values in each 4x4 cell: (1, 6, H/4, W/4)."""
    px = _pixels(t)
    mean = F.avg_pool2d(px, 4)
    std = (F.avg_pool2d(px ** 2, 4) - mean ** 2).clamp_min(0).sqrt()
    return torch.cat([mean, std], 1)


# ---------- model passes ----------
def load_model(path, device):
    state = load_checkpoint(path)
    encoder, decoder = make_model(NC(), architecture=state.get('architecture', 'segformer_mit_b2_nvidia_mlp768'))
    encoder.load_state_dict(state['feature_extractor']); decoder.load_state_dict(state['classifier'])
    return encoder.to(device).eval(), decoder.to(device).eval()


def chip_tensor(path, device):
    with Image.open(path) as im:
        return ManifestDataset._tensor(im.convert('RGB'))[None].to(device)


def forward(encoder, decoder, t):
    """Normalised features (1, 768, h, w), logits (1, C, h, w) at 1/4 resolution, null descriptor (1, 6, h, w)."""
    fused = decoder.fuse_features(encoder(t)[1])
    logits = decoder.classify_fused(fused)
    null = null_descriptor(t)
    if null.shape[-2:] != fused.shape[-2:]:
        null = F.interpolate(null, size=fused.shape[-2:], mode='bilinear', align_corners=False)
    return F.normalize(fused, dim=1), logits, null


def flat(x):
    return x[0].flatten(1).T  # (h*w, D)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--absorber', type=int, default=0, help='residual class (LoveDA background = 0)')
    ap.add_argument('--fit-images', type=int, default=240, help='target_train chips used for the fit (label-free)')
    ap.add_argument('--pixel-stride', type=int, default=8, help='keep every k-th absorber pixel of the fit images')
    ap.add_argument('--max-fit', type=int, default=200000)
    ap.add_argument('--ks', default='4,16')
    ap.add_argument('--auroc-max', type=int, default=1000000)
    ap.add_argument('--confident', type=float, default=0.9, help='absorber probability of the cells rule D2 uses')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0, help='smoke tests only: at most this many target_eval chips')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    started = time.time()
    spec = benchmark.set_root(a.data_root)
    names = list(spec['classes'])
    C, ab = NC(), a.absorber
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    ks = [int(k) for k in a.ks.split(',')]
    encoder, decoder = load_model(a.source, device)

    # 1. fit on target_train (label-free)
    train = ManifestDataset(a.data_root, 'target_train', 'target', C, 512).rows
    fit_rows = uniform(train, a.fit_images, False)
    feats, nulls = [], []
    proto_sum = torch.zeros(C, 768, device=device); proto_n = torch.zeros(C, device=device)
    for image_path, _ in fit_rows:
        f, z, null = forward(encoder, decoder, chip_tensor(image_path, device))
        p = z.softmax(1); conf, pred = p.max(1)
        f, null, pred, conf = flat(f), flat(null), pred.flatten(), conf.flatten()
        sel = (pred == ab).nonzero().flatten()[::a.pixel_stride]
        feats.append(f[sel].half().cpu()); nulls.append(null[sel].cpu())
        sure = conf > 0.9
        proto_sum.index_add_(0, pred[sure], f[sure]); proto_n += torch.bincount(pred[sure], minlength=C).float()
    feats, nulls = torch.cat(feats).float(), torch.cat(nulls)
    if len(feats) < 10 * max(ks):
        raise SystemExit(f'only {len(feats)} absorber pixels in the fit images: too few for k-means')
    if len(feats) > a.max_fit:
        pick = torch.randperm(len(feats), generator=torch.Generator().manual_seed(a.seed))[:a.max_fit]
        feats, nulls = feats[pick], nulls[pick]
    null_mean, null_std = nulls.mean(0), nulls.std(0).clamp_min(1e-6)
    nulls = (nulls - null_mean) / null_std
    centres = {}
    for k in ks:
        centres[f'features_K{k}'] = kmeans(feats.to(device), k, seed=a.seed)
        centres[f'null_rgb_K{k}'] = kmeans(nulls.to(device), k, seed=a.seed)
    prototypes = F.normalize(proto_sum / proto_n.clamp_min(1)[:, None], dim=1)
    has_proto = proto_n > 0

    # 2-3. target_eval: base confusion, per-cluster true-class counts per image half, AUROC scores
    rows = ManifestDataset(a.data_root, 'target_eval', 'eval', C, 512).rows
    if a.limit:
        rows = rows[:a.limit]
    base = np.zeros((C, C), np.int64)
    counts = {m: np.zeros((2, cen.shape[0], C), np.int64) for m, cen in centres.items()}
    pool = {s: [] for s in SCORES}; positives = []; confident = []
    for image_path, label_path in rows:
        t = chip_tensor(image_path, device)
        with Image.open(label_path) as im:
            y = torch.from_numpy(np.array(im, dtype=np.int64)).to(device)
        f, z, null = forward(encoder, decoder, t)
        full = F.interpolate(z, size=tuple(y.shape), mode='bilinear', align_corners=False)[0].argmax(0)
        valid = y != 255
        base += torch.bincount(y[valid] * C + full[valid], minlength=C * C).reshape(C, C).cpu().numpy()
        h = image_half(image_path)
        absorbed = valid & (full == ab)
        null_n = (flat(null) - null_mean.to(device)) / null_std.to(device)
        for m, cen in centres.items():
            desc = flat(f) if m.startswith('features') else null_n
            cluster = torch.cdist(desc, cen).argmin(1).reshape(1, 1, *f.shape[-2:]).float()
            cluster = F.interpolate(cluster, size=tuple(y.shape), mode='nearest')[0, 0].long()
            k = centres[m].shape[0]
            counts[m][h] += torch.bincount(cluster[absorbed] * C + y[absorbed], minlength=k * C).reshape(k, C).cpu().numpy()
        # label-free scores at 1/4 resolution, on cells predicted as absorber with a valid label at the cell centre
        p = z.softmax(1)[0]; pred = p.argmax(0)
        y4 = y[2::4, 2::4][:pred.shape[0], :pred.shape[1]]
        cells = (pred == ab) & (y4 != 255)
        if cells.any():
            others = torch.cat([p[:ab], p[ab + 1:]])
            zz = z[0]; zo = torch.cat([zz[:ab], zz[ab + 1:]])
            fc = f[0][:, cells].T
            sims = fc @ prototypes.T
            sims_other = torch.where(has_proto[None], sims, torch.full_like(sims, -2.0))
            sims_other[:, ab] = -2.0
            pool['runner_up_prob'].append(others.max(0).values[cells].cpu().numpy())
            pool['minus_margin'].append((zo.max(0).values - zz[ab])[cells].cpu().numpy())
            pool['entropy'].append((-(p * p.clamp_min(1e-12).log()).sum(0))[cells].cpu().numpy())
            pool['prototype_gap'].append((sims_other.max(1).values - sims[:, ab]).cpu().numpy())
            positives.append((y4[cells] != ab).cpu().numpy())
            confident.append((p[ab][cells] >= a.confident).cpu().numpy())

    base_miou, _ = miou_of(base)
    relabelled = {}
    for m in centres:
        new = relabel(base, counts[m], ab)
        miou, iou = miou_of(new)
        relabelled[m] = dict(miou=miou, gain=miou - base_miou, iou={n: float(v) for n, v in zip(names, iou)},
                             cluster_majority={h: [names[int(c)] if counts[m][1 - h][k].sum() else names[ab]
                                                   for k, c in enumerate(counts[m][1 - h].argmax(1))] for h in (0, 1)})
    positives = np.concatenate(positives) if positives else np.zeros(0, bool)
    confident = np.concatenate(confident) if confident else np.zeros(0, bool)
    scores = {s: np.concatenate(v) if v else np.zeros(0) for s, v in pool.items()}
    rng = np.random.default_rng(a.seed)
    aurocs, auroc_pixels, auroc_positive_share = {}, {}, {}
    for subset, mask in (('all', np.ones(len(positives), bool)), ('confident', confident)):
        pick = np.flatnonzero(mask)
        if len(pick) > a.auroc_max:
            pick = np.sort(rng.choice(pick, a.auroc_max, replace=False))
        aurocs[subset] = {s: auroc(v[pick], positives[pick]) if len(pick) else None for s, v in scores.items()}
        auroc_pixels[subset] = int(len(pick))
        auroc_positive_share[subset] = float(positives[pick].mean()) if len(pick) else None
    best_auroc = max((v for v in aurocs['confident'].values() if v is not None), default=None)
    k_top = max(ks)
    d1 = relabelled[f'features_K{k_top}']['gain'] - relabelled[f'null_rgb_K{k_top}']['gain']
    rules = dict(D1_separable=dict(value=d1, passes=d1 >= 1.5),
                 D2_label_free=dict(value=best_auroc, passes=best_auroc is not None and best_auroc >= 0.70))
    _, base_iou = miou_of(base)
    out = dict(benchmark=spec['task'], source=str(a.source), absorber=names[ab], fit_images=len(fit_rows),
               fit_pixels=int(len(feats)), eval_images=len(rows), base_miou=base_miou,
               base_iou={n: float(v) for n, v in zip(names, base_iou)},
               base_pred_over_gt={n: (float(base[:, i].sum() / base[i].sum()) if base[i].sum() else None)
                                  for i, n in enumerate(names)},
               absorbed_share_of_true_class={n: (float(base[i, ab] / base[i].sum()) if base[i].sum() else None)
                                             for i, n in enumerate(names)},
               relabelled=relabelled, auroc=aurocs, auroc_pixels=auroc_pixels, confident=a.confident,
               auroc_positive_share=auroc_positive_share, rules=rules,
               labels_read='target_eval only: oracle relabelling (cross-fitted by image) and AUROC truth',
               minutes=(time.time() - started) / 60)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'residual.json').write_text(json.dumps(out, indent=2) + '\n')
    lines = [f"# Residual-class probe, {spec['task']}, absorber {names[ab]}", '',
             f'base mIoU {base_miou:.2f} on {len(rows)} target_eval chips; fit {len(feats)} pixels from '
             f'{len(fit_rows)} target_train chips', '', '| clustering | mIoU after cross-fitted oracle relabelling | gain |',
             '|---|---:|---:|']
    lines += [f"| {m} | {r['miou']:.2f} | {r['gain']:+.2f} |" for m, r in relabelled.items()]
    for subset, label in (('confident', f'confident absorber predictions (p >= {a.confident:g}; rule D2)'),
                          ('all', 'all absorber predictions (reported)')):
        lines += ['', f'AUROC (true class != absorber) on {label}, {auroc_pixels[subset]} cells, positive share '
                  f"{'n/a' if auroc_positive_share[subset] is None else f'{auroc_positive_share[subset]:.3f}'}: " +
                  ', '.join(f"{s} {'n/a' if v is None else f'{v:.3f}'}" for s, v in aurocs[subset].items())]
    lines += ['',
              'Rules: ' + '; '.join(f"{k} {'pass' if v['passes'] else 'no'}" for k, v in rules.items())]
    (a.output / 'RESIDUAL.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
