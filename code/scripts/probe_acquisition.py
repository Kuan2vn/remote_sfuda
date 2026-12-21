"""Inference-only probes for generalising PIC-ST: the leaf-off estimate in both directions (E-A) and the
ground-sample-distance rival explanation (E-B). Plan and decision rules: docs/PROBES_GENERALIZATION.md.
Source model only; nothing is trained. Run from code/ with PYTHONPATH=. (run_all.sh does this):

  python scripts/probe_acquisition.py --data-root <data>/rs_bench_v2/benchmarks/pd2vh_irrg \
      --source <runs_v2>/pd2vh_irrg/source/last.pth --sign 1 --output <repo>/probes_v2/ea_pd2vh_irrg
  E-B adds --unit tiles --scale r: whole tiles are rebuilt from their chips, resampled by r (Potsdam 5 cm -> 9 cm:
  5/9; Vaihingen 9 cm -> 5 cm: 9/5), cut into 512 px windows as the source model was trained, and the logits are
  resampled back to the native label grid for scoring.

Label-free estimate for the vegetation class c (ISPRS tree, LoveDA forest; ground classes as in picst_gate.py):
  D       median change of the margin m = z_c - max_{k != c} z_k under the leaf-off edit
          x' = mu_ground + 0.5 (x - mu_c) on the model's own c pixels (picst_gate.py's delta_hat is -D);
  D_rand  the same edit magnitude in a random spectral direction (control: is the change specific to leaf-off?);
  Delta   s * D, with the phenology sign s given by acquisition knowledge: +1 when the edit moves the target toward
          the source's state (source leaf-off, target leaf-on), -1 when it moves away (source leaf-on, target
          leaf-off; Delta is then PIC-ST v3's delta_hat), 0 when both share the state (no correction);
  pi*     share of probe pixels with m + Delta > 0 (pi_rand: the same with s * D_rand);
  b       -Q_{1-pi}(m) clipped between 0 and Delta: offset on logit c (> 0 a floor, < 0 a ceiling).
The estimate is made on target_train (deployment) and, to compare it with the truth on the same pixels, on a sample
of target_eval, whose labels only drop ignore pixels and give the true mass. Labels are read only to score offsets and
to compute true class masses. target_train is sampled as picst_gate.py does when --gate-json is given (sanity S1),
otherwise evenly over all units.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import benchmark
from benchmark import num_classes as NC
from scripts.dtst_phenology import _margin, _normalised, _pixels, leaf_off
from train_SRMP_remote import ManifestDataset, load_checkpoint, make_model

Image.MAX_IMAGE_PIXELS = None
CROP = 512
VEGETATION = {6: (3, (0, 2, 5)), 7: (5, (0, 4, 6))}  # number of classes -> (c, ground classes), as picst_gate.py
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


# ---------- pure helpers (tested in tests/test_probes.py) ----------
def positions(length, crop=CROP, stride=CROP):
    """Window starts covering [0, length), the last one flush with the end (as prepare_benchmarks.py)."""
    crop = min(crop, length)
    return sorted({min(i * stride, length - crop) for i in range(math.ceil((length - crop) / stride) + 1)})


def bounded_offset(margins, mass, delta):
    """Offset b such that a share `mass` of the margins satisfies m + b > 0, clipped between 0 and delta."""
    if delta == 0 or margins.size == 0:
        return 0.0
    b = -float(np.quantile(margins, 1.0 - min(max(mass, 0.0), 1.0)))
    return float(min(max(b, min(0.0, delta)), max(0.0, delta)))


def closure(estimate, hard, truth):
    """Share of the source model's mass error |log(hard / truth)| removed by an estimate: 1 exact, 0 none, < 0 worse."""
    if not (estimate and hard and truth) or min(estimate, hard, truth) <= 0 or abs(math.log(hard / truth)) < 1e-9:
        return None
    return 1.0 - abs(math.log(estimate / truth)) / abs(math.log(hard / truth))


def summarise_estimate(changes, changes_rand, margins, sign):
    """D, D_rand, Delta, Delta_rand, pi*, pi_rand from the pooled margin changes and the probe margins."""
    D = float(np.median(np.concatenate(changes))) if changes else None
    D_rand = float(np.median(np.concatenate(changes_rand))) if changes_rand else None
    delta = sign * D if D is not None else 0.0
    delta_rand = sign * D_rand if D_rand is not None else 0.0
    pi = lambda d: float(np.mean(margins + d > 0)) if margins.size else None  # noqa: E731
    return dict(D=D, D_rand=D_rand, Delta=delta, Delta_rand=delta_rand, pi_star=pi(delta), pi_rand=pi(delta_rand))


def chip_position(path):
    """'<tile>_<x>_<y>.png' -> (tile, x, y); tile names may contain '_' (Potsdam '2_13')."""
    match = re.fullmatch(r'(.+)_(\d+)_(\d+)', Path(path).stem)
    if not match:
        raise ValueError(f'unexpected chip name {path}')
    return match.group(1), int(match.group(2)), int(match.group(3))


def units(rows, unit):
    """[(unit id, [(x, y, image path, label path or None), ...])]: every chip alone, or whole tiles (sorted)."""
    if unit == 'chips':
        return [(Path(image).stem, [(0, 0, image, label)]) for image, label in rows]
    tiles = {}
    for image, label in rows:
        tile, x, y = chip_position(image)
        tiles.setdefault(tile, []).append((x, y, image, label))
    return sorted(tiles.items())


def unit_size(parts):
    with Image.open(parts[0][2]) as im:
        width, height = im.size
    return max(y for _, y, _, _ in parts) + height, max(x for x, _, _, _ in parts) + width


def load_unit(parts):
    """Stitch one unit: uint8 image (H, W, 3) and int64 label (H, W) or None; every pixel must be covered."""
    H, W = unit_size(parts)
    image = np.zeros((H, W, 3), np.uint8)
    label = None if parts[0][3] is None else np.full((H, W), 255, np.int64)
    covered = np.zeros((H, W), bool)
    for x, y, image_path, label_path in parts:
        with Image.open(image_path) as im:
            chip = np.asarray(im.convert('RGB'))
        h, w = chip.shape[:2]
        image[y:y + h, x:x + w] = chip
        covered[y:y + h, x:x + w] = True
        if label is not None:
            with Image.open(label_path) as im:
                label[y:y + h, x:x + w] = np.asarray(im, dtype=np.int64)
    if not covered.all():
        raise ValueError(f'chips do not cover their tile: {parts[0][2]}')
    return image, label


def scaled(n, scale):
    return max(1, round(n * scale))


def to_tensor(image, scale, device):
    """Resample a uint8 image by `scale` (bicubic, as EvaluationImages) and normalise as ManifestDataset._tensor."""
    if scale != 1:
        h, w = image.shape[:2]
        image = np.asarray(Image.fromarray(image).resize((scaled(w, scale), scaled(h, scale)), Image.Resampling.BICUBIC))
    array = image.transpose(2, 0, 1).astype(np.float32) / 255.0
    return torch.from_numpy((array - MEAN) / STD)[None].to(device)


def resample_label(label, scale, device):
    if label is None:
        return None
    if scale != 1:
        h, w = label.shape
        label = np.asarray(Image.fromarray(label.astype(np.uint8), mode='L')
                           .resize((scaled(w, scale), scaled(h, scale)), Image.Resampling.NEAREST), dtype=np.int64)
    return torch.from_numpy(label).to(device)


def infer(model, t):
    """Logits (1, C, H, W) of a normalised tensor of any size: 512 px sliding windows, overlaps averaged."""
    H, W = t.shape[-2:]
    if H <= CROP and W <= CROP:
        return model(t)
    out = None
    count = torch.zeros((1, 1, H, W), device=t.device)
    hh, ww = min(CROP, H), min(CROP, W)
    for y in positions(H):
        for x in positions(W):
            z = model(t[..., y:y + hh, x:x + ww])
            if out is None:
                out = torch.zeros((1, z.shape[1], H, W), device=t.device)
            out[..., y:y + hh, x:x + ww] += z
            count[..., y:y + hh, x:x + ww] += 1
    return out / count


def offset_confusion(z, y, c, offsets):
    """Confusion matrices (true x predicted) of logits z (C, N) and labels y (N) with each offset added to logit c."""
    C = z.shape[0]
    others = torch.cat([z[:c], z[c + 1:]])
    best, index = others.max(0)
    index = index + (index >= c).long()
    mats = []
    for b in offsets:
        pred = torch.where(z[c] + b > best, torch.full_like(index, c), index)
        mats.append(torch.bincount(y * C + pred, minlength=C * C).reshape(C, C).cpu().numpy())
    return mats


def miou_of(matrix):
    """mIoU like the trainer: classes with an empty union are NaN and skipped."""
    inter = np.diag(matrix).astype(float)
    union = matrix.sum(0) + matrix.sum(1) - np.diag(matrix)
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    return float(np.nanmean(iou) * 100), iou * 100


def uniform(items, count, gate_rule):
    """picst_gate.py's sample (every k-th, first `count`) or an evenly spread one."""
    if gate_rule:
        return items[::max(1, len(items) // count)][:count]
    index = sorted(set(np.linspace(0, len(items) - 1, min(count, len(items))).round().astype(int).tolist()))
    return [items[i] for i in index]


# ---------- model passes ----------
def load_model(path, device):
    state = load_checkpoint(path)
    encoder, classifier = make_model(NC(), architecture=state.get('architecture', 'segformer_mit_b2_nvidia_mlp768'))
    encoder.load_state_dict(state['feature_extractor']); classifier.load_state_dict(state['classifier'])
    encoder, classifier = encoder.to(device).eval(), classifier.to(device).eval()
    return lambda x: classifier(encoder(x)[1], x.shape[-2:])


def probe_windows(rows, unit, scale, count, device, labelled, gate_rule):
    """Sampled 512 px windows of the resampled units with their (resampled) labels when `labelled`.
    Chips at scale 1 with gate_rule reproduce picst_gate.py's probe set exactly."""
    us = units(rows, unit)
    if unit == 'chips':
        for _, parts in uniform(us, count, gate_rule):
            image, label = load_unit(parts)
            yield to_tensor(image, scale, device), resample_label(label, scale, device) if labelled else None
        return
    sizes = [unit_size(parts) for _, parts in us]
    every = [(i, y, x) for i, (H, W) in enumerate(sizes)
             for y in positions(scaled(H, scale)) for x in positions(scaled(W, scale))]
    chosen = uniform(every, count, gate_rule)
    for i in sorted({w[0] for w in chosen}):
        image, label = load_unit(us[i][1])
        t = to_tensor(image, scale, device)
        lab = resample_label(label, scale, device) if labelled else None
        hh, ww = min(CROP, t.shape[-2]), min(CROP, t.shape[-1])
        for _, y, x in (w for w in chosen if w[0] == i):
            yield t[..., y:y + hh, x:x + ww], None if lab is None else lab[y:y + hh, x:x + ww]


@torch.no_grad()
def estimate(model, windows, c, ground, sign, stride, seed):
    """Label-free estimate on probe windows; labels, when present, only restrict pixels to valid ones and give pi_GT."""
    gen = torch.Generator().manual_seed(seed)
    changes, changes_rand, margins = [], [], []
    n = soft = hard = gt = 0.0
    count = edited_windows = 0
    for t, label in windows:
        count += 1
        z = model(t); pred = z.argmax(1); px = _pixels(t); m = _margin(z, c)
        ground_mask = torch.zeros_like(pred, dtype=torch.bool)
        for g in ground:
            ground_mask |= pred == g
        a = torch.full((1, 1, 1, 1), .5, device=t.device)
        direction = F.normalize(torch.randn(1, 3, 1, 1, generator=gen), dim=1).to(t.device)  # drawn for every window
        edited, ok = leaf_off(px, pred == c, ground_mask, a, fallback=False)
        if ok.sum() >= 200:  # picst_gate.py rule
            edited_windows += 1
            changes.append((_margin(model(_normalised(edited)), c) - m)[ok][::16].cpu().numpy())
            edited_r, ok_r = leaf_off(px, pred == c, ground_mask, a, fallback=False, direction=direction)
            changes_rand.append((_margin(model(_normalised(edited_r)), c) - m)[ok_r][::16].cpu().numpy())
        keep = torch.ones_like(pred, dtype=torch.bool) if label is None else (label != 255)[None]
        margins.append(m[keep][::stride].cpu().numpy())
        n += float(keep.sum()); soft += float(z.softmax(1)[:, c][keep].sum()); hard += float((pred == c)[keep].sum())
        if label is not None:
            gt += float((label == c)[keep[0]].sum())
    margins = np.concatenate(margins) if margins else np.zeros(0)
    result = summarise_estimate(changes, changes_rand, margins, sign)
    result.update(windows=count, edited_windows=edited_windows, hard=hard / max(n, 1), soft=soft / max(n, 1))
    if gt:
        result['gt'] = gt / max(n, 1)
        result['closure_star'] = closure(result['pi_star'], result['hard'], result['gt'])
        result['closure_rand'] = closure(result['pi_rand'], result['hard'], result['gt'])
    return result, margins


@torch.no_grad()
def score(model, rows, unit, scale, c, offsets, device):
    """Confusion matrices on a labelled split for each offset on logit c, at the native label grid."""
    C = NC()
    mats = np.zeros((len(offsets), C, C), np.int64)
    for _, parts in units(rows, unit):
        image, label = load_unit(parts)
        y = torch.from_numpy(label).to(device)
        z = infer(model, to_tensor(image, scale, device))
        if z.shape[-2:] != y.shape:
            z = F.interpolate(z, size=tuple(y.shape), mode='bilinear', align_corners=False)
        valid = y != 255
        mats += np.stack(offset_confusion(z[0][:, valid], y[valid], c, offsets))
        del z
    return mats


def describe_matrix(mat, names):
    miou, iou = miou_of(mat)
    pred, true = mat.sum(0), mat.sum(1)
    return dict(miou=miou, iou={n: float(v) for n, v in zip(names, iou)},
                pred_over_gt={n: (float(p / t) if t else None) for n, p, t in zip(names, pred, true)})


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--sign', type=int, choices=(-1, 0, 1), required=True,
                    help='+1 source leaf-off/target leaf-on, -1 source leaf-on/target leaf-off, 0 same state')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--unit', choices=('chips', 'tiles'), default='chips')
    ap.add_argument('--scale', type=float, default=1.0, help='resampling factor of the target imagery (E-B)')
    ap.add_argument('--probe', type=int, default=240, help='probe windows (target_train) and eval-sample windows')
    ap.add_argument('--stride', type=int, default=16, help='keep every k-th probe pixel for the quantiles')
    ap.add_argument('--grid', default='-6:6:0.25', help='oracle offset grid lo:hi:step (labels; headroom only)')
    ap.add_argument('--gate-json', type=Path, help='sanity S1: compare -D with this gate.json delta_hat')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0, help='smoke tests only: at most this many units per split')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    started = time.time()
    spec = benchmark.set_root(a.data_root)
    names = list(spec['classes'])
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    c, ground = VEGETATION[NC()]
    model = load_model(a.source, device)
    rows = {s: ManifestDataset(a.data_root, s, 'target' if s == 'target_train' else 'eval', NC(), CROP).rows
            for s in ('target_train', 'target_dev', 'target_eval')}
    if a.limit:
        for s, r in rows.items():
            keep = {uid for uid, _ in units(r, a.unit)[:a.limit]}
            rows[s] = [row for row in r if (Path(row[0]).stem if a.unit == 'chips' else chip_position(row[0])[0]) in keep]

    gate_rule = a.unit == 'chips' and a.scale == 1 and a.gate_json is not None  # S1 needs the gate's own sample
    train, m_train = estimate(model, probe_windows(rows['target_train'], a.unit, a.scale, a.probe, device, False,
                                                   gate_rule), c, ground, a.sign, a.stride, a.seed)
    held, _ = estimate(model, probe_windows(rows['target_eval'], a.unit, a.scale, a.probe, device, True, False),
                       c, ground, a.sign, a.stride, a.seed)
    named = {'zero': 0.0,
             'restore': bounded_offset(m_train, train['pi_star'], train['Delta']),
             'random': bounded_offset(m_train, train['pi_rand'], train['Delta_rand'])}
    lo, hi, step = (float(v) for v in a.grid.split(':'))
    grid = [float(v) for v in np.round(np.arange(lo, hi + step / 2, step), 6)]
    scores = {}
    for split in ('target_eval', 'target_dev'):
        mats = score(model, rows[split], a.unit, a.scale, c, list(named.values()) + grid, device)
        record = {k: describe_matrix(m, names) for k, m in zip(named, mats)}
        grid_miou = [miou_of(m)[0] for m in mats[len(named):]]
        best = int(np.nanargmax(grid_miou))
        record['oracle'] = dict(offset=grid[best], **describe_matrix(mats[len(named) + best], names))
        record['offsets'] = named
        scores[split] = record

    test = scores['target_eval']
    ratio = test['zero']['pred_over_gt'][names[c]]
    gain = test['restore']['miou'] - test['zero']['miou']
    c_star, c_rand = held.get('closure_star'), held.get('closure_rand')
    rules = dict(
        A1_gap=dict(value=ratio, passes=ratio is not None and not 0.8 <= ratio <= 1.25),
        A2_estimate=dict(value=c_star, passes=c_star is not None and c_star >= 0.5),
        A3_specific=dict(value=[c_star, c_rand], passes=c_star is not None and c_star >= 0.5
                         and c_star >= 2 * max(c_rand or 0.0, 0.0)),
        A4_gain=dict(value=gain, passes=gain >= 1.0, decides=False))  # reported: see docs, decision rules
    if a.gate_json and a.gate_json.is_file() and a.sign == -1:
        gate = json.loads(a.gate_json.read_text())['delta_hat'].get(names[c])
        rules['S1_reproduces_gate'] = dict(value=[train['Delta'], gate],
                                           passes=gate is not None and abs(train['Delta'] - gate) <= 0.05)
    out = dict(benchmark=spec['task'], source=str(a.source), sign=a.sign, unit=a.unit, scale=a.scale,
               vegetation_class=names[c], ground_classes=[names[g] for g in ground], probe=a.probe, limit=a.limit,
               estimate_target_train=train, estimate_target_eval_sample=held, scores=scores, rules=rules,
               labels_read='target_eval and target_dev, for scoring and true masses only',
               minutes=(time.time() - started) / 60)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'probe.json').write_text(json.dumps(out, indent=2) + '\n')
    fmt = lambda v: 'n/a' if v is None else (f'{v:.3f}' if isinstance(v, float) else str(v))  # noqa: E731
    lines = [f"# Probe {a.output.name}: {spec['task']}, s = {a.sign}, unit {a.unit}, scale {a.scale:g}", '',
             f"target_train: D {fmt(train['D'])}, D_rand {fmt(train['D_rand'])}, Delta {fmt(train['Delta'])}, "
             f"pi* {fmt(train['pi_star'])}, pi_rand {fmt(train['pi_rand'])}, argmax {fmt(train['hard'])}, "
             f"soft {fmt(train['soft'])} ({train['edited_windows']}/{train['windows']} windows edited)",
             f"target_eval sample: pi* {fmt(held['pi_star'])}, pi_rand {fmt(held['pi_rand'])}, argmax "
             f"{fmt(held['hard'])}, GT {fmt(held.get('gt'))}; closure pi* {fmt(c_star)}, random {fmt(c_rand)}", '',
             '| split | offset | b | mIoU | ' + f'{names[c]} IoU | {names[c]} pred/GT |', '|---|---|---:|---:|---:|---:|']
    for split, record in scores.items():
        for k in (*named, 'oracle'):
            b = record['oracle']['offset'] if k == 'oracle' else named[k]
            r = record[k]
            lines.append(f"| {split} | {k} | {b:.2f} | {r['miou']:.2f} | {r['iou'][names[c]]:.2f} | "
                         f"{fmt(r['pred_over_gt'][names[c]])} |")
    lines += ['', 'Rules: ' + '; '.join(f"{k} {'pass' if v['passes'] else 'no'}" for k, v in rules.items())]
    (a.output / 'PROBE.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
