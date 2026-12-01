"""PIC-ST gate G for an rs_bench_v2 benchmark, decided once before adaptation (labels: target_dev only).

For each a-priori vegetation candidate c (with its ground classes):
  delta_hat_c = median teacher-margin drop of c under the leaf-off counterfactual x' = mu_ground + 0.5 (x - mu_c)
                on the source model's own c-pixels of (a sample of) target_train - label-free;
  gain_c      = dev mIoU with +delta_hat_c added to logit c, minus dev mIoU at offset 0 (source model, test-time).
Rule (registered 11/2026): enable every candidate with gain_c >= +1, provided the joint forecast (all enabled
offsets together) is >= the best single candidate; otherwise keep only the best single one.
Output: gate.json (all numbers) and picst_settings.json (C0 on the enabled classes, plausible C1 on the C1 class),
or {"enabled": []} when nothing passes, in which case PIC-ST equals its host on this benchmark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import benchmark
from benchmark import num_classes as NC
from scripts.diagnose_crots_remote import EvaluationImages
from scripts.dtst_phenology import _margin, _normalised, _pixels, leaf_off
from train_SRMP_remote import ManifestDataset, load_checkpoint, make_model

ROOT = Path(__file__).resolve().parents[1]
# candidate -> ground classes (ids); ISPRS: 0 impervious, 2 low veg, 3 tree, 5 clutter.
# LoveDA: 0 background, 4 barren, 5 forest, 6 agriculture (same roles as the 11/2026 pre-registration).
CANDIDATES = {6: {3: (0, 2, 5), 2: (0, 5)}, 7: {5: (0, 4, 6), 6: (0,)}}
C1_PREFERENCE = {6: 3, 7: 5}  # C1 edits this class when it is enabled (tree / forest)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--template', type=Path, default=ROOT / 'kaggle_settings/pheno_c0_c1plaus.json')
    ap.add_argument('--train-sample', type=int, default=240)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--eval-split', default='target_dev', help='diagnostics only; the registered gate reads target_dev')
    a = ap.parse_args()
    spec = benchmark.set_root(a.data_root)
    device = torch.device(a.device)
    state = load_checkpoint(a.source)
    encoder, classifier = make_model(NC(), architecture=state['architecture'])
    encoder.load_state_dict(state['feature_extractor']); classifier.load_state_dict(state['classifier'])
    encoder, classifier = encoder.to(device).eval(), classifier.to(device).eval()
    logits_of = lambda x: classifier(encoder(x)[1], x.shape[-2:])
    candidates = CANDIDATES[NC()]

    rows = ManifestDataset(a.data_root, 'target_train', 'target', NC(), 512).rows
    rows = rows[::max(1, len(rows) // a.train_sample)][:a.train_sample]
    drops = {c: [] for c in candidates}
    from PIL import Image
    for image_path, _ in rows:
        with Image.open(image_path) as im:
            t = ManifestDataset._tensor(im.convert('RGB'))[None].to(device)
        z = logits_of(t); pred = z.argmax(1); px = _pixels(t)
        for c, ground_classes in candidates.items():
            ground = torch.zeros_like(pred, dtype=torch.bool)
            for g in ground_classes:
                ground |= pred == g
            edited, ok = leaf_off(px, pred == c, ground, torch.full((1, 1, 1, 1), .5, device=device), fallback=False)
            if ok.sum() >= 200:
                drops[c].append((_margin(z, c) - _margin(logits_of(_normalised(edited)), c))[ok][::16].cpu().numpy())
    delta = {c: float(np.median(np.concatenate(v))) if v else None for c, v in drops.items()}

    dev = EvaluationImages(a.data_root, a.eval_split, NC(), 0, 0)
    offsets = {'zero': {}}
    for c, d in delta.items():
        if d is not None:
            offsets[str(c)] = {c: d}
    joint = {c: d for c, d in delta.items() if d is not None}
    offsets['joint'] = joint
    matrices = {k: np.zeros((NC(), NC()), np.int64) for k in offsets}
    for image, label in dev:
        z = logits_of(image[None].to(device))[0]
        y = label.to(device); valid = y != 255
        for key, shift in offsets.items():
            zz = z.clone()
            for c, d in shift.items():
                zz[c] += d
            p = zz.argmax(0)
            matrices[key] += torch.bincount(y[valid] * NC() + p[valid], minlength=NC() ** 2).reshape(NC(), NC()).cpu().numpy()
    miou = {k: float(np.nanmean(np.diag(m) / np.maximum(m.sum(0) + m.sum(1) - np.diag(m), 1)) * 100) for k, m in matrices.items()}
    gains = {c: miou[str(c)] - miou['zero'] for c in delta if str(c) in miou}
    enabled = [c for c, g in gains.items() if g >= 1.0]
    if len(enabled) > 1:
        joint_enabled = {c: delta[c] for c in enabled}
        if joint_enabled != joint:  # forecast exactly the enabled set
            m = np.zeros((NC(), NC()), np.int64)
            for image, label in dev:
                z = logits_of(image[None].to(device))[0]
                for c, d in joint_enabled.items():
                    z[c] += d
                y = label.to(device); valid = y != 255; p = z.argmax(0)
                m += torch.bincount(y[valid] * NC() + p[valid], minlength=NC() ** 2).reshape(NC(), NC()).cpu().numpy()
            miou['enabled_joint'] = float(np.nanmean(np.diag(m) / np.maximum(m.sum(0) + m.sum(1) - np.diag(m), 1)) * 100)
        else:
            miou['enabled_joint'] = miou['joint']
        best = max(enabled, key=lambda c: gains[c])
        if miou['enabled_joint'] < miou[str(best)]:
            enabled = [best]
    a.output.mkdir(parents=True, exist_ok=True)
    names = spec['classes']
    record = dict(benchmark=spec['task'], source=str(a.source), rule='gain >= +1 dev mIoU; joint >= best single',
                  candidates={names[c]: [names[g] for g in gr] for c, gr in candidates.items()},
                  delta_hat={names[c]: d for c, d in delta.items()}, dev_miou=miou,
                  gain={names[c]: g for c, g in gains.items()}, enabled=[names[c] for c in enabled],
                  dev_images=len(dev), train_images_for_delta=len(rows), labels_read=a.eval_split + ' only')
    (a.output / 'gate.json').write_text(json.dumps(record, indent=2) + '\n')
    if not enabled:
        settings = {'enabled': []}
    else:
        settings = json.loads(a.template.read_text())
        settings.pop('c0_classes', None)
        c1 = C1_PREFERENCE[NC()] if C1_PREFERENCE[NC()] in enabled else enabled[0]
        settings.update(c0_classes=[[c, list(candidates[c])] for c in enabled], tree_class=c1,
                        ground_classes=list(candidates[c1]), vegetation_classes=sorted(candidates))
    (a.output / 'picst_settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    print(json.dumps(record, indent=1))


if __name__ == '__main__':
    main()
