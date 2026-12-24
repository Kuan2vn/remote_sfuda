"""Test one checkpoint on a benchmark with its recorded image and, optionally, with fused looks. Inference only.

  python -m scripts.evaluate_looks --data-root <benchmark> --checkpoint <last.pth or source> --output <folder>
         [--arms all | picst tta ...] [--align <restoration.json of an input-aligned run>] [--limit N]

On a source model with --arms all this is the label-quality study: how good are the first teacher labels of every arm, and
of PIC-ST if the GSD factor, the season shift or the equal weight of the two looks were different (sweep)?
On a trained model it gives the reported test scores per tile (for paired tests between runs) and shows what fused looks
would add at test time. Writes looks.json: per arm and split the confusion matrix of every tile, and the season shift d,
which is estimated without labels on 120 unlabelled training images, as at the start of training.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import benchmark  # noqa: E402
from scripts.diagnose_crots_remote import EvaluationImages, summarize_matrix  # noqa: E402
from scripts.restoration import ARMS, MAX_SCALE, LookTeacher, combine, is_recorded, read, resolve  # noqa: E402
from train_SRMP_remote import ManifestDataset, load_checkpoint, make_model, sha256_file  # noqa: E402


def load_model(path, classes, device, align=None):
    state = load_checkpoint(path)
    if state['num_classes'] != classes:
        raise ValueError(f"{path} has {state['num_classes']} classes, the benchmark {classes}")
    encoder, classifier = make_model(classes, architecture=state.get('architecture', 'resnet101_aspp'))
    encoder.load_state_dict(state['feature_extractor'], strict=True)
    classifier.load_state_dict(state['classifier'], strict=True)
    if align:
        LookTeacher(align).attach(encoder)
    return encoder.to(device).eval(), classifier.to(device).eval(), state.get('iteration')


def sweep(settings):
    """PIC-ST with a wrong GSD factor or season shift (picst is x1), or with its recorded and restored look weighted 1:2 or
    2:1 instead of 1:1: {name: settings}."""
    recorded, restored = settings['looks']
    looks = {}
    if restored['scale'] != 1:
        looks.update({f'gsd x{m:g}': dict(restored, scale=restored['scale'] * m) for m in (.5, .71, 1.41, 2)
                      if restored['scale'] * m <= MAX_SCALE})
    if restored['season']:
        looks.update({f'd x{m:g}': dict(restored, season=restored['season'] * m) for m in (.5, 2)})
    looks = {name: [recorded, look] for name, look in looks.items()}
    looks.update({'looks 1:2': [recorded, restored, restored], 'looks 2:1': [recorded, recorded, restored]})
    return {name: dict(settings, looks=pair) for name, pair in looks.items()}


def season_shift(root, arms, encoder, classifier, device):
    estimator = next((t for t in map(LookTeacher, arms.values()) if t.seasonal), None)
    if estimator is None:
        return 0.0
    data = ManifestDataset(root, 'target_train', 'target', benchmark.num_classes(), 512)
    count = min(len(data), 6 * estimator.s['estimator']['warm_start_batches'])
    paths = [data.rows[i][0] for i in np.linspace(0, len(data) - 1, count, dtype=int)]
    tensor = lambda p: ManifestDataset._tensor(Image.open(p).convert('RGB'))
    estimator.warm_start((torch.stack([tensor(p) for p in paths[i:i + 6]]).to(device) for i in range(0, count, 6)),
                         encoder, classifier)
    return estimator.delta


@torch.inference_mode()
def confusion(root, split, arms, shift, encoder, classifier, device, limit=0, workers=2):
    """{arm: {tile: C x C matrix (true x predicted)}}; 'recorded' is the plain forward pass on the recorded image."""
    C = benchmark.num_classes()
    data = EvaluationImages(root, split, C, 0, limit)
    out = {arm: {} for arm in ('recorded', *arms)}
    for i, (x, y) in enumerate(DataLoader(data, batch_size=1, shuffle=False, num_workers=workers)):
        tile = data.base.rows[data.indices[i]][0].stem.rsplit('_', 2)[0]
        x, y, cache = x.to(device), y.to(device), {}
        z = classifier(encoder(x)[1], tuple(y.shape[-2:]))
        valid = y != 255

        def logits(look, bands):
            if is_recorded(look, bands):
                return z
            key = (look['scale'], tuple(look['planes']), look['flip'])
            if key not in cache:
                cache[key] = read(x, look, bands, encoder, classifier)
            return cache[key]

        for arm in out:
            s = arms.get(arm)
            score = z if s is None else combine([logits(k, s['bands']) for k in s['looks']], s['looks'], s['vegetation'], shift)
            matrix = torch.bincount(y[valid] * C + score.argmax(1)[valid], minlength=C * C).cpu().numpy().reshape(C, C)
            out[arm][tile] = out[arm].get(tile, 0) + matrix
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--arms', nargs='*', default=[])
    ap.add_argument('--align', type=Path)
    ap.add_argument('--splits', nargs='+', default=['target_dev', 'target_eval'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    benchmark.set_root(a.data_root)
    meta, began = json.loads((a.data_root / 'metadata.json').read_text(encoding='utf-8')), time.time()
    names = [n for n in ARMS if n not in ('source_reader', 'aligned') and not n.startswith('decay')] if a.arms == ['all'] else a.arms
    arms = {n: s for n in names if (s := resolve(meta, n)) is not None}
    align = json.loads(a.align.read_text(encoding='utf-8')) if a.align else None
    if align and arms:
        ap.error('an input-aligned model is tested on its restored input only')
    encoder, classifier, iteration = load_model(a.checkpoint, benchmark.num_classes(), a.device, align)
    shift = season_shift(a.data_root, arms, encoder, classifier, a.device)
    if a.arms == ['all'] and 'picst' in arms:
        arms.update(sweep(arms['picst']))
    result = dict(benchmark=meta['benchmark'], classes=list(meta['classes']), report_classes=meta.get('report_classes'),
                  checkpoint=str(a.checkpoint), checkpoint_sha256=sha256_file(a.checkpoint), iteration=iteration,
                  season_shift=shift, limit=a.limit, settings=arms, splits={})
    for split in a.splits:
        tiles = confusion(a.data_root, split, arms, shift, encoder, classifier, a.device, a.limit, a.workers)
        result['splits'][split] = {
            arm: dict(miou=(m := summarize_matrix(sum(t.values()), list(meta['classes'])))['miou'], miou5=m['miou5'],
                      iou_by_class=m['iou_by_class'], tiles={k: v.tolist() for k, v in t.items()})
            for arm, t in tiles.items()}
        for arm, r in result['splits'][split].items():
            print(f"{split:12s} {arm:14s} mIoU {100 * r['miou']:.2f}", flush=True)
    result['seconds'] = round(time.time() - began, 1)
    a.output.mkdir(parents=True, exist_ok=True)
    temporary = a.output / 'looks.json.tmp'
    temporary.write_text(json.dumps(result), encoding='utf-8')
    temporary.replace(a.output / 'looks.json')


if __name__ == '__main__':
    main()
