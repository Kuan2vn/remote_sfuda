"""Images for the paper from finished runs: what the source model, the host and the host with PIC-ST predict on the test
tiles of one benchmark. Inference only, no training.

  python -m scripts.export_figures --benchmark vh2pd_rgb --output runs_v3/figures/vh2pd_rgb

Every model is the last one of its run, of the seed that is best on the dev tiles among all finished runs, earlier ones
included (figures.json says which seed, and which checkpoint the tables report). All
test chips are predicted, and the scores must repeat those of the runs. The regions (1024 x 1024 pixels, chosen with the test
labels, so a caption has to say that they are selected examples) are
  best      where PIC-ST gains most over its host, among the third of the regions that PIC-ST segments best
  <class>   where the IoU of a class that the acquisition affects (AFFECTED) gains most; it covers at least 10% of the region
  typical   where its gain is the median of all regions
The scores are those of single chips, as in the tables; the label maps are drawn from overlapping windows, for every model alike,
so that no seams between chips show.
Per region: image.jpg, and as PNG files (pixel value = class, with colours; 255 = ignored) truth, source, host, picst and every
other method of the main table that has finished, for example dtst.png and dtst_picst.png.
overview.jpg shows them all. checkpoint.pth is the model with PIC-ST, in half precision (55 MB).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import benchmark  # noqa: E402
from scripts.diagnose_crots_remote import EvaluationImages, summarize_matrix  # noqa: E402
from scripts.evaluate_looks import load_model  # noqa: E402
from scripts.final_form import SHOWN, shown_models  # noqa: E402
from scripts.run_v3 import source_checkpoint  # noqa: E402
from train_SRMP_remote import load_checkpoint, sha256_file, write_checkpoint  # noqa: E402

NBEST, NTYPICAL, NCLASS, PER_TILE, CHIP = 16, 6, 4, 3, 512
# The classes that the acquisition affects most: vegetation without NIR or leaves, and what changes with a large GSD gap
AFFECTED = ('low_vegetation', 'tree', 'road', 'forest')
COLOURS = dict(impervious_surface=(255, 255, 255), building=(0, 0, 255), low_vegetation=(0, 255, 255), tree=(0, 255, 0),
               car=(255, 255, 0), clutter=(255, 0, 0), background=(170, 170, 170), road=(255, 255, 255), water=(0, 110, 200),
               barren=(160, 110, 60), forest=(0, 255, 0), agriculture=(255, 200, 100))


@torch.inference_mode()
def predict(model, x, size, device):
    encoder, classifier = model[:2]
    return classifier(encoder(x[None].to(device))[1], size).argmax(1)[0].cpu()


@torch.inference_mode()
def predict_region(model, x, device):
    """One label map without seams: the weighted sum of the probabilities of 512 x 512 windows that overlap by half, for every model alike."""
    encoder, classifier = model[:2]
    ramp = CHIP / 2 - (torch.arange(CHIP) - (CHIP - 1) / 2).abs()  # a window counts less towards its edges
    weight, total = (ramp[:, None] * ramp).to(device), 0
    for top in range(0, CHIP + 1, CHIP // 2):
        for left in range(0, CHIP + 1, CHIP // 2):
            z = classifier(encoder(x[None, :, top:top + CHIP, left:left + CHIP].to(device))[1], (CHIP, CHIP)).float().softmax(1) * weight
            total = total + torch.nn.functional.pad(z, (left, CHIP - left, top, CHIP - top))
    return total.argmax(1)[0].cpu()


def score(matrix, classes, shown):
    """Mean IoU (%) of the classes in `shown` that cover at least 1% of the region."""
    union = matrix.sum(0) + matrix.sum(1) - np.diag(matrix)
    kept = [i for i, c in enumerate(classes) if c in shown and matrix[i].sum() > .01 * matrix.sum()]
    return 100 * float(np.mean([matrix[i, i] / union[i] for i in kept] or [0])), len(kept)


def regions(paths):
    """{(tile, x, y): the indices of its 2 x 2 chips, row by row}; chips are named <tile>_<x>_<y>.png."""
    at = {}
    for i, path in enumerate(paths):
        tile, x, y = path.stem.rsplit('_', 2)
        at[tile, int(x), int(y)] = i
    out = {}
    for tile, x, y in at:
        four = [(tile, x + dx, y + dy) for dy in (0, CHIP) for dx in (0, CHIP)]
        if x % (2 * CHIP) == y % (2 * CHIP) == 0 and all(k in at for k in four):  # so regions do not overlap
            out[tile, x, y] = [at[k] for k in four]
    return out


def class_iou(matrix, i):
    return 100 * float(matrix[i, i] / max(1, matrix[i].sum() + matrix[:, i].sum() - matrix[i, i]))


def choose(rows, need):
    """[(kind, row)]: rows are dicts with tile, host, picst (scores) and classes (how many the region shows), and
    affected = {class: [IoU of host, IoU of PIC-ST]} for the classes of AFFECTED that cover enough of the region."""
    rows = [dict(r, gain=r['picst'] - r['host']) for r in rows]
    rich = [r for r in rows if r['classes'] >= need] or rows
    good = sorted(rich, key=lambda r: -r['picst'])[:max(NBEST, len(rich) // 3)]
    best = []
    for r in sorted(good, key=lambda r: -r['gain']):
        if len(best) < NBEST and sum(b['tile'] == r['tile'] for b in best) < PER_TILE:
            best.append(r)
    chosen = [('best', r) for r in best]
    for c in AFFECTED:
        gain = lambda r: r['affected'][c][1] - r['affected'][c][0]
        taken = [r for _, r in chosen]
        new = []
        for r in sorted((r for r in rows if c in r.get('affected', ()) and r not in taken and gain(r) > 0), key=lambda r: -gain(r)):
            if len(new) < NCLASS and sum(n['tile'] == r['tile'] for n in new) < 2:
                new.append(r)
        chosen += [(c, r) for r in new]
    median, taken = float(np.median([r['gain'] for r in rows])), [r for _, r in chosen]
    rest = sorted((r for r in rich if r not in taken), key=lambda r: abs(r['gain'] - median))
    return chosen + [('typical', r) for r in rest[:NTYPICAL]]


def stitch(four):
    return np.concatenate([np.concatenate(four[:2], 1), np.concatenate(four[2:], 1)], 0)


def coloured(labels, classes):
    image = Image.fromarray(labels.astype(np.uint8))
    image.putpalette([v for i in range(256) for v in (COLOURS[classes[i]] if i < len(classes) else (0, 0, 0))])
    return image


def overview(sheets, names, side=384, gap=8, head=36):
    out = Image.new('RGB', (len(names) * (side + gap), head + len(sheets) * (side + gap)), 'white')
    for j, name in enumerate(names):
        text = Image.new('RGB', (side // 2, head // 2), 'white')
        ImageDraw.Draw(text).text((2, 3), name, fill='black')
        out.paste(text.resize((side, head)), (j * (side + gap), 0))
        for i, sheet in enumerate(sheets):
            out.paste(sheet[j].convert('RGB').resize((side, side)), (j * (side + gap), head + i * (side + gap)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--benchmark', choices=SHOWN, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--data', type=Path, default=CODE.parent / 'data' / 'rs_bench_v2')
    ap.add_argument('--runs', type=Path, default=CODE.parent / 'runs_v3')
    ap.add_argument('--sources', type=Path, default=CODE.parent / 'runs_v2')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    root = a.data / 'benchmarks' / a.benchmark
    benchmark.set_root(root)
    meta = json.loads((root / 'metadata.json').read_text(encoding='utf-8'))
    classes, C = list(meta['classes']), benchmark.num_classes()
    shown = meta.get('report_classes') or [c for c in classes if c != 'clutter']
    drawn = shown_models(a.benchmark, a.runs)
    if not drawn:
        ap.error('no finished pair of runs with their models')
    folders, seed = {k: a.runs / a.benchmark / r for k, r in drawn.items()}, int(drawn['picst'].rpartition('seed')[2])
    paths = dict(source=source_checkpoint(a.data, a.sources, meta), **{k: f / 'warm' / 'last.pth' for k, f in folders.items()})
    loaded = {k: load_model(p, C, a.device) for k, p in paths.items()}

    data = EvaluationImages(root, 'target_eval', C, 0)
    matrices = {k: np.zeros((len(data), C, C), int) for k in ('source', 'host', 'picst')}
    for i, (x, y) in enumerate(torch.utils.data.DataLoader(data, batch_size=None, num_workers=2)):
        valid = y != 255
        for k in matrices:
            p = predict(loaded[k], x, tuple(y.shape), a.device)
            matrices[k][i] = torch.bincount(y[valid] * C + p[valid], minlength=C * C).numpy().reshape(C, C)
    record = dict(benchmark=a.benchmark, host=SHOWN[a.benchmark][0], arm=SHOWN[a.benchmark][1], seed=seed, classes=classes,
                  scored_classes=shown, runs=drawn, models={}, regions=[])
    for k, path in paths.items():
        entry = dict(checkpoint_sha256=sha256_file(path), iteration=loaded[k][2])
        if k != 'source':
            result = json.loads((folders[k] / 'RESULT.json').read_text())
            top = max(p['dev_score'] for p in result['curve'])
            entry.update(test_score=result['endpoint']['test_score'],
                         reported_iteration=next(p['iteration'] for p in result['curve'] if p['dev_score'] == top))
        if k in matrices:
            entry['test_miou'] = 100 * (miou := summarize_matrix(matrices[k].sum(0), classes)['miou'])
        if k in ('host', 'picst'):
            again = json.loads((folders[k] / 'final' / 'looks.json').read_text())['splits']['target_eval']['recorded']['miou']
            if abs(again - miou) > 2e-3:
                raise RuntimeError(f'{path} scores {miou:.4f} here and {again:.4f} at the end of its run')
        record['models'][k] = entry

    for old in a.output.glob('*/'):  # images of an earlier call
        if old.name.startswith(('best_', 'typical_', *AFFECTED)):
            shutil.rmtree(old)
    chips = regions([row[0] for row in data.base.rows])
    rows = []
    for (tile, x, y), four in chips.items():
        host, count = score(matrices['host'][four].sum(0), classes, shown)
        if not count:
            continue
        both = [matrices[k][four].sum(0) for k in ('host', 'picst')]
        affected = {c: [class_iou(m, i) for m in both] for i, c in enumerate(classes)
                    if c in AFFECTED and c in shown and both[0][i].sum() >= .1 * both[0].sum()}
        rows.append(dict(tile=tile, x=x, y=y, affected=affected, host=host, picst=score(matrices['picst'][four].sum(0), classes, shown)[0],
                         source=score(matrices['source'][four].sum(0), classes, shown)[0], classes=count))
    sheets, number = [], {}
    a.output.mkdir(parents=True, exist_ok=True)
    for kind, r in choose(rows, min(4, len(shown))):
        number[kind] = number.get(kind, 0) + 1
        name = f"{kind}_{number[kind]}_{r['tile']}_{r['x']}_{r['y']}"
        four = [data[i] for i in chips[r['tile'], r['x'], r['y']]]
        pictures = dict(image=Image.fromarray(stitch([np.array(Image.open(data.base.rows[i][0]).convert('RGB'))
                                                      for i in chips[r['tile'], r['x'], r['y']]])),
                        truth=coloured(stitch([y.numpy() for _, y in four]), classes))
        whole = torch.from_numpy(np.stack([stitch([x[c].numpy() for x, _ in four]) for c in range(3)]))
        for k, model in loaded.items():
            pictures[k] = coloured(predict_region(model, whole, a.device).numpy(), classes)
        (a.output / name).mkdir(exist_ok=True)
        for k, picture in pictures.items():
            picture.save(a.output / name / (f'{k}.jpg' if k == 'image' else f'{k}.png'), **(dict(quality=93) if k == 'image' else {}))
        sheets.append(list(pictures.values()))
        record['regions'].append(dict(r, name=name, kind=kind))
    names = {'host': record['host'], 'picst': f"{record['host']} + PIC-ST", 'truth': 'ground truth', 'source': 'source model'}
    overview(sheets, [names.get(k, k.replace('_picst', ' + PIC-ST')) for k in pictures]).save(a.output / 'overview.jpg', quality=88)
    state = load_checkpoint(paths['picst'])
    half = lambda d: {k: v.half() if v.is_floating_point() else v for k, v in d.items()}
    write_checkpoint(a.output / 'checkpoint.pth', dict(
        architecture=state.get('architecture', 'resnet101_aspp'), num_classes=C, iteration=state.get('iteration'),
        feature_extractor=half(state['feature_extractor']), classifier=half(state['classifier']),
        benchmark=a.benchmark, host=record['host'], arm=record['arm'], seed=seed, classes=classes,
        original_sha256=record['models']['picst']['checkpoint_sha256']))
    temporary = a.output / 'figures.json.tmp'  # written last: the job is finished when it exists
    temporary.write_text(json.dumps(record, indent=1), encoding='utf-8')
    temporary.replace(a.output / 'figures.json')


if __name__ == '__main__':
    main()
