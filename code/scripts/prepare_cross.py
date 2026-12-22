"""Add the cross-dataset benchmarks love2pd and love2vh to a prepared rs_bench_v2 folder. No download, no new images.

love2pd  LoveDA rural (RGB, 30 cm) -> Potsdam RGB (5 cm);   love2vh  LoveDA rural -> Vaihingen (NIR, R, G; 9 cm)
The source manifests are those of loveda_r2u (its source model is reused), the target manifests those of vh2pd_rgb and
pd2vh_irrg. The model keeps LoveDA's 7 classes. The target's labels are only read for evaluation and are mapped to
LoveDA's: impervious surface -> road, building -> building, tree -> forest, low vegetation -> background; car and
clutter have no counterpart and are ignored. Reported: the mean IoU of the classes both datasets share (report_classes).

  python code/scripts/prepare_cross.py --data data/rs_bench_v2      (idempotent; the queue calls it)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from pathlib import Path

CROSS = {'love2pd': dict(target_of='vh2pd_rgb', target='pd', target_bands='RGB'),
         'love2vh': dict(target_of='pd2vh_irrg', target='vh', target_bands='IRRG')}
ISPRS_TO_LOVEDA = [2, 1, 0, 5, 255, 255]  # impervious, building, low vegetation, tree, car, clutter
REPORT = ['building', 'road', 'forest']


def put(path, content):
    """Write atomically: several jobs may prepare the same folder at once."""
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}')
    temporary.write_bytes(content)
    temporary.replace(path)


def build(data):
    base = Path(data) / 'benchmarks'
    for name, spec in CROSS.items():
        love, target = base / 'loveda_r2u', base / spec['target_of']
        source_meta = json.loads((love / 'metadata.json').read_text(encoding='utf-8'))
        target_meta = json.loads((target / 'metadata.json').read_text(encoding='utf-8'))
        files = {f'{split}.csv': (love if split.startswith('source') else target) / 'manifests' / f'{split}.csv'
                 for split in ('source_train', 'source_val', 'target_train', 'target_dev', 'target_eval')}
        counts = {k: (source_meta if k.startswith('source') else target_meta)['counts'][k]
                  for k in ('source_train', 'source_val', 'target_train', 'target_dev', 'target_eval')}
        meta = dict(version=source_meta['version'], benchmark=name, task=name, source_task=source_meta['source_task'],
                    dataset='cross', source='loveda', source_bands='RGB', target=spec['target'],
                    target_bands=spec['target_bands'], legacy_source_manifest_sha256=[], classes=source_meta['classes'],
                    num_classes=len(source_meta['classes']), chip_root='../..', counts=counts,
                    manifest_sha256={p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in files.values()},
                    target_dev_ids=target_meta['target_dev_ids'], target_eval_ids=target_meta['target_eval_ids'],
                    target_train_labels=False, gsd_study_variant=spec['target_bands'],
                    target_label_map=ISPRS_TO_LOVEDA, report_classes=REPORT)
        root, text = base / name, json.dumps(meta, indent=2) + '\n'
        if (root / 'metadata.json').is_file() and (root / 'metadata.json').read_text(encoding='utf-8') == text:
            continue
        (root / 'manifests').mkdir(parents=True, exist_ok=True)
        for file, origin in files.items():
            put(root / 'manifests' / file, origin.read_bytes())
        put(root / 'metadata.json', text.encode('utf-8'))  # last: marks the root as complete
        print('prepared', name, counts, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[2] / 'data' / 'rs_bench_v2')
    build(ap.parse_args().data)
