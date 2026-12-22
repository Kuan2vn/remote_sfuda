"""Benchmark description read from a data root's metadata.json.

rs_bench_v2 roots (scripts/prepare_benchmarks.py) declare their task, classes and a labelled target_dev split.
Older roots carry none of these fields and keep the original VH->PD, 6-class behaviour unchanged.
Call set_root(data_root) once at process start; DataLoader workers re-read it from RS_BENCH_ROOT.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ISPRS = ('impervious_surface', 'building', 'low_vegetation', 'tree', 'car', 'clutter')
_SPEC = None


def describe(root) -> dict:
    root = Path(root)
    path = root / 'metadata.json'
    meta = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    v2 = meta.get('version') == 'rs_bench_v2'
    classes = tuple(meta['classes']) if v2 else ISPRS
    return dict(v2=v2, root=str(root.resolve()), task=meta.get('task', 'vh2pd'),
                source_task=meta.get('source_task', 'vh2pd'), classes=classes, num_classes=len(classes),
                has_dev=v2 and (root / 'manifests' / 'target_dev.csv').is_file(),
                chip_root=str((root / meta['chip_root']).resolve()) if v2 and meta.get('chip_root') else None,
                target_bands=meta.get('gsd_study_variant'),
                target_label_map=meta.get('target_label_map') if v2 else None,
                legacy_source_manifests=tuple(meta.get('legacy_source_manifest_sha256', ())))


def set_root(root):
    global _SPEC
    _SPEC = describe(root)
    os.environ['RS_BENCH_ROOT'] = _SPEC['root']
    return _SPEC


def spec() -> dict:
    global _SPEC
    if _SPEC is None:
        root = os.environ.get('RS_BENCH_ROOT')
        _SPEC = describe(root) if root else describe('/nonexistent')
    return _SPEC


def num_classes() -> int:
    return spec()['num_classes']


def task() -> str:
    return spec()['task']


def has_dev() -> bool:
    return spec()['has_dev']
