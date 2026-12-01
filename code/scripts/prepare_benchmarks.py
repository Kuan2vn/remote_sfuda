"""Build the rs_bench_v2 data root: shared 512 px chips + one manifest set per benchmark.

Splits per benchmark (configs/benchmarks.json):
  source_train, source_val : labelled source chips
  target_train             : unlabelled target chips (labels never written to this manifest)
  target_dev               : labelled target chips from held-out TRAIN tiles/images (selection only)
  target_eval              : labelled official target test split (reporting only)
Dev tiles are chosen by a fixed rule (first k by sha256) and removed from target_train.

Run (once, where the raw archives are):
  python -m scripts.prepare_benchmarks --raw-root <data/remote_sensing> --output <data/rs_bench_v2> [--parts pd vh loveda manifests]
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'benchmarks.json'
ISPRS_COLORS = {(255, 255, 255): 0, (0, 0, 255): 1, (0, 255, 255): 2, (0, 255, 0): 3, (255, 255, 0): 4, (255, 0, 0): 5}
LOVE_LUT = np.full(256, 255, dtype=np.uint8)
LOVE_LUT[1:8] = np.arange(7, dtype=np.uint8)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def dev_pick(dataset, ids, k):
    """Fixed, label-blind choice of dev tiles/images."""
    return sorted(sorted(ids, key=lambda i: hashlib.sha256(f'{dataset}:{i}'.encode()).hexdigest())[:k], key=str)


def positions(length, crop, stride):
    if length < crop:
        raise ValueError('image smaller than crop')
    return sorted({min(i * stride, length - crop) for i in range(math.ceil((length - crop) / stride) + 1)})


def isprs_ids(mask_rgb):
    rgb = np.asarray(mask_rgb.convert('RGB'))
    ids = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    for color, train_id in ISPRS_COLORS.items():
        ids[np.all(rgb == color, axis=2)] = train_id
    if np.any((ids == 255) & np.any(rgb != 0, axis=2)):
        raise RuntimeError('off-palette ISPRS label colour')
    return Image.fromarray(ids, mode='L')


def tile_members(archive, dataset, role):
    found = {}
    for name in archive.namelist():
        parts = PurePosixPath(name).parts
        if dataset == 'vh' and role == 'image' and (not parts or parts[0] != 'top'):
            continue
        if not name.lower().endswith('.tif'):
            continue
        match = re.search(r'area(\d+)' if dataset == 'vh' else r'top_potsdam_(\d+_\d+)', parts[-1], re.I)
        if match:
            if match[1] in found:
                raise ValueError(f'duplicate tile {match[1]} in {archive.filename}')
            found[match[1]] = name
    return found


def _chip_tile(job):
    """Worker: cut one tile into chips. job = (zip, member, kind, out_dir, tile, stride, crop)."""
    archive_path, member, kind, out_dir, tile, stride, crop = job
    with zipfile.ZipFile(archive_path) as archive, archive.open(member) as stream, Image.open(stream) as src:
        image = isprs_ids(src) if kind == 'label' else src.convert('RGB')
        image.load()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    geometry = []
    for y in positions(image.height, crop, stride):
        for x in positions(image.width, crop, stride):
            path = out_dir / f'{tile}_{x}_{y}.png'
            if not path.exists():
                image.crop((x, y, x + crop, y + crop)).save(path)
            geometry.append((x, y))
    return tile, kind, image.size, geometry


def chip_isprs(raw, output, cfg, which, workers):
    isprs = cfg['isprs']
    crop = cfg['chip']
    jobs = []
    if which == 'pd':
        pd_raw, pd_orig = raw / 'isprs/raw/Potsdam', raw / 'isprs/original/Potsdam/Potsdam'
        tiles = isprs['pd_train_tiles'] + isprs['pd_test_tiles']
        sources = {'irrg': (pd_orig / '3_Ortho_IRRG.zip', 'image'), 'rgb': (pd_raw / '2_Ortho_RGB.zip', 'image'),
                   'label': (pd_raw / '5_Labels_all_noBoundary.zip', 'label')}
        repair = pd_orig / isprs['pd_label_repair']['archive']
        for kind, (path, role) in sources.items():
            with zipfile.ZipFile(path) as archive:
                members = tile_members(archive, 'pd', role)
            repaired = {}
            if kind == 'label':
                with zipfile.ZipFile(repair) as archive:
                    repaired = tile_members(archive, 'pd', 'label')
            for tile in tiles:
                if kind == 'label' and tile in isprs['pd_label_repair']['tiles']:
                    jobs.append((str(repair), repaired[tile], 'label', str(output / 'chips/pd/label'), tile, isprs['pd_stride'], crop))
                else:
                    jobs.append((str(path), members[tile], kind if kind == 'label' else 'image',
                                 str(output / f'chips/pd/{kind}'), tile, isprs['pd_stride'], crop))
    else:
        vh_raw = raw / 'isprs/raw/Vaihingen'
        tiles = isprs['vh_train_tiles'] + isprs['vh_test_tiles']
        for kind, path, role in (('irrg', vh_raw / 'ISPRS_semantic_labeling_Vaihingen.zip', 'image'),
                                 ('label', vh_raw / isprs['vh_labels'], 'label')):
            with zipfile.ZipFile(path) as archive:
                members = tile_members(archive, 'vh', role)
            for tile in tiles:
                jobs.append((str(path), members[tile], 'label' if kind == 'label' else 'image',
                             str(output / f'chips/vh/{kind}'), tile, isprs['vh_stride'], crop))
    sizes = {}
    with futures.ProcessPoolExecutor(workers) as pool:
        for tile, kind, size, geometry in pool.map(_chip_tile, jobs):
            if sizes.setdefault(tile, size) != size:
                raise ValueError(f'{which} {tile}: image/label size differ')
            print(f'{which} {kind} {tile}: {len(geometry)} chips', flush=True)
    (output / f'chips/{which}/sizes.json').write_text(json.dumps(sizes, indent=1, sort_keys=True))


def chip_loveda(raw, output, cfg):
    crop = cfg['chip']
    for split, domain in (('Train', 'Rural'), ('Val', 'Rural'), ('Train', 'Urban'), ('Val', 'Urban')):
        out = output / f'chips/loveda/{domain.lower()}_{split.lower()}'
        with zipfile.ZipFile(raw / f'LoveDA/raw/{split}.zip') as archive:
            names = [n for n in archive.namelist() if PurePosixPath(n).parts[:3] == (split, domain, 'images_png')
                     and n.endswith('.png')]
            for name in sorted(names):
                stem = PurePosixPath(name).stem
                with archive.open(name) as s, Image.open(s) as src:
                    image = src.convert('RGB')
                with archive.open(name.replace('images_png', 'masks_png')) as s, Image.open(s) as src:
                    mask = Image.fromarray(LOVE_LUT[np.asarray(src)], mode='L')
                for y in positions(image.height, crop, crop):
                    for x in positions(image.width, crop, crop):
                        for kind, img in (('image', image), ('label', mask)):
                            path = out / kind / f'{stem}_{x}_{y}.png'
                            path.parent.mkdir(parents=True, exist_ok=True)
                            if not path.exists():
                                img.crop((x, y, x + crop, y + crop)).save(path)
        print(f'loveda {domain} {split}: {len(names)} images', flush=True)


def chips_of(output, folder, tiles, stride=None):
    """Chip names of the given tiles; stride filters the dense VH grid down to a coarser one."""
    sizes = json.loads((output / f'chips/{folder.split("/")[0]}/sizes.json').read_text())
    names = []
    for tile in tiles:
        width, height = sizes[str(tile)]
        if stride is None:
            names += sorted(p.name for p in (output / 'chips' / folder).glob(f'{tile}_*.png')
                            if re.fullmatch(rf'{re.escape(str(tile))}_\d+_\d+\.png', p.name))
        else:
            names += [f'{tile}_{x}_{y}.png' for y in positions(height, 512, stride) for x in positions(width, 512, stride)]
    return names


def write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('image', 'label'))
        writer.writerows(rows)


def build_manifests(output, cfg):
    isprs, loveda = cfg['isprs'], cfg['loveda']
    pd_dev = dev_pick('pd', isprs['pd_train_tiles'], isprs['pd_dev_k'])
    vh_dev = dev_pick('vh', isprs['vh_train_tiles'], isprs['vh_dev_k'])
    summary = {}
    for name, spec in cfg['benchmarks'].items():
        root = output / 'benchmarks' / name
        splits = {}
        if spec['dataset'] == 'isprs':
            def rows(domain, bands, tiles, labelled, stride=None):
                folder = f'{domain}/{bands.lower()}'
                return [(f'chips/{folder}/{n}', f'chips/{domain}/label/{n}' if labelled else '')
                        for n in chips_of(output, folder, tiles, stride)]
            if spec['source'] == 'vh':
                splits['source_train'] = rows('vh', 'irrg', isprs['vh_train_tiles'], True)
                splits['source_val'] = rows('vh', 'irrg', isprs['vh_test_tiles'], True)
            else:
                splits['source_train'] = rows('pd', spec['source_bands'], isprs['pd_train_tiles'], True)
                splits['source_val'] = rows('pd', spec['source_bands'], isprs['pd_test_tiles'], True)
            if spec['target'] == 'pd':
                train = [t for t in isprs['pd_train_tiles'] if t not in pd_dev]
                splits['target_train'] = rows('pd', spec['target_bands'], train, False)
                splits['target_dev'] = rows('pd', spec['target_bands'], pd_dev, True)
                splits['target_eval'] = rows('pd', spec['target_bands'], isprs['pd_test_tiles'], True)
                dev_ids, test_ids = pd_dev, isprs['pd_test_tiles']
            else:
                train = [t for t in isprs['vh_train_tiles'] if t not in vh_dev]
                splits['target_train'] = rows('vh', 'irrg', train, False)
                splits['target_dev'] = rows('vh', 'irrg', vh_dev, True, isprs['vh_eval_stride'])
                splits['target_eval'] = rows('vh', 'irrg', isprs['vh_test_tiles'], True, isprs['vh_eval_stride'])
                dev_ids, test_ids = vh_dev, isprs['vh_test_tiles']
            classes = isprs['classes']
        else:
            def rows(folder, ids=None, labelled=True):
                images = sorted((output / f'chips/loveda/{folder}/image').glob('*.png'))
                return [(f'chips/loveda/{folder}/image/{p.name}', f'chips/loveda/{folder}/label/{p.name}' if labelled else '')
                        for p in images if ids is None or p.stem.rsplit('_', 2)[0] in ids]
            urban = sorted({p.stem.rsplit('_', 2)[0] for p in (output / 'chips/loveda/urban_train/image').glob('*.png')}, key=int)
            dev = set(dev_pick('loveda_urban', urban, round(len(urban) * loveda['urban_dev_fraction'])))
            splits['source_train'] = rows('rural_train')
            splits['source_val'] = rows('rural_val')
            splits['target_train'] = rows('urban_train', set(urban) - dev, labelled=False)
            splits['target_dev'] = rows('urban_train', dev)
            splits['target_eval'] = rows('urban_val')
            dev_ids, test_ids, classes = sorted(dev, key=int), 'urban_val (677 images)', loveda['classes']
        for split, split_rows in splits.items():
            write_manifest(root / 'manifests' / f'{split}.csv', split_rows)
        legacy = ([isprs['vh_source_legacy']['source_train_manifest_sha256']]
                  if spec['dataset'] == 'isprs' and spec['source'] == 'vh' else [])
        metadata = {'version': cfg['version'], 'benchmark': name, 'task': name, 'source_task': name, **spec,
                    'legacy_source_manifest_sha256': legacy,
                    'classes': classes, 'num_classes': len(classes), 'chip_root': '../..',
                    'counts': {s: len(r) for s, r in splits.items()},
                    'manifest_sha256': {s: sha256_file(root / 'manifests' / f'{s}.csv') for s in splits},
                    'target_dev_ids': dev_ids, 'target_eval_ids': test_ids,
                    'target_train_labels': False, 'gsd_study_variant': spec.get('target_bands', 'RGB'),
                    'config_sha256': sha256_file(CONFIG)}
        (root / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        summary[name] = metadata['counts']
        print(name, metadata['counts'], flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--parts', nargs='+', default=['pd', 'vh', 'loveda', 'manifests'],
                    choices=['pd', 'vh', 'loveda', 'manifests'])
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    a.output.mkdir(parents=True, exist_ok=True)
    for part in a.parts:
        if part in ('pd', 'vh'):
            chip_isprs(a.raw_root, a.output, cfg, part, a.workers)
        elif part == 'loveda':
            chip_loveda(a.raw_root, a.output, cfg)
        else:
            build_manifests(a.output, cfg)


if __name__ == '__main__':
    main()
