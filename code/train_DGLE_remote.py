"""Three-stage iterative DGLE on the existing source-free MiT-B2 protocol."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import zipfile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from train_SRMP_remote import (B2_PROTOCOL, CLASS_NAMES, ManifestDataset, make_model, load_checkpoint,
                               initialize_backbone, sha256_file, write_checkpoint, rng_state, restore_rng)
from scripts.snd_remote import write_json
from scripts.diagnose_crots_remote import EvaluationImages, evaluate_at_size
from scripts.remote_sensing_transforms import train_transform, siamseg_photometric
from scripts.dgle import DDPSegmenter, RRDBNet, enhance, fuse_seeds, percentile_index, sparse_ce
import benchmark
from benchmark import num_classes as NC

ROOT = Path(__file__).resolve().parent
ARCHITECTURE = 'segformer_mit_b2_nvidia_mlp768'
LOG = logging.getLogger('dgle')
SOURCE_SHA = None  # set in main() from --source (any verified B2 source checkpoint of the benchmark)
SR_SHA = '4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1'


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


class Segmentation(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.classifier = make_model(NC(), architecture=ARCHITECTURE)

    def forward(self, images, size=None):
        return self.classifier(self.encoder(images)[1], size or images.shape[-2:])


def load_segmentation(path, device):
    state = load_checkpoint(path)
    model = Segmentation()
    model.encoder.load_state_dict(state['feature_extractor'], strict=True)
    model.classifier.load_state_dict(state['classifier'], strict=True)
    return model.to(device)


class TargetImages(Dataset):
    def __init__(self, args):
        base = ManifestDataset(args.data_root, 'target_train', 'target', NC(), args.crop)
        self.rows = base.rows[:args.data_limit] if args.data_limit else base.rows
        self.crop, self.smoke = args.crop, args.smoke

    def raw(self, index):
        with Image.open(self.rows[index][0]) as source:
            image = source.convert('RGB')
        if self.smoke:
            image = image.resize((self.crop, self.crop), Image.Resampling.BICUBIC)
        if image.size != (self.crop, self.crop):
            raise ValueError(f'Expected aligned {self.crop}px protocol chips: {self.rows[index][0]}')
        return image

    def __getitem__(self, index):
        return ManifestDataset._tensor(self.raw(index)), index

    def __len__(self):
        return len(self.rows)


class PseudoTraining(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, token):
        index, augmentation_seed = token
        image = self.images.raw(index)
        with Image.open(self.labels / f'{index:06d}.png') as source:
            label = source.convert('L')
        mask = np.array(label)
        if label.size != image.size or np.any((mask >= NC()) & (mask != 255)):
            raise ValueError('Pseudo-label geometry/class mismatch')
        state = random.getstate(), np.random.get_state()
        try:
            random.seed(augmentation_seed); np.random.seed(augmentation_seed % (2**32))
            image, label, _ = train_transform(image, label, self.images.crop, 'siamseg_sfuda')
            image = siamseg_photometric(image)
        finally:
            random.setstate(state[0]); np.random.set_state(state[1])
        return ManifestDataset._tensor(image), torch.from_numpy(np.array(label, dtype=np.int64))


class PlannedBatches:
    """Resume the identical sample/augmentation stream, independent of workers."""
    def __init__(self, size, batch, steps, start, seed):
        self.size, self.batch, self.steps, self.start, self.seed = size, batch, steps, start, seed

    def __len__(self):
        return self.steps - self.start

    def __iter__(self):
        per_epoch = math.ceil(self.size / self.batch)
        current_epoch, order = None, None
        for update in range(self.start, self.steps):
            epoch, position = divmod(update, per_epoch)
            if epoch != current_epoch:
                order = np.random.RandomState((self.seed + epoch) % (2**32)).permutation(self.size)
                current_epoch = epoch
            indices = order[position * self.batch:(position + 1) * self.batch]
            yield [(int(index), (self.seed * 1000003 + update * self.batch + j) % (2**32))
                   for j, index in enumerate(indices)]


def inference_loader(dataset, args):
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.workers,
                      pin_memory=args.device.startswith('cuda'))


def marker(directory, name, signature, **values):
    write_json(directory / name, dict(protocol_signature=signature, **values))


def done(directory, name, signature):
    path = directory / name
    if not path.exists():
        return False
    state = json.loads(path.read_text())
    if state.get('protocol_signature') != signature:
        raise ValueError(f'Incompatible cached stage: {path}')
    return True


def verify_labels(directory, count):
    missing = [i for i in range(count) if not (directory / f'{i:06d}.png').is_file()]
    if missing:
        raise RuntimeError(f'Missing pseudo-labels in {directory}, first: {missing[:3]}')


def prepare_sr(args, images, signature):
    directory = args.output / 'sr_cache'
    directory.mkdir(parents=True, exist_ok=True)
    if done(directory, 'complete.json', signature):
        verify_labels(directory, len(images))
        return directory
    model = RRDBNet().to(args.device).eval()
    weights = load_checkpoint(args.sr_weights)
    model.load_state_dict(weights['params_ema'], strict=True)
    del weights
    for i in range(len(images)):
        path = directory / f'{i:06d}.png'
        if path.is_file():
            continue
        restored = enhance(model, np.array(images.raw(i)), args.device, tile=args.sr_tile)
        temporary = path.with_suffix('.tmp.png')
        Image.fromarray(restored).save(temporary)
        temporary.replace(path)
        if i % 50 == 0:
            LOG.info('Real-ESRGAN cache %d/%d', i + 1, len(images))
    marker(directory, 'complete.json', signature, images=len(images), weights_sha256=SR_SHA)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return directory


def global_thresholds(labels, confidence, percentile, directory):
    """Exact classwise nearest-rank percentiles without loading all pixels into RAM."""
    counts = np.zeros(NC(), dtype=np.int64)
    for patch in labels:
        counts += np.bincount(patch.ravel(), minlength=NC())
    thresholds = []
    for c, count in enumerate(counts):
        if not count:
            thresholds.append(1.1)
            continue
        path = directory / 'percentile_scratch.dat'
        values = np.memmap(path, dtype=np.float32, mode='w+', shape=(int(count),))
        offset = 0
        for label, score in zip(labels, confidence):
            chosen = score[label == c]
            values[offset:offset + len(chosen)] = chosen
            offset += len(chosen)
        rank = percentile_index(int(count), percentile)
        values.partition(rank)
        thresholds.append(float(values[rank]))
        del values
        path.unlink()
    return thresholds, counts.tolist()


@torch.inference_mode()
def generate_seeds(args, images, sr_directory, round_dir, initial, signature):
    directory = round_dir / 'seeds'
    directory.mkdir(exist_ok=True)
    if done(directory, 'complete.json', signature):
        verify_labels(directory, len(images)); return
    shape = (len(images), args.crop, args.crop)
    files = [directory / f'{key}.npy' for key in ('labels', 'confidence', 'sr_labels', 'sr_confidence')]
    progress_path = directory / 'prediction_progress.json'
    start = 0
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress['protocol_signature'] != signature or progress['initial_sha256'] != sha256_file(initial):
            raise ValueError('Seed prediction cache changed initializer/protocol')
        start = progress['completed']
    arrays = [np.lib.format.open_memmap(path, mode='r+' if start else 'w+',
              dtype=np.uint8 if i % 2 == 0 else np.float32, shape=shape) for i, path in enumerate(files)]
    model = load_segmentation(initial, args.device).eval()
    for i in range(start, len(images)):
        with Image.open(sr_directory / f'{i:06d}.png') as source:
            sr = source.convert('RGB')
        batch = torch.stack((ManifestDataset._tensor(images.raw(i)), ManifestDataset._tensor(sr))).to(args.device)
        # Same fp32 single-scale inference as the SND evaluator.
        score, label = model(batch).softmax(1).max(1)
        arrays[0][i], arrays[1][i] = label[0].cpu().numpy(), score[0].cpu().numpy()
        arrays[2][i], arrays[3][i] = label[1].cpu().numpy(), score[1].cpu().numpy()
        if (i + 1) % 50 == 0 or i + 1 == len(images):
            for array in arrays:
                array.flush()
            marker(directory, 'prediction_progress.json', signature, completed=i + 1,
                   initial_sha256=sha256_file(initial))
            LOG.info('Round %s seed predictions %d/%d', round_dir.name, i + 1, len(images))
    del model
    thresholds, counts = global_thresholds(arrays[0], arrays[1], args.percentile, directory)
    sr_thresholds, sr_counts = global_thresholds(arrays[2], arrays[3], args.percentile, directory)
    retained = np.zeros(NC(), dtype=np.int64)
    for i in range(len(images)):
        seed = fuse_seeds(*(array[i] for array in arrays), thresholds, sr_thresholds)
        retained += np.bincount(seed[seed != 255], minlength=NC())
        Image.fromarray(seed).save(directory / f'{i:06d}.png')
    marker(directory, 'complete.json', signature, images=len(images), percentile=args.percentile,
           thresholds=thresholds, sr_thresholds=sr_thresholds, initial_sha256=sha256_file(initial),
           original_predicted_counts=counts, sr_predicted_counts=sr_counts, seed_class_counts=retained.tolist(),
           coverage=float(retained.sum() / np.prod(shape)))
    LOG.info('%s seeds coverage %.2f%%; class counts %s', round_dir.name, 100 * retained.sum() / np.prod(shape), retained.tolist())
    if retained.sum() == 0:
        (directory / 'complete.json').unlink()
        raise RuntimeError('No fused seeds; cannot train diffusion')
    arrays.clear()
    array = None  # the flush loop's variable still maps the last volume; Windows cannot unlink a mapped file
    # Raw confidence volumes are several GB; only fused seed PNGs are reused.
    for path in files:
        path.unlink()


def build_diffusion(args):
    encoder, _ = make_model(NC(), architecture=ARCHITECTURE)
    initialize_backbone(encoder, args.imagenet)
    return DDPSegmenter(encoder, bit_scale=args.bit_scale).to(args.device)


def save_training(path, args, model, stage, iteration, optimizer, scaler, signature, round_number, initial):
    state = dict(protocol=B2_PROTOCOL, architecture=ARCHITECTURE, stage=stage, iteration=iteration,
                 round=round_number, seed=args.seed, protocol_signature=signature,
                 initial_sha256=sha256_file(initial), source_checkpoint_sha256=SOURCE_SHA,
                 optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), rng=rng_state(),
                 smoke_only=args.smoke)
    if stage == 'refine':
        state.update(feature_extractor=model.encoder.state_dict(), classifier=model.classifier.state_dict())
    else:
        state['diffusion'] = model.state_dict()
    write_checkpoint(path, state)


def evaluate_segmentation(args, model, round_number, iteration, stage_dir, signature):
    modes, saved_rng = model.training, rng_state()
    try:
        model.eval()
        # rs_bench_v2: selection on the labelled dev split ('metrics'); the test split is only recorded.
        dev = benchmark.has_dev()
        dataset = EvaluationImages(args.data_root, 'target_dev' if dev else 'target_eval', NC(), 0, args.eval_limit)
        metrics = evaluate_at_size(model, dataset, NC(), torch.device(args.device), args.workers, False)
        test = {}
        if dev:
            test_set = EvaluationImages(args.data_root, 'target_eval', NC(), 0, args.eval_limit)
            test = dict(selection_split='target_dev', test_image_count=len(test_set),
                        metrics_test=evaluate_at_size(model, test_set, NC(), torch.device(args.device), args.workers, False))
    finally:
        model.train(modes); restore_rng(saved_rng)
    point = dict(round=round_number, iteration=iteration, metrics=metrics, protocol_signature=signature, **test,
                 image_count=len(dataset), model='student', target_validation_used_for_reporting=True,
                 used_for_training_or_stopping=False, smoke_only=args.smoke)
    curve = stage_dir / 'evaluation_curve.jsonl'
    existing = [json.loads(line) for line in curve.read_text().splitlines()] if curve.exists() else []
    if any(x['iteration'] == iteration for x in existing):
        return
    with curve.open('a', encoding='utf8') as stream:
        stream.write(json.dumps(point) + '\n')
    previous = {}
    for metric, filename in (('miou', 'observed_peak.json'), ('miou5', 'observed_peak_miou5.json')):
        path = stage_dir / filename
        prior = json.loads(path.read_text()) if path.exists() else None
        previous[metric] = prior
        if prior is None or metrics[metric] > prior['metrics'][metric]:
            write_json(path, point)
            # Save both actual peak weights; last carries the next round by default.
            shutil.copy2(stage_dir / 'last.pth', stage_dir / ('best_target_val.pth' if metric == 'miou' else 'best_miou5.pth'))
    percent = lambda x: 'nan' if x is None else f'{100 * x:.2f}'
    prior_text = lambda key: ('none' if previous[key] is None else
        f'{100 * previous[key]["metrics"][key]:.2f}% at step {previous[key]["iteration"]}')
    best6 = json.loads((stage_dir / 'observed_peak.json').read_text())
    best5 = json.loads((stage_dir / 'observed_peak_miou5.json').read_text())
    rows = '\n'.join(f'  {c}: IoU {percent(metrics["iou_by_class"][c])}, Acc {percent(metrics["accuracy_by_class"][c])}, '
                     f'F1 {percent(metrics["f1_by_class"][c])}, Precision {percent(metrics["precision_by_class"][c])}, '
                     f'Recall {percent(metrics["recall_by_class"][c])}' for c in metrics['class_order'])
    LOG.info('Round%d refine step%d: mIoU6 %.2f%% mIoU5 %.2f%%; peak6 %.2f%% at step%d; peak5 %.2f%% at step%d; '
             'previous peak6 %s; previous peak5 %s; aAcc %.2f%% mAcc %.2f%% mF1 %.2f%% mPrecision %.2f%% mRecall %.2f%%\n%s',
             round_number, iteration, 100 * metrics['miou'], 100 * metrics['miou5'],
             100 * best6['metrics']['miou'], best6['iteration'], 100 * best5['metrics']['miou5'], best5['iteration'],
             prior_text('miou'), prior_text('miou5'), 100 * metrics['overall_accuracy'], 100 * metrics['mean_accuracy'],
             100 * metrics['mean_f1'], 100 * metrics['mean_precision'], 100 * metrics['mean_recall'], rows)


def train_stage(args, images, round_dir, initial, signature, round_number, stage):
    directory = round_dir / stage
    directory.mkdir(exist_ok=True)
    if done(directory, 'complete.json', signature):
        if not (directory / 'last.pth').exists():
            raise FileNotFoundError(directory / 'last.pth')
        return
    diffusion = stage == 'diffusion'
    labels = round_dir / ('seeds' if diffusion else 'dense')
    verify_labels(labels, len(images))
    model = build_diffusion(args) if diffusion else load_segmentation(initial, args.device)
    if diffusion:
        # Same norm/position decay exemptions as the official DDP config.
        decay, no_decay = [], []
        for name, parameter in model.named_parameters():
            (no_decay if parameter.ndim == 1 or 'norm' in name or 'pos' in name else decay).append(parameter)
        optimizer = torch.optim.AdamW([{'params': decay}, {'params': no_decay, 'weight_decay': 0}],
                                       lr=args.diffusion_lr, weight_decay=.01)
        base_rates = [args.diffusion_lr] * 2
        steps = args.diffusion_updates or args.diffusion_epochs * math.ceil(len(images) / args.batch_size)
    else:
        base_rates = [args.refine_lr, args.refine_lr * 10]
        optimizer = torch.optim.SGD([{'params': model.encoder.parameters(), 'lr': base_rates[0]},
                                     {'params': model.classifier.parameters(), 'lr': base_rates[1]}],
                                    lr=args.refine_lr, momentum=.9, weight_decay=.01)
        steps = args.refine_updates or args.refine_epochs * math.ceil(len(images) / args.batch_size)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp and args.device.startswith('cuda'))
    start = 0
    checkpoint = directory / 'last.pth'
    if checkpoint.exists():
        saved = load_checkpoint(checkpoint)
        if (saved['protocol_signature'] != signature or saved['initial_sha256'] != sha256_file(initial)
                or saved['stage'] != stage or saved['round'] != round_number):
            raise ValueError(f'Incompatible training resume: {checkpoint}')
        if diffusion:
            model.load_state_dict(saved['diffusion'], strict=True)
        else:
            model.encoder.load_state_dict(saved['feature_extractor'], strict=True)
            model.classifier.load_state_dict(saved['classifier'], strict=True)
        optimizer.load_state_dict(saved['optimizer']); scaler.load_state_dict(saved['scaler'])
        restore_rng(saved['rng']); start = saved['iteration']; del saved
    model.train()
    # Do not let constructing a DataLoader perturb the resumed diffusion noise RNG.
    generator = torch.Generator().manual_seed(args.seed + round_number * 101 + int(diffusion))
    batches = PlannedBatches(len(images), args.batch_size, steps, start, args.seed + round_number * 1000 + int(diffusion) * 100)
    loader = DataLoader(PseudoTraining(images, labels), batch_sampler=batches, num_workers=args.workers,
                        generator=generator, pin_memory=args.device.startswith('cuda'))
    if not diffusion and checkpoint.exists() and start and (start % args.eval_period == 0 or start == steps):
        evaluate_segmentation(args, model, round_number, start, directory, signature)
    for iteration, (batch, masks) in enumerate(loader, start + 1):
        batch, masks = batch.to(args.device), masks.to(args.device)
        factor = (1 - (iteration - 1) / steps) ** (1 if diffusion else .9)
        if diffusion:
            # DDP warmup is not our auxiliary warmup. Keep official 1500-update schedule.
            factor *= min(1., 1e-6 + (1 - 1e-6) * (iteration - 1) / max(1, min(1500, steps)))
        for group, rate in zip(optimizer.param_groups, base_rates):
            group['lr'] = rate * factor
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda' if args.device.startswith('cuda') else 'cpu', enabled=args.amp and args.device.startswith('cuda')):
            if diffusion:
                loss, components = model.training_loss(batch, masks)
            else:
                loss = sparse_ce(model(batch).float(), masks)
                components = {'refine_ce': loss.detach()}
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite {stage} loss at round{round_number} step{iteration}')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))
        if not torch.isfinite(norm):
            raise RuntimeError(f'Nonfinite {stage} gradient')
        scaler.step(optimizer); scaler.update()
        if iteration == start + 1 or iteration % 50 == 0 or iteration == steps:
            LOG.info('Round%d %s %d/%d loss %.5f seed/label coverage %.3f lr %.3g %s',
                     round_number, stage, iteration, steps, loss.item(), (masks != 255).float().mean().item(),
                     optimizer.param_groups[0]['lr'], {k: float(v) for k, v in components.items()})
        if iteration % args.checkpoint_period == 0 or iteration == steps or (not diffusion and iteration % args.eval_period == 0):
            save_training(checkpoint, args, model, stage, iteration, optimizer, scaler, signature, round_number, initial)
        if not diffusion and (iteration % args.eval_period == 0 or iteration == steps):
            evaluate_segmentation(args, model, round_number, iteration, directory, signature)
    marker(directory, 'complete.json', signature, iteration=steps, checkpoint_sha256=sha256_file(checkpoint),
           initial_sha256=sha256_file(initial))
    del model, optimizer, loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.inference_mode()
def propagate(args, images, round_dir, signature, round_number):
    directory = round_dir / 'dense'
    directory.mkdir(exist_ok=True)
    if done(directory, 'complete.json', signature):
        verify_labels(directory, len(images)); return
    diffusion_checkpoint = round_dir / 'diffusion' / 'last.pth'
    model = build_diffusion(args)
    saved = load_checkpoint(diffusion_checkpoint)
    if saved['protocol_signature'] != signature:
        raise ValueError('Diffusion checkpoint protocol mismatch')
    model.load_state_dict(saved['diffusion'], strict=True)
    del saved
    model.eval()
    counts = np.zeros(NC(), dtype=np.int64)
    for batch, indices in inference_loader(images, args):
        index = int(indices[0])
        path = directory / f'{index:06d}.png'
        if path.exists():
            with Image.open(path) as source:
                prediction = np.array(source)
        else:
            with Image.open(round_dir / 'seeds' / f'{index:06d}.png') as source:
                seed = torch.from_numpy(np.array(source, dtype=np.int64))[None].to(args.device)
            # Per-image RNG guarantees identical dense labels after interruption.
            with torch.random.fork_rng(devices=[torch.device(args.device).index or 0] if args.device.startswith('cuda') else []):
                torch.manual_seed(args.seed * 1000003 + round_number * 10000 + index)
                prediction = model.sample(batch.to(args.device), seed, args.sample_steps,
                                          args.time_difference).argmax(1)[0].cpu().numpy().astype(np.uint8)
            temporary = path.with_suffix('.tmp.png')
            Image.fromarray(prediction).save(temporary); temporary.replace(path)
        counts += np.bincount(prediction.ravel(), minlength=NC())
        if index % 50 == 0:
            LOG.info('Round%d DDIM propagation %d/%d', round_number, index + 1, len(images))
    marker(directory, 'complete.json', signature, images=len(images), sample_steps=args.sample_steps,
           class_counts=counts.tolist(), diffusion_sha256=sha256_file(diffusion_checkpoint))
    del model


def report(args):
    rows = []
    for path in sorted(args.output.glob('round*/refine/evaluation_curve.jsonl')):
        rows.extend(json.loads(line) for line in path.read_text().splitlines())
    summary = dict(rounds=[], evaluations=len(rows), smoke_only=args.smoke)
    for round_number in sorted({point['round'] for point in rows}):
        curve = [point for point in rows if point['round'] == round_number]
        best6 = max(curve, key=lambda point: point['metrics']['miou'])
        best5 = max(curve, key=lambda point: point['metrics']['miou5'])
        last = max(curve, key=lambda point: point['iteration'])
        summary['rounds'].append(dict(round=round_number, peak_miou6=best6, peak_miou5=best5, last=last))
        LOG.info('Round%d peak6 %.4f%% at %d, peak5 %.4f%% at %d, last6 %.4f%% last5 %.4f%%', round_number,
                 100 * best6['metrics']['miou'], best6['iteration'], 100 * best5['metrics']['miou5'], best5['iteration'],
                 100 * last['metrics']['miou'], 100 * last['metrics']['miou5'])
    if rows:
        summary['global_peak_miou6'] = max(rows, key=lambda point: point['metrics']['miou'])
        summary['global_peak_miou5'] = max(rows, key=lambda point: point['metrics']['miou5'])
    write_json(args.output / 'summary.json', summary)
    with (args.output / 'curve.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['round', 'step', 'mIoU6', 'mIoU5', *CLASS_NAMES[NC()]])
        for point in rows:
            writer.writerow([point['round'], point['iteration'], point['metrics']['miou'], point['metrics']['miou5'], *point['metrics']['iou']])
    temporary = args.output / 'results_portable.zip.tmp'
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(args.output.rglob('*')):
            if path.is_file() and path.suffix in ('.json', '.jsonl', '.log', '.csv', '.md'):
                bundle.write(path, path.relative_to(args.output))
    temporary.replace(args.output / 'results_portable.zip')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('all', 'seeds', 'diffusion', 'propagate', 'refine', 'report'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/remote_sensing/siamseg_sfuda_b2_v1')
    parser.add_argument('--source', type=Path, default=ROOT / 'results_remote_sensing/siamseg_sfuda_b2_v1/vh2pd/source/seed1/selected_target_val_step003000.pth')
    parser.add_argument('--imagenet', type=Path, default=ROOT / 'pretrain/mit_b2_20220624-66e8bf70.pth')
    parser.add_argument('--sr-weights', type=Path, default=ROOT / 'pretrained/dgle/RealESRGAN_x4plus.pth')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--round', type=int, default=1, help='Round for an individual stage')
    parser.add_argument('--diffusion-epochs', type=int, default=20, help='Engineering budget; DGLE does not disclose this value')
    parser.add_argument('--refine-epochs', type=int, default=10)
    parser.add_argument('--diffusion-updates', type=int, default=0, help='Override epoch budget')
    parser.add_argument('--refine-updates', type=int, default=0, help='Override epoch budget')
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--diffusion-lr', type=float, default=6e-5)
    parser.add_argument('--refine-lr', type=float, default=2e-5)
    parser.add_argument('--percentile', type=float, default=.6)
    parser.add_argument('--bit-scale', type=float, default=.01)
    parser.add_argument('--time-difference', type=int, default=1, help='Official DDP DDIM lookahead')
    parser.add_argument('--sample-steps', type=int, default=3)
    parser.add_argument('--sr-tile', type=int, default=128)
    parser.add_argument('--eval-period', type=int, default=500)
    parser.add_argument('--checkpoint-period', type=int, default=500)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--data-limit', type=int, default=0)
    parser.add_argument('--eval-limit', type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.percentile <= 1 or any(x < 1 for x in (args.rounds, args.round, args.sample_steps, args.sr_tile,
            args.batch_size, args.eval_period, args.checkpoint_period, args.diffusion_epochs, args.refine_epochs)):
        parser.error('Invalid positive budget or percentile')
    if any(not math.isfinite(v) or v <= 0 for v in (args.bit_scale, args.diffusion_lr, args.refine_lr)):
        parser.error('Learning rates and bit scale must be finite and positive')
    if min(args.diffusion_updates, args.refine_updates, args.time_difference, args.data_limit, args.eval_limit, args.workers) < 0:
        parser.error('Negative count/offset')
    if not args.smoke and (args.data_limit or args.eval_limit):
        parser.error('Partial target datasets are permitted only for --smoke')
    if args.smoke:
        args.crop = 64
        args.batch_size = 1
        args.data_limit = args.data_limit or 2
        args.eval_limit = args.eval_limit or 2
        args.diffusion_updates = args.refine_updates = 2
        args.eval_period = args.checkpoint_period = 1
    else:
        args.crop = 512
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage != 'report' and os.name != 'nt':
        import fcntl
        lock = (args.output / '.training.lock').open('w')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another DGLE process is writing to {args.output}')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.output / 'train.log')])
    if args.stage == 'report':
        report(args); return
    if int(os.environ.get('SLURM_NTASKS', '1')) > 1 and 'SLURM_PROCID' in os.environ:
        raise RuntimeError('DGLE is single-process; use srun --ntasks=1')
    torch.set_num_threads(args.threads)
    global SOURCE_SHA
    benchmark.set_root(args.data_root)
    SOURCE_SHA = sha256_file(args.source)
    if sha256_file(args.sr_weights) != SR_SHA:
        raise ValueError(f'Protocol weights changed: {args.sr_weights}')
    source = load_checkpoint(args.source)
    expected = dict(protocol=B2_PROTOCOL, task=benchmark.spec()['source_task'], architecture=ARCHITECTURE,
                    num_classes=NC(), stage='source', smoke_only=False)
    for key, value in expected.items():
        if source.get(key) != value:
            raise ValueError(f'Source checkpoint mismatch: {key}')
    protocol_path = ROOT / 'configs/remote_sensing/siamseg_sfuda_b2_v1.json'
    if source['protocol_sha256'] != sha256_file(protocol_path):
        raise ValueError('Dataset protocol changed since source training')
    if (source['source_manifest_sha256'] != sha256_file(args.data_root / 'manifests' / 'source_train.csv') and
            source['source_manifest_sha256'] not in benchmark.spec()['legacy_source_manifests']):
        raise ValueError('Manifest mismatch: source_train')
    if source['backbone_sha256'] != sha256_file(args.imagenet):
        raise ValueError('Diffusion ImageNet backbone differs from source protocol')
    del source
    images = TargetImages(args)
    settings = {key: value for key, value in vars(args).items() if key not in
                ('stage', 'round', 'rounds', 'output', 'workers', 'threads', 'device', 'data_root', 'source', 'imagenet', 'sr_weights')}
    settings.update(method='DGLE-JSTARS2026-DDP-MiTB2-v1', source_sha256=SOURCE_SHA, sr_sha256=SR_SHA,
                    protocol_sha256=sha256_file(protocol_path), image_count=len(images),
                    manifest_sha256={split: sha256_file(args.data_root / 'manifests' / f'{split}.csv')
                                     for split in ('target_train', 'target_eval') + (('target_dev',) if benchmark.has_dev() else ())},
                    implementation_sha256={name: sha256_file(ROOT / name) for name in
                        ('scripts/dgle.py', 'train_DGLE_remote.py', 'core/models/segformer.py',
                         'train_SRMP_remote.py', 'scripts/remote_sensing_transforms.py',
                         'scripts/diagnose_crots_remote.py')},
                    round_initializer='previous_round_last', source_selection='last_scheduled source checkpoint',
                    diffusion_initializer='same_ImageNet_MiTB2_each_round', target_training_labels='none',
                    paper_budget_disclosure='diffusion epochs unspecified; 20 default; refinement10 from matched-budget section')
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    path = args.output / 'protocol.json'
    if path.exists() and json.loads(path.read_text())['signature'] != signature:
        raise ValueError('Experiment settings/code changed; use a new EXPERIMENT_ID')
    write_json(path, dict(signature=signature, settings=settings))
    seed_all(args.seed)
    for round_number in range(1, args.rounds + 1) if args.stage == 'all' else [args.round]:
        seed_all(args.seed + round_number * 100)
        round_dir = args.output / f'round{round_number:02d}'
        round_dir.mkdir(exist_ok=True)
        initial = args.source if round_number == 1 else args.output / f'round{round_number - 1:02d}/refine/last.pth'
        if round_number > 1 and not done(initial.parent, 'complete.json', signature):
            raise RuntimeError('Previous refinement round must be complete before generating new seeds')
        if args.stage in ('all', 'seeds'):
            sr_directory = prepare_sr(args, images, signature)
            generate_seeds(args, images, sr_directory, round_dir, initial, signature)
        if args.stage in ('all', 'diffusion'):
            if not done(round_dir / 'seeds', 'complete.json', signature):
                raise RuntimeError('Generate seeds before training diffusion')
            train_stage(args, images, round_dir, initial, signature, round_number, 'diffusion')
        if args.stage in ('all', 'propagate'):
            if not done(round_dir / 'diffusion', 'complete.json', signature):
                raise RuntimeError('Finish diffusion training before propagation')
            propagate(args, images, round_dir, signature, round_number)
        if args.stage in ('all', 'refine'):
            if not done(round_dir / 'dense', 'complete.json', signature):
                raise RuntimeError('Finish dense propagation before refinement')
            train_stage(args, images, round_dir, initial, signature, round_number, 'refine')
        report(args)
    if args.stage == 'all':
        marker(args.output, 'complete.json', signature, rounds=args.rounds)


if __name__ == '__main__':
    main()
