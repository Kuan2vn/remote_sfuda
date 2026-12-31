"""The v3 suite: looks from metadata, fusion, benchmarks with mapped labels, queue, tables."""
import contextlib
import copy
import csv
import io
import json
import os
import sys
import tempfile
import time
import unittest
import unittest.mock
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts import collect_v3, export_figures, final_form, queue_v3
from train_SRMP_remote import ManifestDataset
from scripts.prepare_cross import CROSS, ISPRS_TO_LOVEDA, REPORT, build as prepare
from scripts.restoration import (ARMS, LookTeacher, assemble, combine, domains, is_recorded, plan, read, resolve, validate)

CODE = Path(__file__).resolve().parents[1]
CONFIG = json.loads((CODE / 'configs' / 'benchmarks.json').read_text(encoding='utf-8'))


def meta(name):
    if name in CROSS:
        return dict(dataset='cross', source='loveda', source_bands='RGB', target=CROSS[name]['target'],
                    target_bands=CROSS[name]['target_bands'], classes=CONFIG['loveda']['classes'])
    spec = CONFIG['benchmarks'][name]
    return dict(spec, classes=CONFIG[spec['dataset']]['classes'])


class Pointwise(torch.nn.Module):
    """A model whose logits depend on the pixel only, so that every look can be checked by hand."""

    def __init__(self, classes=6):
        super().__init__()
        self.seen, self.classes = [], classes
        self.weight = torch.nn.Parameter(torch.randn(classes, 3, generator=torch.Generator().manual_seed(0)))

    def forward(self, x):
        self.seen.append(tuple(x.shape))
        return None, torch.einsum('cb,nbhw->nchw', self.weight, x)


def classify(z, size):
    return torch.nn.functional.interpolate(z, size=size, mode='bilinear', align_corners=False)


class Metadata(unittest.TestCase):
    def test_what_differs(self):
        expected = {'vh2pd_rgb': (5 / 9, ['NIR*', 'R', 'G'], 1), 'vh2pd_irrg': (5 / 9, ['NIR', 'G', 'G'], 1),
                    'pd2vh_irrg': (9 / 5, ['NIR', 'G', 'G'], -1), 'pdrgb2vh': (9 / 5, ['R', 'G', 'G'], -1),
                    'love2pd': (1 / 6, ['R', 'G', 'B'], 1), 'love2vh': (3 / 10, ['R', 'G', 'G'], 0),
                    'loveda_r2u': (1, ['R', 'G', 'B'], 0)}
        for name, (scale, planes, season) in expected.items():
            p = plan(meta(name))
            self.assertAlmostEqual(p['scale'], scale)
            self.assertEqual((p['planes'], p['season']), (planes, season), name)

    def test_same_acquisition_is_the_host(self):
        self.assertTrue(all(resolve(meta('loveda_r2u'), arm) is None for arm in ARMS))

    def test_method(self):
        s = resolve(meta('vh2pd_rgb'), 'picst')
        recorded, restored = s['looks']
        self.assertTrue(is_recorded(recorded, s['bands']) and recorded['season'] == 0)
        self.assertEqual((restored['planes'], restored['season'], s['reader'], s['align']), (['NIR*', 'R', 'G'], 1, 'teacher', None))

    def test_controls(self):
        back = resolve(meta('vh2pd_irrg'), 'reversed')['looks'][1]
        self.assertAlmostEqual(back['scale'], 9 / 5)
        self.assertEqual((back['season'], back['planes']), (-1, ['NIR', 'G', 'B']))
        self.assertEqual(len(resolve(meta('pd2vh_irrg'), 'tta')['looks']), 4)
        s = resolve(meta('vh2pd_irrg'), 'aligned')                   # images only: no second look, no season shift
        self.assertEqual((s['align']['planes'], s['looks'][0]['season'], len(s['looks'])), (['NIR', 'G', 'G'], 0, 1))
        self.assertIsNone(resolve(meta('pd2vh_irrg'), 'aligned'))    # enlarged student input
        self.assertIsNone(resolve(meta('love2vh'), 'season'))        # same season
        self.assertIsNone(resolve(meta('love2pd'), 'gsd_season'))    # repeats picst

    def test_sweep_changes_one_setting(self):
        from scripts.evaluate_looks import sweep
        names = {'vh2pd_rgb': ['gsd x0.5', 'gsd x0.71', 'gsd x1.41', 'gsd x2', 'd x0.5', 'd x2'],
                 'pd2vh_irrg': ['gsd x0.5', 'gsd x0.71', 'gsd x1.41', 'd x0.5', 'd x2'],  # x2 would be 3.6 times larger
                 'love2vh': ['gsd x0.5', 'gsd x0.71', 'gsd x1.41', 'gsd x2']}             # same season
        for name, expected in names.items():
            s = resolve(meta(name), 'picst')
            arms = sweep(s)
            self.assertEqual(list(arms), [*expected, 'looks 1:2', 'looks 2:1'])
            for arm, changed in arms.items():
                if arm.startswith('looks'):
                    self.assertEqual([changed['looks'].count(k) for k in s['looks']], [int(n) for n in arm[6:].split(':')])
                    continue
                (recorded, look), (same, right) = changed['looks'], s['looks']
                key, factor = ('scale' if arm.startswith('gsd') else 'season'), float(arm.split('x')[1])
                self.assertEqual(recorded, same)
                self.assertEqual({k: v for k, v in look.items() if k != key}, {k: v for k, v in right.items() if k != key})
                self.assertAlmostEqual(look[key], right[key] * factor)

    def test_settings_survive_json(self):
        for name in (*CONFIG['benchmarks'], *CROSS):
            for arm in ARMS:
                s = resolve(meta(name), arm)
                if s is not None:
                    self.assertEqual(validate(json.loads(json.dumps(s))), s)
        with self.assertRaises(ValueError):
            validate(dict(resolve(meta('vh2pd_rgb'), 'picst'), extra=1))


class Looks(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(1)
        self.x = torch.nn.functional.interpolate(torch.randn(2, 3, 8, 8, generator=g) * .3, size=64, mode='bilinear')
        self.model = Pointwise()
        self.z = classify(self.model(self.x)[1], (64, 64))

    def test_identical_looks_give_the_host(self):
        s = resolve(meta('vh2pd_rgb'), 'picst')
        s['looks'][1] = dict(s['looks'][0])
        out = LookTeacher(s).fuse(self.z, self.x, self.model, classify)
        self.assertTrue(torch.allclose(out.softmax(1), self.z.softmax(1), atol=1e-6))
        small = lambda t: torch.nn.functional.interpolate(t, size=40, mode='bilinear').softmax(1)
        self.assertTrue(torch.allclose(small(out), small(self.z), atol=1e-5))  # also after the trainer's resampling

    def test_missing_nir_is_red_plus_green_excess(self):
        rgb = torch.tensor([[50., 90., 40.], [200., 100., 50.]])[:, :, None, None]
        out = assemble(rgb, ['R', 'G', 'B'], ['NIR*', 'R', 'G'])[:, :, 0, 0]
        self.assertEqual(out.tolist(), [[140., 50., 90.], [200., 200., 100.]])

    def test_season_shifts_the_vegetation_of_the_restored_look_only(self):
        looks = resolve(meta('vh2pd_irrg'), 'picst')['looks']
        zero = torch.zeros(1, 6, 1, 1)
        p = combine([zero, zero], looks, 3, 2.)[0, :, 0, 0]
        restored = torch.softmax(torch.tensor([0., 0, 0, 2, 0, 0]), 0)
        self.assertTrue(torch.allclose(p, (torch.full((6,), 1 / 6) + restored) / 2))
        lowered = combine([zero, zero], resolve(meta('pd2vh_irrg'), 'picst')['looks'], 3, 2.)[0, 3, 0, 0]
        self.assertLess(float(lowered), 1 / 6)

    def test_every_look_returns_to_the_recorded_grid(self):
        look = dict(scale=1.0, planes=['R', 'G', 'B'], flip=True, season=0)
        z = read(self.x, look, ['R', 'G', 'B'], self.model, classify)
        self.assertTrue(torch.allclose(z, self.z, atol=1e-5))  # a pointwise model does not see a flip
        self.model.seen.clear()
        z = read(self.x, dict(look, flip=False, scale=1.8), ['R', 'G', 'B'], self.model, classify)
        self.assertEqual((tuple(z.shape), self.model.seen), ((2, 6, 64, 64), [(1, 3, 115, 115)] * 2))  # one image at a time
        self.assertLess(float((z - self.z).abs().mean()), .05)

    def test_input_alignment_reaches_the_teacher_copy(self):
        teacher = LookTeacher(resolve(meta('vh2pd_irrg'), 'aligned'))
        teacher.attach(self.model)
        clone = copy.deepcopy(self.model)
        clone.seen.clear()
        self.assertEqual(clone(self.x)[1].shape[-1], 36)
        self.assertEqual(list(clone.state_dict()), list(Pointwise().state_dict()))

    def test_season_shift_is_measured_on_the_recorded_image_in_every_arm(self):
        for arm in ('picst', 'season', 'season_both', 'gsd_season', 'restored_only', 'source_reader'):
            reader, other = Pointwise(), Pointwise()
            settings = resolve(meta('vh2pd_irrg'), arm)
            frozen = (reader, classify) if settings['reader'] == 'source' else None
            LookTeacher(settings, frozen).update(self.x, other if frozen else reader, classify, 0)
            self.assertEqual(({s[-1] for s in reader.seen}, other.seen), ({64}, []), arm)  # by the model that reads the look
        idle = Pointwise()
        LookTeacher(resolve(meta('vh2pd_irrg'), 'gsd_bands')).update(self.x, idle, classify, 0)
        self.assertEqual(idle.seen, [])

    def test_estimator_state_resumes(self):
        a = LookTeacher(resolve(meta('vh2pd_rgb'), 'picst'))
        a.drops.extend([torch.tensor([1., 2.]), torch.tensor([4.])])
        a.delta, a.last_update = 2., 150
        b = LookTeacher(a.s)
        b.load_state_dict(copy.deepcopy(a.state_dict()))
        self.assertEqual((b.delta, b.last_update, len(b.drops), b.drops.maxlen), (2., 150, 2, 20))

    def test_decay(self):
        from scripts.run_v3 import ENDPOINT
        settings, full = (resolve(meta('vh2pd_irrg'), a) for a in ('decay', 'picst'))
        self.assertEqual(({k: v for k, v in settings.items() if k not in ('fade', 'arm')}, settings['fade']),
                         ({k: v for k, v in full.items() if k != 'arm'}, ENDPOINT))
        self.assertNotIn('fade', full)
        teacher, both = LookTeacher(settings), LookTeacher(full)
        fuse = lambda t: t.fuse(self.z, self.x, self.model, classify).softmax(1)
        own = self.z.softmax(1)
        for step, share in ((0, 1.), (4500, .5), (9000, 0.)):  # share of the fixed ½ : ½ correction that is left
            teacher.step = step
            self.assertTrue(torch.allclose(fuse(teacher), own + share * (fuse(both) - own), atol=1e-5), step)
        teacher.update(self.x, self.model, classify, 3000)
        resumed = LookTeacher(settings)
        resumed.load_state_dict(copy.deepcopy(teacher.state_dict()))
        self.assertAlmostEqual(resumed.weights()[1], 1 / 3)
        with self.assertRaises(ValueError):
            validate(dict(settings, fade=0))
        for benchmark in ('vh2pd_rgb', *queue_v3.ENSEMBLE):  # each variant differs from decay in one thing only
            decay = resolve(meta(benchmark), 'decay')
            recorded, restored = decay['looks']
            planes = ['NIR*' if p == 'NIR*' else recorded['planes'][i] for i, p in enumerate(restored['planes'])]
            for arm, change in ((queue_v3.NO_SEASON, dict(season=0)), ('decay_nir', dict(planes=planes))):
                expected = dict(decay, arm=arm, looks=[recorded, dict(restored, **change)])
                self.assertEqual(resolve(meta(benchmark), arm), expected)
            self.assertEqual(resolve(meta(benchmark), 'decay_from_1'), dict(decay, arm='decay_from_1', start=1.))
        self.assertEqual(resolve(meta('vh2pd_rgb'), 'decay_nir')['looks'][1]['planes'], ['NIR*', 'G', 'B'])
        self.assertIsNone(resolve(meta('love2pd'), 'decay_nir'), 'the same bands: nothing changes')
        first = LookTeacher(resolve(meta('vh2pd_irrg'), 'decay_from_1'))
        self.assertEqual([setattr(first, 'step', n) or first.weights() for n in (0, 4500, 9000)], [(0., 1.), (.5, .5), (1., 0.)])
        with self.assertRaises(ValueError):
            validate(dict(settings, start=1.5))
        generic = LookTeacher(resolve(meta('vh2pd_irrg'), 'decay_tta'))  # the same share of the recorded look as in decay
        self.assertEqual(generic.weights(), (.5, *[.5 / 3] * 3))
        generic.step = 9000
        self.assertTrue(torch.allclose(fuse(generic), own, atol=1e-5))
        self.assertEqual(generic.last_record['look_restored_weight'], 0)

    def test_source_reader_never_shows_the_restored_look_to_the_teacher(self):
        source, teacher = Pointwise(), Pointwise()
        LookTeacher(resolve(meta('vh2pd_irrg'), 'source_reader'), (source, classify)).fuse(self.z, self.x, teacher, classify)
        self.assertEqual((teacher.seen, [s[-1] for s in source.seen]), ([], [36]))


class CrossDataset(unittest.TestCase):
    def test_target_labels_are_mapped_and_source_labels_are_not(self):
        import benchmark
        from scripts.diagnose_crots_remote import EvaluationImages
        from train_SRMP_remote import ManifestDataset
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / 'chips').mkdir()
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(data / 'chips' / '1_0_0.png')
            Image.fromarray(np.array([[0, 1, 2, 3, 4, 5, 255, 0]] * 8, np.uint8)).save(data / 'chips' / 'label.png')
            for name in ('loveda_r2u', 'vh2pd_rgb', 'pd2vh_irrg'):
                (data / 'benchmarks' / name / 'manifests').mkdir(parents=True)
                for split in ('source_train', 'source_val', 'target_train', 'target_dev', 'target_eval'):
                    label = '' if split == 'target_train' else 'chips/label.png'
                    (data / 'benchmarks' / name / 'manifests' / f'{split}.csv').write_text(f'image,label\nchips/1_0_0.png,{label}\n')
                (data / 'benchmarks' / name / 'metadata.json').write_text(json.dumps(dict(
                    version='rs_bench_v2', source_task=name, classes=CONFIG['loveda']['classes'], target_dev_ids=[], target_eval_ids=[],
                    counts=dict.fromkeys(('source_train', 'source_val', 'target_train', 'target_dev', 'target_eval'), 1))))
            prepare(data)
            before = (data / 'benchmarks/love2pd/metadata.json').stat().st_mtime_ns
            prepare(data)  # a second call changes nothing
            root = data / 'benchmarks' / 'love2pd'
            self.assertEqual((root / 'metadata.json').stat().st_mtime_ns, before)
            self.assertEqual(benchmark.describe(root)['source_task'], 'loveda_r2u')
            self.assertEqual(EvaluationImages(root, 'target_eval', 7, 0)[0][1][0].tolist(), [2, 1, 0, 5, 255, 255, 255, 2])
            self.assertEqual(ManifestDataset(root, 'target_dev', 'eval', 7, 8)[0][1][0].tolist(), [2, 1, 0, 5, 255, 255, 255, 2])
            self.assertEqual(EvaluationImages(root, 'source_val', 7, 0)[0][1][0].tolist(), [0, 1, 2, 3, 4, 5, 255, 0])
        names = CONFIG['loveda']['classes']
        self.assertEqual([names[i] if i < 7 else None for i in ISPRS_TO_LOVEDA], ['road', 'building', 'background', 'forest', None, None])
        self.assertTrue(set(REPORT) <= set(names))


class QueueOrder(unittest.TestCase):
    def test_every_job_exists_and_applies(self):
        from scripts.run_v3 import HOSTS, PICST_HOSTS
        jobs = queue_v3.build()
        self.assertEqual(len(jobs), len({name for _, name, _ in jobs}))
        produced = {name.split('/')[1] for _, name, _ in jobs if name.startswith('source/')} | {'vh2pd'}
        for block, name, needs in jobs:
            parts = name.split('/')
            if parts[0] == 'source':
                self.assertIn(parts[1], CONFIG['benchmarks'])
                continue
            self.assertIn(needs, produced, name)
            if parts[0] == 'probe':
                self.assertIn(parts[1], queue_v3.PROBES)
            elif parts[0] == 'looks':
                self.assertIsNotNone(resolve(meta(parts[1]), 'picst'))
            elif parts[0] == 'figures':
                self.assertIn(parts[1], final_form.SHOWN)
            else:
                benchmark, host, arm, seed = parts
                self.assertIn(host, HOSTS)
                self.assertRegex(seed, r'^seed[123]$')
                if arm == 'picst_v2':
                    self.assertEqual(plan(meta(benchmark))['season'], 1)
                elif arm != 'host':
                    self.assertIn(host, PICST_HOSTS)
                    self.assertIsNotNone(final_form.resolve(meta(benchmark), arm), name)
        self.assertEqual({p for p in queue_v3.PROBES}, {n.split('/')[1] for _, n, _ in jobs if n.startswith('probe/')})

    def test_core(self):
        jobs = [(name, needs) for block, name, needs in queue_v3.build() if block == queue_v3.CORE]
        runs = {name.removesuffix('/seed1') for name, _ in jobs if name.count('/') == 3}
        pairs = {f'{b}/dtst/{a}' for b in ('vh2pd_rgb', 'vh2pd_irrg', 'love2pd', 'pd2vh_irrg') for a in ('host', 'picst')} | \
            {'vh2pd_rgb/stable_st/host', 'vh2pd_rgb/stable_st/picst'}
        controls = {f'{b}/dtst/{a}' for b, arms in dict(
            vh2pd_irrg=('tta', 'bands_season', 'gsd_bands', 'aligned', 'source_reader'),
            pd2vh_irrg=('tta', 'bands_season', 'gsd_bands'),
            love2pd=('aligned', 'restored_only'), vh2pd_rgb=('gsd_season',)).items() for a in arms}
        self.assertEqual(runs, pairs | controls)
        order = [name.removesuffix('/seed1') for name, _ in jobs]
        self.assertLess(max(map(order.index, pairs)), min(map(order.index, controls)), 'does it work? comes first')
        self.assertEqual({name for name, _ in jobs if name.count('/') != 3},
                         {'source/loveda_r2u', 'source/pd2vh_irrg'} | {f'looks/{r[:-10]}' for r in runs if r.endswith('/dtst/host')})
        self.assertTrue({needs for _, needs in jobs} <= {None, 'vh2pd', 'loveda_r2u', 'pd2vh_irrg'})
        self.assertEqual([b for b, _, _ in queue_v3.build()[:len(jobs)]], [queue_v3.CORE] * len(jobs))
        for operator, (arm, benchmarks) in queue_v3.WITHOUT.items():  # one look is recorded, the other lacks only this operator
            key = dict(gsd='scale', bands='planes', season='season')[operator]
            for benchmark in benchmarks:
                full, less = (resolve(meta(benchmark), a)['looks'] for a in ('picst', arm))
                self.assertEqual(less, [full[0], dict(full[1], **{key: full[0][key]})])

    def test_runs_after_the_core(self):
        jobs = [j for j in queue_v3.build() if j[0] == queue_v3.READER]
        self.assertEqual([n.removesuffix('/seed1') for _, n, _ in jobs],
                         ['pd2vh_irrg/dtst/source_reader', 'vh2pd_rgb/stable_st/source_reader',
                          'vh2pd_rgb/dtst/source_reader', 'vh2pd_irrg/dtst/decay', 'pd2vh_irrg/dtst/decay'])

    def test_runs_that_settle_the_method(self):
        names = [n for block, n, _ in queue_v3.build() if block == queue_v3.SETTLE]
        self.assertEqual([n.removesuffix('/seed1') for n in names], [
            'vh2pd_rgb/dtst/decay', 'love2pd/dtst/decay',
            'vh2pd_rgb/dtst/decay_nir', 'pd2vh_irrg/dtst/decay_nir', 'vh2pd_irrg/dtst/decay_nir',
            'vh2pd_irrg/dtst/decay_gsd_bands', 'pd2vh_irrg/dtst/decay_gsd_bands',
            'love2pd/dtst/decay_from_1', 'vh2pd_rgb/dtst/decay_from_1',
            'vh2pd_irrg/dtst/decay_tta', 'pd2vh_irrg/dtst/decay_tta', 'vh2pd_rgb/stable_st/decay'])
        self.assertFalse([n for n in names if 'pdrgb2vh' in n or 'love2vh' in n], 'two benchmarks stay unread')

    def test_runs_of_the_paper(self):
        jobs = queue_v3.selected()
        self.assertEqual([n for b, n, _ in jobs if b not in (queue_v3.PAPER, queue_v3.FIGURES, queue_v3.EXTRA)], ['source/loveda_r2u', 'source/pd2vh_irrg'])
        names = [n for b, n, _ in jobs if b == queue_v3.PAPER]
        self.assertEqual([n for n in names if n.count('/') == 1], ['source/pdrgb2vh', 'looks/pdrgb2vh', 'looks/love2vh'])
        runs = [n for n in names if n.count('/') == 3]
        self.assertEqual(len(runs), 47)
        self.assertEqual(runs[:6], [f'{r}/seed1' for r in (
            'pdrgb2vh/dtst/host', 'pdrgb2vh/dtst/decay', 'love2vh/dtst/host', 'love2vh/dtst/decay',
            'vh2pd_irrg/s3t/host', 'vh2pd_irrg/s3t/decay_nir')])
        count = lambda test: sum(map(test, (n.split('/') for n in runs)))
        self.assertEqual([count(lambda r: r[1] in ('s3t', 'stable_st')), count(lambda r: r[3] != 'seed1'),
                          count(lambda r: r[1] in ('prosfda', 'stcgn'))], [11, 12, 6])
        everything = {n for _, n, _ in queue_v3.build()}
        for b in queue_v3.DIFFERENT:
            self.assertIn(f'{b}/dtst/{final_form.METHOD[b]}/seed1', everything)

    def test_runs_added_after_the_paper_runs(self):
        jobs = queue_v3.selected()
        names = [n for b, n, _ in jobs if b == queue_v3.EXTRA]
        self.assertEqual([b for b, _, _ in jobs[-len(names):]], [queue_v3.EXTRA] * len(names), 'they come last')
        self.assertEqual(names, [f'{b}/dtst/decay_nir_inverse_gsd/seed1' for b in final_form.ISPRS] + [
            'love2pd/s3t/host/seed1', 'love2vh/s3t/host/seed1', 'love2pd/stable_st/host/seed1', 'love2vh/stable_st/host/seed1'] + [
            f'{b}/dtst/{a}/seed{s}' for s in (2, 3) for b in ('love2pd', 'love2vh') for a in ('host', 'decay_from_1')] + [
            f'pdrgb2vh/{r}/seed1' for r in ('s3t/host', 's3t/decay', 'stable_st/host', 'stable_st/decay', 'prosfda/host')] + [
            f'{b}/{h}/decay_from_1/seed1' for h in ('s3t', 'stable_st') for b in ('love2pd', 'love2vh')] + [
            'love2pd/prosfda/host/seed1', 'love2vh/prosfda/host/seed1'] + [
            f'pdrgb2vh/dtst/{a}/seed1' for a in ('decay_gsd_bands', 'decay_no_gsd', 'picst', 'decay_tta')] + [
            f'pdrgb2vh/dtst/{a}/seed{s}' for s in (2, 3) for a in ('host', 'decay')] + [
            f'{b}/s3t/{a}/seed{s}' for s in (2, 3) for b, m in (('pd2vh_irrg', 'decay_nir'), ('pdrgb2vh', 'decay'), (
                'vh2pd_rgb', 'decay_nir'), ('vh2pd_irrg', 'decay_nir')) for a in ('host', m)] + [
            'love2pd/dtst/decay_from_1_no_gsd/seed1', 'love2vh/dtst/decay_from_1_no_gsd/seed1'])
        self.assertEqual(len(names), 52)
        for b in queue_v3.DIFFERENT:
            scale = plan(meta(b))['scale']
            self.assertEqual(b in final_form.LARGE_GAP, max(scale, 1 / scale) > 2, b)

    def test_fourth_pair_has_what_the_other_three_have(self):
        done = {n for b, n, _ in queue_v3.selected() if b in (queue_v3.PAPER, queue_v3.EXTRA)}
        self.assertEqual(final_form.METHOD['pdrgb2vh'], 'decay')
        full = final_form.resolve(meta('pdrgb2vh'), 'decay')
        change = lambda **k: [full['looks'][0], dict(full['looks'][1], **k)]
        plain = {k: v for k, v in full.items() if k != 'fade'}
        self.assertEqual({p: final_form.resolve(meta('pdrgb2vh'), a) for p, a in final_form.FOURTH_PARTS.items() if p != 'acquisition'}, {
            'season': dict(full, arm='decay_gsd_bands', looks=change(season=0)),
            'gsd': dict(full, arm='decay_no_gsd', looks=change(scale=1.0)), 'falling weight': dict(plain, arm='picst')})
        for part in final_form.PARTS:  # every part is taken away once, "bands" in the paper block
            arm = final_form.FOURTH_PARTS.get(part) or final_form.PARTS[part]['pdrgb2vh']
            self.assertIn(f'pdrgb2vh/dtst/{arm}/seed1', done)
            self.assertIsNotNone(final_form.resolve(meta('pdrgb2vh'), arm))

    def test_weight_from_1_without_gsd(self):
        for b in final_form.LARGE_GAP:  # only the scale of the restored look differs
            full, without = (final_form.resolve(meta(b), a) for a in ('decay_from_1', 'decay_from_1_no_gsd'))
            self.assertNotEqual(full['looks'][1]['scale'], 1)
            self.assertEqual(without, dict(full, arm='decay_from_1_no_gsd', looks=[
                full['looks'][0], dict(full['looks'][1], scale=1.0)]))
            LookTeacher(json.loads(json.dumps(without)))

    def test_inverse_gsd_factor(self):
        for b in final_form.ISPRS:  # only the factor differs from the method, and it goes the other way
            full, inverse = (final_form.resolve(meta(b), a) for a in (final_form.METHOD[b], final_form.INVERSE_GSD))
            scale = full['looks'][1]['scale']
            self.assertEqual(inverse, dict(full, arm=final_form.INVERSE_GSD, looks=[
                full['looks'][0], dict(full['looks'][1], scale=1 / scale)]))
            self.assertAlmostEqual(inverse['looks'][1]['scale'], 5 / 9 if b == 'pd2vh_irrg' else 9 / 5)
            LookTeacher(json.loads(json.dumps(inverse)))
        self.assertIsNone(final_form.resolve(meta('loveda_r2u'), final_form.INVERSE_GSD))
        self.assertEqual(final_form.resolve(meta('vh2pd_rgb'), 'decay_nir'), resolve(meta('vh2pd_rgb'), 'decay_nir'))

    def test_form_of_the_method(self):
        look = lambda b, arm: resolve(meta(b), arm)['looks'][1]
        for b, arm in final_form.METHOD.items():  # bands change only if exactly one of the two sensors has a NIR band
            source, target = (d[1] for d in domains(meta(b)))
            recorded = resolve(meta(b), arm)['bands']
            expected = {(True, False): ['NIR*', *recorded[1:]], (False, True): ['R', 'G', 'G']}.get(
                ('IR' in source, 'IR' in target), recorded)
            self.assertEqual(look(b, arm)['planes'], expected, b)
            self.assertEqual(look(b, arm)['scale'], plan(meta(b))['scale'])
        for part, key in (('season', 'season'), ('gsd', 'scale'), ('bands', 'planes')):  # each ablation takes away one thing
            for b, arm in final_form.PARTS[part].items():
                full = resolve(meta(b), final_form.METHOD[b])
                less = dict(full, arm=arm, looks=[full['looks'][0], dict(full['looks'][1], **{key: full['looks'][0][key]})])
                self.assertEqual(resolve(meta(b), arm), less, (b, arm))
        for b, arm in final_form.PARTS['falling weight'].items():
            full = resolve(meta(b), final_form.METHOD[b])
            full.pop('fade')
            self.assertEqual(resolve(meta(b), arm), dict(full, arm=arm))

    def test_an_ablation_that_needs_no_second_pass(self):
        """Without the GSD operator the restored look of an IRRG pair is the recorded image with a season shift."""
        teacher = LookTeacher(resolve(meta('vh2pd_irrg'), 'decay_nir_no_gsd'))
        teacher.delta, model = 2., Pointwise()
        x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(1))
        z = model(x)[1]
        model.seen.clear()
        shifted = z.clone()
        shifted[:, 3] += 2
        out = teacher.fuse(z, x, model, classify).softmax(1)
        self.assertEqual(model.seen, [])
        self.assertTrue(torch.allclose(out, (z.softmax(1) + shifted.softmax(1)) / 2, atol=1e-5))

    def test_the_code_that_a_run_hashes_is_untouched(self):
        """A run that was cut off resumes only with the same restoration.py: new arms go to final_form.py."""
        text = (CODE / 'scripts' / 'restoration.py').read_text(encoding='utf-8')
        self.assertNotIn('decay_nir_no', text)
        self.assertNotIn('final_form', text)

    def test_only_the_new_runs_unless_asked(self):
        def listed(*arguments, only=''):
            out = io.StringIO()
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out), \
                    unittest.mock.patch.dict(os.environ, V3_ONLY=only), \
                    unittest.mock.patch.object(sys, 'argv', ['queue_v3.py', '--list', '--runs', tmp, *arguments]):
                queue_v3.main()
            return [line.split()[1:] for line in out.getvalue().splitlines() if not line.startswith('(')]
        jobs = [[block, name] for block, name, _ in queue_v3.build()]
        self.assertEqual(listed(), [['core', 'source/loveda_r2u'], ['core', 'source/pd2vh_irrg']] + [j for j in jobs if j[0] in (queue_v3.PAPER, queue_v3.FIGURES, queue_v3.EXTRA)])
        self.assertEqual(listed('--only', '.'), jobs)
        added = [j for j in jobs if j[0] == queue_v3.EXTRA]  # `needed`: the first 19 of the last 37, and the models they read
        images = [[queue_v3.FIGURES, f'figures/{b}'] for b in ('vh2pd_rgb', 'vh2pd_irrg', 'pd2vh_irrg', 'love2pd', 'love2vh', 'pdrgb2vh')]
        self.assertEqual(listed(only='figures'), images)
        needed = [['core', 'source/loveda_r2u'], ['core', 'source/pd2vh_irrg'], [queue_v3.PAPER, 'source/pdrgb2vh']] + images + added[15:34]
        self.assertEqual([len(runs) for runs in queue_v3.last_runs()], [19, 18])
        self.assertEqual(listed(only='needed'), needed)
        self.assertEqual(listed('--only', 'needed'), needed)
        self.assertEqual({j[1] for j in listed(only='love2vh/dtst/(host|picst)/seed1')},
                         {'love2vh/dtst/host/seed1', 'love2vh/dtst/picst/seed1'})

    def test_rules_can_be_decided_by_the_queue(self):
        names = {name for _, name, _ in queue_v3.build()}
        for b, operators in collect_v3.OPERATORS.items():
            p = plan(meta(b))
            acts = [o for o, x in zip(('gsd', 'bands', 'season'), (p['scale'] != 1, p['planes'] != p['bands'], p['season'])) if x]
            self.assertEqual(list(operators), acts)
            for arm in ('host', 'picst', 'tta', *operators):
                self.assertIn(f'{b}/dtst/{arm}/seed1', names)
        for b in queue_v3.DIFFERENT:
            for h in queue_v3.HOSTS:
                for seed in (1, 2, 3):
                    self.assertTrue({f'{b}/{h}/host/seed{seed}', f'{b}/{h}/picst/seed{seed}'} <= names)


class QueueWork(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / 'data').mkdir()
        (root / 'source_40000.pth').touch()
        self.queue = queue_v3.Queue(root / 'data', root / 'runs_v3', root / 'runs_v2', root / 'probes_v2')
        self.wait, queue_v3.MAX_WAIT = queue_v3.MAX_WAIT, 0
        self.addCleanup(setattr, queue_v3, 'MAX_WAIT', self.wait)

    def test_one_worker_per_job_and_takeover(self):
        first, second = (queue_v3.Claim(self.queue, 'b/h/host/seed1') for _ in range(2))
        self.assertTrue(first.take())
        self.assertFalse(second.take())
        first.stop.set()  # the worker dies without releasing its claim
        old = time.time() - queue_v3.STALE - 60
        os.utime(first.path / 'beat', (old, old))
        self.assertTrue(second.take())
        second.release()
        self.assertFalse(second.path.exists())

    def test_a_run_that_an_older_queue_is_training_is_left_alone(self):
        name = 'vh2pd_rgb/s3t/host/seed1'
        log = self.queue.runs / name / 'warm' / 'training_history.jsonl'
        self.assertFalse(self.queue.elsewhere(name))
        log.parent.mkdir(parents=True)
        log.touch()
        jobs, started = [('1', name, 'vh2pd')], []
        self.queue.command = lambda n: started.append(n) or [sys.executable, '-c', '']
        queue_v3.work(self.queue, jobs, lambda: None)
        self.assertEqual(started, [])
        old = time.time() - queue_v3.STALE - 60
        for path in (log, log.parent):
            os.utime(path, (old, old))
        queue_v3.work(self.queue, jobs, lambda: None)
        self.assertEqual(started, [name])

    def test_order_failure_and_resume(self):
        jobs = [('1', 'vh2pd_rgb/dtst/host/seed1', 'vh2pd'), ('1', 'pd2vh_irrg/dtst/host/seed1', 'pd2vh_irrg'),
                ('1', 'vh2pd_rgb/dtst/tta/seed1', 'vh2pd'), ('2', 'source/pd2vh_irrg', None)]
        log = self.queue.runs / 'order.txt'

        def command(name):
            script = f"import json, pathlib, sys\nopen(r'{log}', 'a').write({name!r} + '\\n')\n"
            if name.startswith('source/'):
                folder = self.queue.sources / 'pd2vh_irrg' / 'source'
                script += (f"p = pathlib.Path(r'{folder}'); p.mkdir(parents=True); (p / 'last.pth').touch()\n"
                           "(p / 'source_training_report.json').write_text(json.dumps({'completed': True}))\n")
            elif '/tta/' in name:
                script += 'sys.exit(1)\n'
            else:
                script += (f"p = pathlib.Path(r'{self.queue.runs / name}'); p.mkdir(parents=True)\n"
                           "(p / 'RUN_STATE.json').write_text(json.dumps({'status': 'finished'}))\n")
            return [sys.executable, '-c', script]
        self.queue.command = command
        refreshed = []
        failed = queue_v3.work(self.queue, jobs, lambda: refreshed.append(1))
        self.assertEqual(failed, {'vh2pd_rgb/dtst/tta/seed1'})
        self.assertEqual(log.read_text().split(), ['vh2pd_rgb/dtst/host/seed1', 'vh2pd_rgb/dtst/tta/seed1', 'source/pd2vh_irrg',
                                                   'pd2vh_irrg/dtst/host/seed1'])  # opened by its source model
        self.assertEqual(len(refreshed), 4)
        self.assertEqual([p.name for p in self.queue.claims.iterdir()], [])

    def test_commands_point_to_existing_scripts(self):
        for _, name, _ in queue_v3.build():
            command = self.queue.command(name)
            self.assertTrue(Path(command[2]).is_file(), command[2])
            self.assertNotIn('GATE', command)


class Figures(unittest.TestCase):
    def test_images_wait_for_the_runs_they_show(self):
        planned = {n for _, n, _ in queue_v3.selected('needed')} | {n for b, n, _ in queue_v3.build() if b in (queue_v3.PAPER, queue_v3.EXTRA)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = queue_v3.Queue(root / 'data', root / 'runs_v3', root / 'runs_v2', root / 'probes_v2')
            for b in final_form.SHOWN:
                folders = list(final_form.shown_runs(b, queue.runs, 1).values())
                self.assertTrue({f.relative_to(queue.runs).as_posix() for f in folders} <= planned | {f'{b}/dtst/host/seed1', f'{b}/dtst/decay_from_1/seed1'})
                for folder in folders:
                    self.assertFalse(queue.ready(f'figures/{b}'))
                    (folder / 'warm').mkdir(parents=True)
                    (folder / 'RESULT.json').write_text(json.dumps(dict(endpoint=dict(dev_score=50.))))
                    (folder / 'warm' / 'last.pth').touch()
                self.assertTrue(queue.ready(f'figures/{b}'))
            self.assertTrue(queue.ready('vh2pd_rgb/dtst/host/seed1'))
            drawn = queue.runs / 'figures/vh2pd_rgb'  # a better seed that finishes later is drawn instead; a worse one is not
            drawn.mkdir(parents=True)
            (drawn / 'figures.json').write_text(json.dumps(dict(runs=final_form.shown_models('vh2pd_rgb', queue.runs))))
            for seed, dev, status in ((2, 40., 'finished'), (3, 60., 'open')):
                for folder in final_form.shown_runs('vh2pd_rgb', queue.runs, seed).values():
                    self.assertEqual(queue.status('figures/vh2pd_rgb'), 'finished')
                    (folder / 'warm').mkdir(parents=True)
                    (folder / 'warm' / 'last.pth').touch()
                    (folder / 'RESULT.json').write_text(json.dumps(dict(endpoint=dict(dev_score=dev))))
                self.assertEqual(queue.status('figures/vh2pd_rgb'), status)
            pair = {'host': 's3t/host/seed3', 'picst': 's3t/decay_nir/seed3'}
            self.assertEqual(final_form.shown_models('vh2pd_rgb', queue.runs), pair)
            (drawn / 'figures.json').write_text(json.dumps(dict(runs=pair)))
            self.assertEqual(queue.status('figures/vh2pd_rgb'), 'finished')
            other = queue.runs / 'vh2pd_rgb/dtst/decay_nir/seed2'  # another method has finished: draw it too
            (other / 'warm').mkdir(parents=True)
            (other / 'warm' / 'last.pth').touch()
            (other / 'RESULT.json').write_text(json.dumps(dict(endpoint=dict(dev_score=1.))))
            self.assertEqual(final_form.shown_models('vh2pd_rgb', queue.runs), dict(pair, dtst_picst='dtst/decay_nir/seed2'))
            self.assertEqual(queue.status('figures/vh2pd_rgb'), 'open')

    def test_regions_and_choice(self):
        paths = [Path(f'a_b_{x}_{y}.png') for x in (0, 512, 1024, 1300) for y in (0, 512)]
        self.assertEqual(export_figures.regions(paths), {('a_b', 0, 0): [0, 2, 1, 3]})  # x runs along a row
        rows = [dict(tile=str(i // 5), x=i, y=0, host=50., picst=50. + i, classes=4) for i in range(30)]
        chosen = export_figures.choose(rows + [dict(rows[-1], tile='z', picst=99., classes=1)], 4)
        self.assertEqual([(k, r['x']) for k, r in chosen], [('best', x) for x in (29, 28, 27, 24, 23, 22, 19, 18, 17, 14)] + [
            ('typical', x) for x in (15, 16, 13, 12, 11, 10)])  # at most three per tile
        for r in rows[:9]:  # tree gains most in regions 8, 7, ... of tiles 1 and 0, where the mean gains little; it loses in 0
            r['affected'] = dict(tree=[50., 49.5 + r['x']])
        rows[29]['affected'] = dict(tree=[0., 99.])  # already among the best
        chosen = export_figures.choose(rows, 4)
        self.assertEqual([r['x'] for k, r in chosen if k == 'tree'], [8, 7, 4, 3])
        self.assertEqual(len({r['x'] for _, r in chosen}), len(chosen), 'no region twice')
        self.assertEqual(export_figures.class_iou(np.array([[6, 2], [1, 3]]), 1), 50)

    def test_images_and_checkpoint(self):
        name, rng = 'pd2vh_irrg', np.random.default_rng(0)
        classes = CONFIG['isprs']['classes']
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench, chips, runs = root / 'data/benchmarks' / name, root / 'data/chips', root / 'runs_v3'
            (bench / 'manifests').mkdir(parents=True)
            chips.mkdir()
            rows = []
            for tile in ('1', '2', '3'):
                for x in (0, 512):
                    for y in (0, 512):
                        Image.fromarray(np.kron(rng.integers(0, 255, (8, 8, 3), np.uint8), np.ones((64, 64, 1), np.uint8))).save(chips / f'{tile}_{x}_{y}.png')
                        Image.fromarray(np.kron(rng.integers(0, 5, (8, 8), np.uint8), np.ones((64, 64), np.uint8))).save(chips / f'l_{tile}_{x}_{y}.png')
                        rows.append(f'chips/{tile}_{x}_{y}.png,chips/l_{tile}_{x}_{y}.png')
            (bench / 'manifests/target_eval.csv').write_text('image,label\n' + '\n'.join(rows) + '\n')
            (bench / 'metadata.json').write_text(json.dumps(dict(version='rs_bench_v2', benchmark=name, source_task=name, classes=classes, chip_root='../..')))
            for i, folder in enumerate([root / 'runs_v2' / name / 'source', *(f / 'warm' for f in final_form.shown_runs(name, runs, 1).values()), runs / name / 'prosfda/host/seed1/warm']):
                folder.mkdir(parents=True)
                torch.save(dict(num_classes=6, iteration=9000, feature_extractor=dict(w=torch.full((2,), i / 3)), classifier={}), folder / 'last.pth')

            def load(path, *_):
                model = Pointwise()
                model.weight.data += float(torch.load(path)['feature_extractor']['w'][0])
                return model, classify, 9000
            matrix = lambda path: chip_by_chip(load(path), bench)
            curve = [dict(iteration=i, dev_score=s, test_score=1.) for i, s in ((8000, 2.), (9000, 1.))]
            for folder in final_form.shown_runs(name, runs, 1).values():
                (folder / 'final').mkdir()
                (folder / 'final/looks.json').write_text(json.dumps(dict(splits=dict(target_eval=dict(recorded=dict(miou=matrix(folder / 'warm/last.pth')))))))
                (folder / 'RESULT.json').write_text(json.dumps(dict(curve=curve, endpoint=curve[-1])))
            (runs / name / 'prosfda/host/seed1/RESULT.json').write_text(json.dumps(dict(curve=curve, endpoint=curve[-1])))
            out = runs / 'figures' / name
            command = ['x', '--benchmark', name, '--output', str(out), '--data', str(root / 'data'), '--runs', str(runs), '--sources', str(root / 'runs_v2'), '--device', 'cpu']
            with unittest.mock.patch.object(export_figures, 'load_model', load), unittest.mock.patch.object(sys, 'argv', command):
                export_figures.main()
                record = json.loads((out / 'figures.json').read_text())
                self.assertEqual({k: v.get('reported_iteration') for k, v in record['models'].items()}, dict(source=None, host=8000, picst=8000, prosfda=8000))
                self.assertEqual(len(record['regions']), 3)
                for r in record['regions']:
                    self.assertEqual({p.name for p in (out / r['name']).iterdir()}, {'image.jpg', 'truth.png', 'source.png', 'host.png', 'picst.png', 'prosfda.png'})
                truth = np.array(Image.open(out / record['regions'][0]['name'] / 'truth.png'))
                self.assertEqual((truth.shape, truth.max() < 5), ((1024, 1024), True))
                r = record['regions'][0]  # the right chip of the lower row is the one at x + 512, y + 512
                np.testing.assert_array_equal(truth[512:, 512:], np.array(Image.open(chips / f"l_{r['tile']}_{r['x'] + 512}_{r['y'] + 512}.png")))
                drawn = np.array(Image.open(out / r['name'] / 'picst.png'))  # a model of single pixels gives the same map either way
                chip = ManifestDataset._tensor(Image.open(chips / f"{r['tile']}_{r['x'] + 512}_{r['y']}.png"))
                model = load(final_form.shown_runs(name, runs, 1)['picst'] / 'warm/last.pth')
                np.testing.assert_array_equal(drawn[:512, 512:], export_figures.predict(model, chip, (512, 512), 'cpu').numpy())
                half = torch.load(out / 'checkpoint.pth')
                self.assertEqual(half['feature_extractor']['w'].dtype, torch.float16)
                queue = queue_v3.Queue(root / 'data', runs, root / 'runs_v2', root / 'probes_v2')
                self.assertEqual(queue.status(f'figures/{name}'), 'finished')
                looks = final_form.shown_runs(name, runs, 1)['picst'] / 'final/looks.json'
                looks.write_text(json.dumps(dict(splits=dict(target_eval=dict(recorded=dict(miou=.99))))))
                with self.assertRaisesRegex(RuntimeError, 'at the end of its run'):  # not the model that the tables report
                    export_figures.main()
                for path in runs.glob('*/*/*/seed1/RESULT.json'):
                    path.unlink()  # they are too small for the tables
                collect_v3.collect(runs, root / 'data', root / 'probes_v2', root / 'results_v3')
                with zipfile.ZipFile(root / 'results_v3.zip') as z:
                    inside = set(z.namelist())
                self.assertTrue({'figures/metrics.csv', 'figures/curves.csv'} <= inside)
                self.assertTrue({f'figures/{name}/{f}' for f in ('figures.json', 'overview.jpg', 'checkpoint.pth', f"{r['name']}/picst.png")} <= inside)


def chip_by_chip(model, bench):
    """The test mIoU of a model, counted chip by chip without the code under test."""
    from scripts.diagnose_crots_remote import summarize_matrix
    m = np.zeros((6, 6), int)
    for line in (bench / 'manifests/target_eval.csv').read_text().split()[1:]:
        image, label = (Image.open(bench / '../..' / p) for p in line.split(','))
        with torch.no_grad():
            p = model[0](ManifestDataset._tensor(image)[None])[1].argmax(1)[0].numpy()
        np.add.at(m, (np.array(label).ravel(), p.ravel()), 1)
    return summarize_matrix(m)['miou']


class Tables(unittest.TestCase):
    def test_score_is_the_trainers_miou(self):
        from scripts.diagnose_crots_remote import summarize_matrix
        rng = np.random.default_rng(0)
        m = rng.integers(0, 50, (6, 6))
        names = CONFIG['isprs']['classes']
        self.assertAlmostEqual(float(collect_v3.score_of(m, names, None)), 100 * summarize_matrix(m)['miou'], places=6)
        m[2], m[:, 2] = 0, 0  # an absent class is skipped, as in the trainer
        self.assertAlmostEqual(float(collect_v3.score_of(m, names, None)), 100 * summarize_matrix(m)['miou'], places=6)
        self.assertAlmostEqual(float(collect_v3.score_of(m, names, ['building'])),
                               100 * summarize_matrix(m)['iou_by_class']['building'], places=6)

    def test_interval(self):
        rng = np.random.default_rng(0)
        tiles = {str(i): (np.eye(6, dtype=int) * 50 + rng.integers(0, 9, (6, 6))).tolist() for i in range(14)}
        better = {k: (np.array(v) + 40 * np.eye(6, dtype=int)).tolist() for k, v in tiles.items()}
        self.assertEqual(collect_v3.paired_interval(tiles, tiles, CONFIG['isprs']['classes'], None)[:3], (0, 0, 0))
        low, high, n, total = collect_v3.paired_interval(tiles, better, CONFIG['isprs']['classes'], None)
        self.assertTrue(0 < low < high and n == total == 14)

    def _suite(self, runs, score, only=None):
        """RESULT.json of every run in the queue with the score score(benchmark, host, arm, seed); a pair of scores: with and
        without clutter."""
        for block, name, _ in queue_v3.build():
            if name.split('/')[0] in ('source', 'looks', 'probe', 'figures') or (only and block not in only):
                continue
            benchmark, host, arm, seed = name.split('/')
            classes = meta(benchmark)['classes']
            point = lambda i, s: dict(iteration=i, dev_miou=s, dev_score=s, test_miou=s, test_miou5=s, test_score=s,
                                      test_iou=dict.fromkeys(classes, s))
            value, folder = score(benchmark, host, arm, int(seed[4:])), runs / name
            value, plain = value if isinstance(value, tuple) else (value, value)
            (folder / 'final').mkdir(parents=True)
            tiles = {str(t): (np.eye(len(classes), dtype=int) * int(10 * value) + 9 + t).tolist() for t in range(5)}
            (folder / 'final' / 'looks.json').write_text(json.dumps(dict(classes=classes, report_classes=None, splits=dict(
                target_dev=dict(recorded=dict(miou5=plain / 100)), target_eval=dict(recorded=dict(tiles=tiles), picst=dict(tiles={k: np.ones_like(v).tolist() for k, v in tiles.items()}))))))
            (folder / 'RUN_STATE.json').write_text(json.dumps(dict(status='finished')))
            (folder / 'RESULT.json').write_text(json.dumps(dict(
                benchmark=benchmark, host=host, arm=arm, seed=int(seed[4:]), classes=classes, report_classes=None,
                endpoint=point(9000, value), curve=[point(0, 40.), point(9000, value)])))

    GAIN = dict(host=0, picst=5, picst_v2=2, gsd=2, bands=1, season=2, gsd_bands=3, gsd_season=4, bands_season=3, tta=1, reversed=2,
                aligned=4, restored_only=4, source_reader=4, decay=4, decay_gsd_bands=3, decay_nir=4.2, decay_from_1=5.2, decay_from_1_no_gsd=3, decay_no_gsd=3, decay_tta=1,
                visible_kept=3, decay_nir_no_gsd=3, decay_nir_no_season=3, decay_nir_no_bands=3, decay_nir_inverse_gsd=3)

    def _collect(self, root, score, **options):
        self._suite(root / 'runs_v3', score, **options)
        out = collect_v3.collect(root / 'runs_v3', root / 'data', root / 'probes_v2', root / 'results_v3')
        text = (out / 'RESULTS_V3.md').read_text(encoding='utf-8')
        self.assertNotIn('nan', text)
        self.assertTrue((root / 'results_v3.zip').is_file())
        self.assertEqual([p.name for p in root.glob('.results_v3-*')], [])
        return out, {k: v[0] for k, v in json.loads((out / 'results.json').read_text())['rules'].items()}, text

    def test_verdicts_and_files(self):
        worth = lambda b, a: 3 if (b, a) in (('love2vh', 'decay_nir'), ('pdrgb2vh', 'decay_nir')) else self.GAIN.get(a, 4)
        cases = dict(good=lambda b, h, a, s: 50 + worth(b, a) + .1 * s,
                     late=lambda b, h, a, s: 50 + (worth(b, a) if s == 1 else 0),  # seeds 2 and 3 can change F4 and G2 only
                     flat=lambda b, h, a, s: 50 + .1 * s)
        for case, score in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                out, states, text = self._collect(Path(tmp), score)
                self.assertEqual({k[:2] for k in states}, {'K1', 'K2', 'K3', 'K4', 'U1', 'U2', 'L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L7', 'F1', 'F2', 'F3', 'F4', 'F5', 'G1', 'G2',
                                                                'R1', 'R2', 'R3', 'R4'})
                if case != 'flat':
                    self.assertEqual({k[:2] for k, v in states.items() if v != 'PASS'}, set() if case == 'good' else {'F4', 'G2'}, states)
                    self.assertIn('55.2 ± 0.1 (3)' if case == 'good' else '| VH→PD RGB, DT-ST, fixed weight | +5.0 |', text)
                else:
                    self.assertEqual({k[:3] for k, v in states.items() if v == 'FAIL'},
                                     {'K1 ', 'K2 ', 'K3 ', 'U1 ', 'U2 ', 'L1 ', 'L3 ', 'L4 ', 'L5 ', 'L6 ', 'F1 ', 'F2 ', 'F3 ', 'F4 ', 'F5 ', 'G1 ', 'G2 ', 'R1 ', 'R2a', 'R2b', 'R3 '}, states)
                root = Path(tmp)  # a second call replaces the first
                self.assertEqual(collect_v3.collect(root / 'runs_v3', root / 'data', root / 'probes_v2', root / 'results_v3'), out)

    def test_core_alone(self):
        gain = self.GAIN
        cases = dict(good=lambda b, h, a, s: 50 + gain[a],
                     one_host_only=lambda b, h, a, s: 50 + (gain[a] if h == 'dtst' else -.5 * (a == 'picst')),
                     only_large_gaps=lambda b, h, a, s: 50 + gain[a] * (3 if b == 'love2pd' else .1),
                     one_direction=lambda b, h, a, s: 50 + (6 if (b, a) == ('pd2vh_irrg', 'tta') else gain[a]),
                     simpler=lambda b, h, a, s: 50 + (6 if (b, a) == ('love2pd', 'aligned') else gain[a]),
                     clutter=lambda b, h, a, s: (50 + gain[a], 50 + (gain[a] if a != 'gsd_season' else 5)))
        failed = dict(good=set(), one_host_only={'K1 it works (test)'},
                      only_large_gaps={'K1 it works (test)', 'K2 more than an ensemble of views (test)'} |
                      {f'K3 the operator "{o}" is needed (dev)' for o in queue_v3.WITHOUT},
                      one_direction={'K2 more than an ensemble of views (test)'},   # a mean gain is not enough
                      simpler={'K4 aligned is not better than two looks (dev)'},    # nor is one benchmark of two
                      clutter={'K3 the operator "bands" is needed (dev)'})  # both readings of the dev split have to agree
        for case, score in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                _, states, text = self._collect(Path(tmp), score, only=[queue_v3.CORE])
                self.assertEqual(len(states), 8, 'the rules of the whole suite stay out of the core')
                self.assertEqual({k for k, v in states.items() if v != 'PASS'}, failed[case], case)
                self.assertTrue(all(v in ('PASS', 'FAIL') for v in states.values()), states)
                self.assertNotIn('S3T-SFDA', text)     # nothing has run in these rows and columns
                self.assertNotIn('LoveDA R→U', text)
                self.assertIn('| gsd_season (PIC-ST without bands) |', text)
                self.assertIn('Jobs of the core: 21 finished, 6 open.', text)

    def test_after_the_core(self):
        gain = self.GAIN
        cases = dict(good=lambda b, h, a, s: 50 + gain[a],
                     weak_source=lambda b, h, a, s: 50 + (-1 if (b, a) == ('pd2vh_irrg', 'source_reader') else gain[a]),
                     strong_host=lambda b, h, a, s: 50 + (-1 if (h, a) == ('stable_st', 'source_reader') else gain[a]),
                     clutter=lambda b, h, a, s: (50 + gain[a], 50 + (gain[a] if a != 'decay' else -1)))
        failed = dict(good='', weak_source='U1', strong_host='U1', clutter='U2')
        for case, score in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                _, states, text = self._collect(Path(tmp), score, only=[queue_v3.CORE, queue_v3.READER])
                self.assertEqual({k[:2]: v for k, v in states.items() if k[0] == 'U'},
                                 {u: 'FAIL' if u == failed[case] else 'PASS' for u in ('U1', 'U2')}, case)
                self.assertEqual(len(states), 10)
                self.assertIn('Jobs that follow the core: 5 finished.', text)
        with tempfile.TemporaryDirectory() as tmp:  # without the core there is nothing to compare with
            _, states, _ = self._collect(Path(tmp), cases['good'], only=[queue_v3.READER])
            self.assertEqual({v for k, v in states.items() if k[0] == 'U'}, {'open: 0 of 4 comparisons in', 'open: 0 of 2 comparisons in'})

    def test_settling_rules(self):
        gain = self.GAIN
        change = lambda hit, value: lambda b, h, a, s: 50 + (value if hit(b, h, a, s) else gain[a])
        cases = dict(
            none=change(lambda *_: False, 0),
            L1=change(lambda b, h, a, s: (b, h, a) == ('vh2pd_rgb', 'dtst', 'host'), 4.5),
            L2=change(lambda b, h, a, s: (b, a) == ('vh2pd_rgb', 'decay_nir'), 2.9),       # too much is lost on one benchmark
            L3=lambda b, h, a, s: 50 + ({'vh2pd_irrg': 1, 'pd2vh_irrg': 4.6}.get(b, 3) if a == 'decay_gsd_bands' else gain[a]),
            L4=lambda b, h, a, s: 50 + ({'love2pd': 9, 'vh2pd_rgb': 3.9}.get(b, 4) if a == 'decay_from_1' else gain[a]),
            L5=change(lambda b, h, a, s: (b, a) == ('vh2pd_irrg', 'decay_tta'), 4.1),
            L6=change(lambda b, h, a, s: (h, a) == ('stable_st', 'decay'), -1),
            L7=lambda b, h, a, s: 50 + (gain[a] - 5.5 * (b == 'love2pd' and a.startswith('decay'))))
        for case, score in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                _, states, text = self._collect(Path(tmp), score, only=[queue_v3.CORE, queue_v3.READER, queue_v3.SETTLE])
                rules = {k[:2]: v for k, v in states.items() if k[0] == 'L'}
                self.assertEqual(rules, {f'L{i}': 'FAIL' if case == f'L{i}' else 'PASS' for i in range(1, 8)}, case)
                self.assertEqual(len(states), 17, 'the rules of the whole suite stay out')
                self.assertIn('Jobs that settle the method: 12 finished.', text)
        with tempfile.TemporaryDirectory() as tmp:  # nothing to compare with
            _, states, _ = self._collect(Path(tmp), cases['none'], only=[queue_v3.SETTLE])
            self.assertTrue(all(v.startswith('open') for k, v in states.items() if k[:2] in ('L1', 'L2', 'L3', 'L5', 'L6', 'L7')), states)

    def test_rules_of_the_paper(self):
        full = lambda b, a: 4 if a == final_form.METHOD[b] else 5.2 if a == 'decay_from_1' else 0 if a in ('host', 'prosfda', 'stcgn') else 3
        change = lambda hit, value: lambda b, h, a, s: 50 + (value if hit(b, h, a, s) else full(b, a))
        cases = {'': change(lambda *_: False, 0),
                 'F1': change(lambda b, h, a, s: (b, a) == ('love2vh', 'host'), 4.5),
                 'F2 it carries over to S3T-SFDA': change(lambda b, h, a, s: (b, h, a) == ('vh2pd_irrg', 's3t', 'host'), 5.5),
                 'F3 the part "gsd"': change(lambda b, h, a, s: a == 'decay_nir_no_gsd' and b != 'pd2vh_irrg', 4.1),
                 'F3 it is more': change(lambda b, h, a, s: (b, a) == ('vh2pd_rgb', 'decay_tta'), 4.1),
                 'F4': change(lambda b, h, a, s: (b, a, s) == ('vh2pd_irrg', 'host', 3), 4.1),
                 'F5': change(lambda b, h, a, s: a == 'decay_from_1', 4.9)}
        blocks = [queue_v3.CORE, queue_v3.READER, queue_v3.SETTLE, queue_v3.PAPER]
        for case, score in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                _, states, text = self._collect(Path(tmp), score, only=blocks)
                rules = {k: v for k, v in states.items() if k[0] == 'F'}
                self.assertEqual(len(rules), 10)
                self.assertEqual({k for k, v in rules.items() if v != 'PASS'}, {k for k in rules if case and k.startswith(case)}, case)
                self.assertFalse([k for k in states if k[0] == 'R'], 'the rules of the whole suite stay out')
                self.assertIn('Jobs of the paper: 47 finished, 3 open.', text)
                self.assertIn('| without season | 53.0 (-1.0) | 53.0 (-1.0) | 53.0 (-1.0) |', text)

    def test_rules_of_the_added_runs(self):
        full = lambda b, a: 4 if a == final_form.METHOD[b] else 9 if a == 'decay_from_1' else 0 if a in ('host', 'prosfda', 'stcgn') else 3
        change = lambda hit, value: lambda b, h, a, s: 50 + (value if hit(b, h, a, s) else full(b, a))
        cases = {'': change(lambda *_: False, 0),
                 'G1': change(lambda b, h, a, s: (b, a) == ('vh2pd_irrg', 'decay_nir_inverse_gsd'), 4.1),
                 'G2': change(lambda b, h, a, s: (b, a, s) == ('love2vh', 'host', 3), 8.5)}
        blocks = [queue_v3.CORE, queue_v3.READER, queue_v3.SETTLE, queue_v3.PAPER, queue_v3.EXTRA]
        for case, score in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                _, states, text = self._collect(Path(tmp), score, only=blocks)
                self.assertEqual({k[:2]: v for k, v in states.items() if k[0] == 'G'},
                                 {g: 'FAIL' if g == case else 'PASS' for g in ('G1', 'G2')}, case)
                self.assertFalse([k for k in states if k[0] == 'R'], 'the rules of the whole suite stay out')
                self.assertIn('Jobs added after them: 52 finished.', text)
                self.assertIn('| DT-ST + PIC-ST, weight from 1 |', text)
                self.assertIn('| S3T-SFDA + PIC-ST, weight from 1 |', text)
                row = next(l for l in text.splitlines() if l.startswith('| without season |'))
                self.assertEqual(row.count('53.0 (-1.0)'), 4, 'the fourth pair is in the table of the parts')

    def test_reading_at_the_best_dev_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._suite(root, lambda b, h, a, s: 50, only=[queue_v3.CORE])
            path = root / 'vh2pd_rgb/dtst/host/seed1/RESULT.json'
            run = json.loads(path.read_text())
            run['curve'] = [dict(run['curve'][0], iteration=i, dev_score=d, test_score=t)
                            for i, d, t in ((0, 1, 30), (1000, 7, 41), (2000, 7, 45), (9000, 6, 50))]
            path.write_text(json.dumps(run))
            results = collect_v3.Results(root)
            end = results.runs['vh2pd_rgb', 'dtst', 'host', 1]['endpoint']
            self.assertEqual((end['test_score'], end['test_at_dev'], end['iteration_at_dev']), (50, 41, 1000))
            self.assertEqual(results.gain('vh2pd_rgb', 'dtst', key='test_at_dev'), 50 - 41)
            collect_v3.write_csv(results, root)
            rows = {name: list(csv.DictReader((root / f'{name}.csv').open())) for name in ('metrics', 'curves')}
            mine = {name: [r for r in lines if (r['benchmark'], r['host'], r['arm']) == ('vh2pd_rgb', 'dtst', 'host')] for name, lines in rows.items()}
            self.assertEqual([(r['reading'], r['iteration'], r['test_score']) for r in mine['metrics']], [('best_dev', '1000', '41'), ('last', '9000', '50')])
            self.assertEqual([r['test_score'] for r in mine['curves']], ['30', '41', '45', '50'])
            self.assertEqual(len(rows['metrics']), 2 * len(results.runs))

    def test_fused_looks_at_test_time_are_a_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._suite(root, lambda b, h, a, s: 50 + self.GAIN[a], only=[queue_v3.CORE, queue_v3.READER])
            path = root / 'pd2vh_irrg/dtst/host/seed1/final/looks.json'
            looks = json.loads(path.read_text())
            looks['splits']['target_eval']['picst']['tiles'] = {'0': (np.eye(6, dtype=int) * 10 ** 6).tolist()}
            path.write_text(json.dumps(looks))
            states = {k[:2]: v for k, (v, _) in collect_v3.verdicts(collect_v3.Results(root)).items()}
            self.assertEqual((states['U1'], states['U2']), ('FAIL', 'FAIL'))

    def test_empty_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = collect_v3.collect(root / 'runs_v3', root / 'data', root / 'probes_v2', root / 'results_v3')
            self.assertTrue(all(v[0].startswith('open') for v in json.loads((out / 'results.json').read_text())['rules'].values()))


if __name__ == '__main__':
    unittest.main()
