"""Turn the finished runs of the v3 suite into the paper's tables and the verdict of the pre-registered rules.

  python code/scripts/collect_v3.py      (the queue calls it after every job)

Writes results_v3/RESULTS_V3.md, results_v3/results.json, the curves and logs behind them, and results_v3.zip (small: no
checkpoints, no images). The rules and their thresholds are those of docs/EXPERIMENTS_V3.md, fixed before the first run.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import uuid
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from scripts.final_form import (CONFIRM, FOURTH, FOURTH_PARTS, INVERSE_GSD, ISPRS, LARGE_GAP, METHOD, PARTS, WEIGHT_FROM_1,  # noqa: E402
                                WEIGHT_FROM_1_NO_GSD)
from scripts.queue_v3 import (CANDIDATES, CORE, DIFFERENT, ENSEMBLE, EXTRA, HOSTS, NO_SEASON, PAPER, READER, RIVALS,  # noqa: E402
                              SETTLE, VARIANTS, WITHOUT, build)

BENCHMARKS = (*DIFFERENT, 'loveda_r2u')
TITLE = dict(vh2pd_rgb='VH→PD RGB', vh2pd_irrg='VH→PD IRRG', pd2vh_irrg='PD→VH IRRG', pdrgb2vh='PD RGB→VH',
             love2pd='LoveDA→PD', love2vh='LoveDA→VH', loveda_r2u='LoveDA R→U', dtst='DT-ST', s3t='S3T-SFDA',
             stable_st='Stable-ST', prosfda='ProSFDA', stcgn='St-CGN', snd='SND')
ARM_ROWS = ('host', 'picst', 'gsd', 'bands', 'season', 'gsd_bands', 'gsd_season', 'bands_season', 'restored_only', 'aligned',
            'source_reader', 'decay', *VARIANTS, 'season_both', 'season_native', 'visible_kept', 'tta', 'reversed', 'picst_v2')
ARM_TITLE = {arm: f'{arm} (PIC-ST without {o})' for o, (arm, _) in WITHOUT.items()} | \
    {'decay_nir': 'decay_nir (only a missing NIR band is rebuilt)', NO_SEASON: f'{NO_SEASON} (decay without season)',
     'decay_from_1': 'decay_from_1 (weight 1 → 0)', 'decay_tta': 'decay_tta (fading generic views)'}
OPERATORS = dict(vh2pd_rgb=('gsd', 'bands', 'season'), vh2pd_irrg=('gsd', 'bands', 'season'),
                 pd2vh_irrg=('gsd', 'bands', 'season'), love2pd=('gsd', 'season'), love2vh=('gsd', 'bands'))
RULES = dict(works_mean=2.0, works_isprs=1.0, works_min=-1.0, works_positive=15, core_positive=5, knowledge_gain=1.0,
             knowledge_of=4, operator_effect=0.5, use_margin=-0.5)
DEV = ('dev_score', 'dev_no_clutter')  # one of the three Potsdam dev tiles holds most of their clutter: rules read both
EMPTY = ('·', '= host', 'same', '0')   # cells that do not show a finished run


def score_of(matrix, classes, report):
    """The reported score (%) of confusion matrices (..., C, C): mIoU over the classes present, or over `report`."""
    m = np.asarray(matrix, dtype=float)
    inter = np.diagonal(m, axis1=-2, axis2=-1)
    union = m.sum(-1) + m.sum(-2) - inter
    iou = np.divide(inter, union, out=np.full_like(inter, np.nan), where=union > 0)
    if report:
        iou = iou[..., [classes.index(c) for c in report]]
    return 100 * np.nanmean(iou, axis=-1)


def paired_interval(a, b, classes, report, draws=2000):
    """95% interval of score(b) - score(a) when the test tiles are resampled, and the number of tiles that improve."""
    tiles = sorted(set(a) & set(b))
    A, B = (np.array([x[t] for t in tiles], dtype=float) for x in (a, b))
    weights = np.random.default_rng(0).multinomial(len(tiles), np.full(len(tiles), 1 / len(tiles)), size=draws)
    total = lambda M: np.tensordot(weights, M, axes=1)
    gain = score_of(total(B), classes, report) - score_of(total(A), classes, report)
    better = int((score_of(B, classes, report) > score_of(A, classes, report)).sum())
    return float(np.quantile(gain, .025)), float(np.quantile(gain, .975)), better, len(tiles)


class Results:
    def __init__(self, runs):
        self.runs = {}
        for path in sorted(runs.glob('*/*/*/seed*/RESULT.json')):
            r = json.loads(path.read_text(encoding='utf-8'))
            r['folder'] = path.parent
            r['endpoint']['dev_no_clutter'] = r['endpoint']['dev_score']
            if 'clutter' in r['classes']:
                dev = json.loads((path.parent / 'final' / 'looks.json').read_text(encoding='utf-8'))['splits']['target_dev']
                r['endpoint']['dev_no_clutter'] = 100 * dev['recorded']['miou5']
            best = max(r['curve'], key=lambda p: p['dev_score'])  # the second reading: the first of the checkpoints best on dev
            r['endpoint'].update(test_at_dev=best['test_score'], iteration_at_dev=best['iteration'])
            self.runs[r['benchmark'], r['host'], r['arm'], r['seed']] = r
        self.looks = {p.parent.name: json.loads(p.read_text(encoding='utf-8')) for p in sorted(runs.glob('looks/*/looks.json'))}

    def scores(self, benchmark, host, arm='host', key='test_score'):
        return {s: r['endpoint'][key] for (b, h, a, s), r in sorted(self.runs.items(), key=lambda kv: kv[0][3])
                if (b, h, a) == (benchmark, host, arm) and r['endpoint'].get(key) is not None}

    def gain(self, benchmark, host, arm='picst', base='host', key='test_score', seeds=(1, 2, 3)):
        """Mean difference over the seeds that both have; None while there is none."""
        a, b = self.scores(benchmark, host, base, key), self.scores(benchmark, host, arm, key)
        both = sorted(set(a) & set(b) & set(seeds))
        return float(np.mean([b[s] - a[s] for s in both])) if both else None

    def fused_host(self, benchmark):
        """Test score of the final DT-ST model when both looks are fused at test time, without any PIC-ST training."""
        r = self.runs.get((benchmark, 'dtst', 'host', 1))
        looks = json.loads((r['folder'] / 'final' / 'looks.json').read_text(encoding='utf-8')) if r else {}
        t = looks.get('splits', {}).get('target_eval', {}).get('picst')
        return None if t is None else float(score_of(sum(np.array(m) for m in t['tiles'].values()), looks['classes'],
                                                     looks['report_classes']))

    def source_only(self, benchmark):
        for (b, h, a, s), r in self.runs.items():
            if b == benchmark and h in HOSTS and a == 'host' and r['curve'][0]['iteration'] == 0:
                return r['curve'][0]['test_score']
        looks = self.looks.get(benchmark)
        if looks:
            t = looks['splits']['target_eval']['recorded']['tiles']
            return float(score_of(sum(np.array(m) for m in t.values()), looks['classes'], looks['report_classes']))


def cell(values):
    values = list(values.values()) if isinstance(values, dict) else values
    if not values:
        return '·'
    return f'{np.mean(values):.1f}' + (f' ± {np.std(values, ddof=1):.1f} ({len(values)})' if len(values) > 1 else '')


def signed(value):
    return '·' if value is None else f'{value:+.1f}'


def table(head, rows):
    return ['| ' + ' | '.join(head) + ' |', '|---|' + '---:|' * (len(head) - 1)] + \
        ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows] + ['']


def compact(head, rows):
    """table() without the rows and columns in which nothing has finished yet."""
    rows = [r for r in rows if any(str(c) not in EMPTY for c in r[1:])]
    keep = [i for i in range(len(head)) if i == 0 or any(str(r[i]) not in EMPTY for r in rows)]
    return table([head[i] for i in keep], [[r[i] for i in keep] for r in rows]) if rows else ['·', '']


def main_effects(results, key='test_score', host='dtst'):
    """2^k design per benchmark: {benchmark: {operator: mean over the other operators of (with it - without it)}}."""
    out = {}
    for b, operators in OPERATORS.items():
        value = {}
        for on in product((0, 1), repeat=len(operators)):
            used = [o for o, x in zip(operators, on) if x]
            arm = 'host' if not used else 'picst' if len(used) == len(operators) else '_'.join(used)
            value[on] = results.scores(b, host, arm, key).get(1)
        if None in value.values():
            continue
        out[b] = {o: float(np.mean([value[on] - value[on[:i] + (0,) + on[i + 1:]] for on in value if on[i]]))
                  for i, o in enumerate(operators)}
    return out


def verdicts(results):
    """The rules of docs/EXPERIMENTS_V3.md: {rule: (state, evidence)}. K1-K4 belong to the core, U1-U2 to the runs after it, L1-L7
    to those that settle the method, F1-F5 to those of the paper, G1-G2 to those added after them and R1-R4 to the whole suite; all but the first are left out until one of their runs has
    finished. Claims read the test split, decisions about the method the dev split, with and without the clutter class (evidence: first / second number)."""
    R, out = RULES, {}

    def rule(name, have, need, passes, evidence):
        out[name] = (('PASS' if passes else 'FAIL') if have >= need else f'open: {have} of {need} comparisons in',
                     evidence if have else '·')

    def works(name, cells, positive):
        gains = {c: g for c in cells if (g := results.gain(*c, seeds=(1,))) is not None}
        values = list(gains.values()) or [float('nan')]
        isprs = [g for (b, h), g in gains.items() if not b.startswith('love')] or [float('nan')]
        better = sum(g > 0 for g in gains.values())
        rule(name, len(gains), len(cells), np.mean(values) >= R['works_mean'] and np.mean(isprs) >= R['works_isprs'] and
             better >= positive and min(values) >= R['works_min'],
             f'mean gain {np.mean(values):+.2f} (ISPRS benchmarks {np.mean(isprs):+.2f}), positive in {better} of '
             f'{len(gains)} cells, smallest {min(values):+.2f}')

    def dev_gain(b, arm):
        gains = [results.gain(b, 'dtst', 'picst', arm, key) for key in DEV]
        return None if None in gains else gains

    both = lambda values: ' / '.join(f'{v:+.2f}' for v in values)
    lowest = lambda have: min(np.mean(list(have.values()), axis=0)) if have else float('nan')  # the less favourable reading

    core = {name for block, name, _ in build() if block == CORE}
    works('K1 it works (test)', [tuple(n.split('/')[:2]) for n in sorted(core) if '/picst/' in n], R['core_positive'])
    views = {b: g for b in ENSEMBLE if (g := results.gain(b, 'dtst', 'picst', 'tta')) is not None}
    rule('K2 more than an ensemble of views (test)', len(views), len(ENSEMBLE),
         bool(views) and np.mean(list(views.values())) >= R['knowledge_gain'] and min(views.values()) > 0,
         'PIC-ST - TTA: ' + ', '.join(f'{TITLE[b]} {g:+.2f}' for b, g in views.items()))
    for operator, (arm, where) in WITHOUT.items():
        have = {b: g for b in where if (g := dev_gain(b, arm)) is not None}
        rule(f'K3 the operator "{operator}" is needed (dev)', len(have), len(where), lowest(have) >= R['operator_effect'],
             'PIC-ST - PIC-ST without it: ' + ', '.join(f'{TITLE[b]} {both(g)}' for b, g in have.items()))
    for arm, where in RIVALS.items():
        have = {b: g for b in where if (g := dev_gain(b, arm)) is not None}
        rule(f'K4 {arm} is not better than two looks (dev)', len(have), len(where),
             bool(have) and min(map(min, have.values())) >= R['use_margin'],
             f'PIC-ST - {arm}: ' + ', '.join(f'{TITLE[b]} {both(g)}' for b, g in have.items()))
    finished = {'/'.join((*k[:3], f'seed{k[3]}')) for k in results.runs}
    after, settling, paper, extra = ({name for block, name, _ in build() if block == part} for part in (READER, SETTLE, PAPER, EXTRA))
    rest = {name for block, name, _ in build()} - core - after - settling - paper - extra

    def against_host(b, h, arm):
        """(passes the bar of U1 and U2?, evidence) with seed 1; None while a run is missing."""
        gains = [results.gain(b, h, arm, key=key, seeds=(1,)) for key in ('test_score', *DEV)]
        fused = results.fused_host(b) if h == 'dtst' else None  # the core fuses looks at test time for DT-ST only
        if None in gains or (h == 'dtst' and fused is None):
            return None
        over = None if fused is None else results.scores(b, h, arm)[1] - fused
        return (min(gains) > 0 and (over is None or over > 0),
                f'{TITLE[b]}, {TITLE[h]}: test {gains[0]:+.2f}, dev {both(gains[1:])}' +
                ('' if over is None else f', over fused looks {over:+.2f}'))

    if finished & after:
        for i, (arm, cells) in enumerate(CANDIDATES.items(), 1):
            have = [x for c in cells if (x := against_host(*c, arm))]
            rule(f'U{i} {arm} is a better use of the restored look (test and dev)', len(have), len(cells),
                 all(ok for ok, _ in have), f'{arm} - host: ' + '; '.join(text for _, text in have))
    if finished & settling:
        def beats_host(name, cells):
            have = [x for c in cells if (x := against_host(*c, 'decay'))]
            rule(name, len(have), len(cells), all(ok for ok, _ in have), 'decay - host: ' + '; '.join(text for _, text in have))

        def compared(arm):
            """{benchmark: [test, dev, dev without clutter]} of arm - decay, where both have finished."""
            return {b: g for b in VARIANTS[arm]
                    if None not in (g := [results.gain(b, 'dtst', arm, 'decay', k, (1,)) for k in ('test_score', *DEV)])}

        def variant(name, arm, passes):
            have = compared(arm)
            mean = np.mean(list(have.values()), axis=0) if have else np.zeros(3)
            rule(name, len(have), len(VARIANTS[arm]), bool(have) and passes(mean, np.array(list(have.values()))),
                 f'{arm} - decay: ' + '; '.join(f'{TITLE[b]} test {g[0]:+.2f}, dev {both(g[1:])}' for b, g in have.items()))

        beats_host('L1 decay holds without a NIR band (test and dev)', [('vh2pd_rgb', 'dtst')])
        variant('L2 rebuilding only a missing NIR band is as good (test and dev)', 'decay_nir',
                lambda mean, each: min(mean) >= 0 and each[:, 0].min() >= R['works_min'])
        variant('L3 season is needed (dev)', NO_SEASON,
                lambda mean, each: max(mean[1:]) <= -R['operator_effect'] and each[:, 1:].max() <= -R['use_margin'])
        variant('L4 a weight from 1 is better than from 1/2 (test and dev)', 'decay_from_1',
                lambda mean, each: min(mean) >= R['operator_effect'] and each.min() > 0)
        variant('L5 decay is more than fading generic views (test)', 'decay_tta',
                lambda mean, each: mean[0] <= -R['knowledge_gain'] and each[:, 0].max() < 0)
        beats_host('L6 it carries over to Stable-ST (test and dev)', [('vh2pd_rgb', 'stable_st')])
        g = results.gain('love2pd', 'dtst', 'decay', seeds=(1,))
        rule('L7 it does no harm across a large gap (test)', int(g is not None), 1, g is not None and g >= R['works_min'],
             '·' if g is None else f'decay - host: {TITLE["love2pd"]} {g:+.2f}')
    if finished & paper:
        def gains(pairs):  # {(benchmark, host, seed): test gain of the method}
            return {(b, h, s): g for b, h, s in pairs if (g := results.gain(b, h, METHOD[b], seeds=(s,))) is not None}

        def shown(have, name):
            return ', '.join(f'{name(*c)} {g:+.2f}' for c, g in have.items())

        have = gains([(b, 'dtst', 1) for b in CONFIRM])
        rule('F1 it works on data that no decision has read (test)', len(have), len(CONFIRM),
             bool(have) and min(have.values()) > 0 and np.mean(list(have.values())) >= R['knowledge_gain'],
             'method - host: ' + shown(have, lambda b, h, s: TITLE[b]))
        for host in HOSTS[1:]:
            have = gains([(b, host, 1) for b in ISPRS])
            rule(f'F2 it carries over to {TITLE[host]} (test)', len(have), len(ISPRS), bool(have) and
                 np.mean(list(have.values())) >= R['knowledge_gain'] and min(have.values()) >= R['works_min'],
                 'method - host: ' + shown(have, lambda b, h, s: TITLE[b]))
        for part, arms in PARTS.items():
            have = {b: g for b, arm in arms.items() if (g := results.gain(b, 'dtst', METHOD[b], arm, seeds=(1,))) is not None}
            passes = bool(have) and (min(have.values()) > 0 and np.mean(list(have.values())) >= R['knowledge_gain']
                                     if part == 'acquisition' else np.mean(list(have.values())) >= R['operator_effect'] and
                                     sum(g > 0 for g in have.values()) >= len(arms) - 1)
            rule('F3 it is more than fading generic views (test)' if part == 'acquisition' else f'F3 the part "{part}" carries gain (test)',
                 len(have), len(arms), passes, 'method - method without it: ' + ', '.join(f'{TITLE[b]} {g:+.2f}' for b, g in have.items()))
        have = gains(product(ISPRS, ('dtst',), (1, 2, 3)))
        rule('F4 it gains with every seed (test)', len(have), 3 * len(ISPRS), bool(have) and min(have.values()) > 0,
             'method - host: ' + shown(have, lambda b, h, s: f'{TITLE[b]} seed {s}'))
        more = [results.gain('love2vh', 'dtst', 'decay_from_1', 'decay', k, (1,)) for k in ('test_score', 'dev_score')]
        known = None not in more
        rule('F5 across a large GSD gap a weight from 1 is better (test and dev)', int(known), 1,
             known and more[0] >= R['knowledge_gain'] and more[1] > 0,
             f'decay_from_1 - decay: {TITLE["love2vh"]} test {more[0]:+.2f}, dev {more[1]:+.2f}' if known else '·')
    if finished & extra:
        have = {b: g for b in ISPRS if (g := results.gain(b, 'dtst', METHOD[b], INVERSE_GSD, seeds=(1,))) is not None}
        rule('G1 the right GSD factor beats the inverse one (test)', len(have), len(ISPRS),
             bool(have) and min(have.values()) > 0 and np.mean(list(have.values())) >= R['knowledge_gain'],
             'method - inverse factor: ' + ', '.join(f'{TITLE[b]} {g:+.2f}' for b, g in have.items()))
        have = {(b, s): g for b in LARGE_GAP for s in (1, 2, 3)
                if (g := results.gain(b, 'dtst', WEIGHT_FROM_1, seeds=(s,))) is not None}
        rule('G2 across a large GSD gap the weight from 1 gains with every seed (test)', len(have), 3 * len(LARGE_GAP),
             bool(have) and min(have.values()) >= R['knowledge_gain'],
             'weight from 1 - host: ' + ', '.join(f'{TITLE[b]} seed {s} {g:+.2f}' for (b, s), g in have.items()))
    if not finished & rest:
        return out

    works('R1 it works (test)', list(product(DIFFERENT, HOSTS)), R['works_positive'])
    tta = {b: g for b in OPERATORS if (g := results.gain(b, 'dtst', 'picst', 'tta')) is not None}
    rule('R2a more than an ensemble of views (test)', len(tta), len(OPERATORS),
         sum(g >= R['knowledge_gain'] for g in tta.values()) >= R['knowledge_of'],
         'PIC-ST - TTA: ' + ', '.join(f'{TITLE[b]} {g:+.2f}' for b, g in tta.items()))
    back = {b: g for b in OPERATORS if (g := results.gain(b, 'dtst', 'picst', 'reversed')) is not None}
    rule('R2b the right metadata beat the wrong ones (test)', len(back), 3, bool(back) and min(back.values()) >= R['knowledge_gain'],
         'PIC-ST - reversed: ' + ', '.join(f'{TITLE[b]} {g:+.2f}' for b, g in back.items()))

    effects = [main_effects(results, key) for key in DEV]
    for title, operator, where in (('GSD operator', 'gsd', list(OPERATORS)), ('rebuilt NIR band', 'bands', ['vh2pd_rgb']),
                                   ('nearest-band rule', 'bands', ['vh2pd_irrg', 'pd2vh_irrg', 'love2vh']),
                                   ('season operator', 'season', [b for b, o in OPERATORS.items() if 'season' in o])):
        have = {b: [e[b][operator] for e in effects] for b in where if all(b in e for e in effects)}
        rule(f'R3 the {title} is needed (dev)', len(have), len(where), lowest(have) >= R['operator_effect'],
             'main effect: ' + ', '.join(f'{TITLE[b]} {both(e)}' for b, e in have.items()))

    for arm in ('restored_only', 'aligned', 'source_reader', 'season_both', 'season_native'):
        wanted = [n for _, n, _ in build() if n.split('/')[1:] == ['dtst', arm, 'seed1']]
        have = {b: g for b in OPERATORS if (g := dev_gain(b, arm)) is not None}
        rule(f'R4 {arm} is not better than two looks (dev)', len(have), len(wanted), lowest(have) >= R['use_margin'],
             f'PIC-ST - {arm}: ' + ', '.join(f'{TITLE[b]} {both(g)}' for b, g in have.items()))
    return out


def report(results, status):
    lines = ['# Results of the v3 suite', '',
             'Test score (%) of the last model after 9000 updates: mIoU over all classes; for LoveDA→PD and LoveDA→VH the '
             'mean IoU of the shared classes building, road and forest. Mean ± standard deviation (number of seeds) once a '
             'cell has more than one seed. "·" = not finished yet; rows and columns without any finished run are left out.', '',
             '## Rules fixed before the first run', '']
    lines += table(['Rule', 'State', 'Evidence so far'], [(k, s, e) for k, (s, e) in verdicts(results).items()])
    head = ['Method'] + [TITLE[b] for b in BENCHMARKS]

    lines += ['## 1. Main table', '', 'PIC-ST is the form of section 7 of the document; its earlier forms are in the second table.', '']
    source = ['Source model'] + [signed(v).lstrip('+') for v in (results.source_only(b) for b in BENCHMARKS)]

    def main_rows(key):
        rows = [source] + [[TITLE[h]] + [cell(results.scores(b, h, key=key)) for b in BENCHMARKS] for h in ('snd', 'prosfda', 'stcgn')]
        for h in HOSTS:
            rows += [[TITLE[h]] + [cell(results.scores(b, h, key=key)) for b in BENCHMARKS],
                     [f'{TITLE[h]} + PIC-ST'] + [cell(results.scores(b, h, METHOD[b], key)) if b in DIFFERENT else '= host' for b in BENCHMARKS],
                     ['gain, same seeds'] + [signed(results.gain(b, h, METHOD[b], key=key)) if b in DIFFERENT else '0' for b in BENCHMARKS],
                     [f'{TITLE[h]} + PIC-ST, weight from 1'] + [cell(results.scores(b, h, WEIGHT_FROM_1, key)) if b in LARGE_GAP else '·' for b in BENCHMARKS],
                     ['gain, same seeds'] + [signed(results.gain(b, h, WEIGHT_FROM_1, key=key)) if b in LARGE_GAP else '·' for b in BENCHMARKS]]
        return rows

    lines += ['"weight from 1": the setting for a GSD factor above 2 (rule F5), shown next to the default and only there.', '']
    lines += compact(head, main_rows('test_score'))
    lines += ['The same runs, each read at the checkpoint (every 1000 updates, the start included) with the highest score on `target_dev`, '
              'by the same rule for every method. This reading uses the labelled dev tiles; it was added after the table above had been read, '
              'and the rules above do not use it.', '']
    lines += compact(head, main_rows('test_at_dev'))
    lines += ['The method without one of its parts, DT-ST, seed 1: test score, and in brackets the loss against the method. "acquisition": '
              'generic views in place of the restored look.', '']
    seed1 = lambda b, a: results.scores(b, 'dtst', a).get(1)
    rows = [['method'] + [cell([] if (v := seed1(b, METHOD[b])) is None else [v]) for b in DIFFERENT]]
    for part, arms in PARTS.items():
        arms = {FOURTH: FOURTH_PARTS.get(part), **arms}
        pairs = [(seed1(b, arms.get(b)), seed1(b, METHOD[b])) for b in DIFFERENT]
        rows.append([f'without {part}'] + ['·' if None in p else f'{p[0]:.1f} ({p[0] - p[1]:+.1f})' for p in pairs])
    pairs = [(seed1(b, INVERSE_GSD), seed1(b, METHOD[b])) for b in DIFFERENT]
    rows.append(['with the inverse GSD factor'] + ['·' if None in p else f'{p[0]:.1f} ({p[0] - p[1]:+.1f})' for p in pairs])
    pairs = [(seed1(b, WEIGHT_FROM_1_NO_GSD), seed1(b, WEIGHT_FROM_1)) if b in LARGE_GAP else (None,) for b in DIFFERENT]
    rows.append(['weight from 1, without gsd (against weight from 1)'] + ['·' if None in p else f'{p[0]:.1f} ({p[0] - p[1]:+.1f})' for p in pairs])
    lines += compact(['Arm'] + [TITLE[b] for b in DIFFERENT], rows)
    lines += ['Earlier forms: "fixed weight" keeps the weight ½, "decay" reads every source band from the nearest target band.', '']
    rows = []
    for h in HOSTS:
        rows += [[TITLE[h]] + [cell(results.scores(b, h)) for b in BENCHMARKS],
                 [f'{TITLE[h]} + PIC-ST, fixed weight'] + [cell(results.scores(b, h, 'picst')) if b in DIFFERENT else '= host' for b in BENCHMARKS],
                 ['gain'] + [signed(results.gain(b, h)) if b in DIFFERENT else '0' for b in BENCHMARKS],
                 [f'{TITLE[h]} + PIC-ST, decay'] + [cell(results.scores(b, h, 'decay')) if b in DIFFERENT else '= host' for b in BENCHMARKS],
                 ['gain, same seeds'] + [signed(results.gain(b, h, 'decay')) if b in DIFFERENT else '0' for b in BENCHMARKS]]
    lines += compact(head, rows)
    lines += ['mIoU without clutter (ISPRS benchmarks):', '']
    rows = []
    isprs = [b for b in BENCHMARKS if not b.startswith('love')]
    for h in HOSTS:
        rows += [[TITLE[h]] + [cell(results.scores(b, h, key='test_miou5')) for b in isprs],
                 [f'{TITLE[h]} + PIC-ST'] + [cell(results.scores(b, h, METHOD[b], 'test_miou5')) for b in isprs],
                 [f'{TITLE[h]} + PIC-ST, fixed weight'] + [cell(results.scores(b, h, 'picst', 'test_miou5')) for b in isprs],
                 [f'{TITLE[h]} + PIC-ST, decay'] + [cell(results.scores(b, h, 'decay', 'test_miou5')) for b in isprs]]
    lines += compact(['Method'] + [TITLE[b] for b in isprs], rows)

    lines += ['## 2. Is each gain larger than the variation between test tiles?', '',
              'Paired 95% interval of the gain when the test tiles are resampled, and the tiles that improve. Seed 1.', '']
    rows = []
    for b, h, (arm, base, s) in product(DIFFERENT, HOSTS, (('picst', 'host', 1), ('decay', 'host', 1), ('decay_nir', 'host', 1),
                                                           *((a, 'decay', 1) for a in VARIANTS))):
        pair = [results.runs.get((b, h, a, s)) for a in (base, arm)]
        if all(pair):
            tiles = [json.loads((r['folder'] / 'final' / 'looks.json').read_text())['splits']['target_eval']['recorded']['tiles']
                     for r in pair]
            low, high, better, n = paired_interval(*tiles, pair[0]['classes'], pair[0]['report_classes'])
            label = ', fixed weight' if arm == 'picst' else f', {arm}' if base == 'host' else f', {arm} - {base}'
            rows.append([f'{TITLE[b]}, {TITLE[h]}{label}', signed(results.gain(b, h, arm, base, seeds=(s,))), f'[{low:+.1f}, {high:+.1f}]',
                         f'{better} of {n}'])
    lines += table(['Benchmark, host', 'Gain', '95% interval', 'Tiles that improve'], rows) if rows else ['·', '']

    lines += ['## 3. Ablations and controls (DT-ST, seed 1): gain over the host', '']
    used = list(OPERATORS)
    for split, key in (('Test split', 'test_score'), ('Dev split', 'dev_score'), ('Dev split without clutter', 'dev_no_clutter')):
        seed1 = lambda b, a: results.scores(b, 'dtst', a, key).get(1)
        rows = [['host (score)'] + [cell([] if seed1(b, 'host') is None else [seed1(b, 'host')]) for b in used]]
        rows += [[ARM_TITLE.get(a, a)] + [signed(None if None in (seed1(b, a), seed1(b, 'host')) else
                                                 seed1(b, a) - seed1(b, 'host')) for b in used] for a in ARM_ROWS[1:]]
        lines += [split + ':', ''] + compact(['Arm'] + [TITLE[b] for b in used], rows)
        effects = main_effects(results, key)
        if effects:
            lines += ['Main effect of each operator (2^k design: mean gain from adding it, over all settings of the others):', '']
            lines += compact(['Operator'] + [TITLE[b] for b in used],
                             [[o] + [signed(effects.get(b, {}).get(o)) if o in OPERATORS[b] else 'same' for b in used]
                              for o in ('gsd', 'bands', 'season')])

    rows = [[f'{TITLE[b]}, {TITLE[h]}'] + [cell(results.scores(b, h, a)) for a in ('host', 'picst', *CANDIDATES)] +
            ['·' if h != 'dtst' or (v := results.fused_host(b)) is None else f'{v:.1f}'] for b, h in CANDIDATES['source_reader']]
    lines += ['Who reads the restored look, and for how long (test score)? "Fused at test": the host, trained without PIC-ST, with both '
              'looks fused at test time.', '']
    lines += compact(['Benchmark, host', 'host', 'picst', *CANDIDATES, 'fused at test'], rows)

    lines += ['## 4. Quality of the first teacher labels (frozen source model, test split): gain over the recorded look', '']
    names = [b for b in DIFFERENT if b in results.looks]
    if names:
        def label_score(b, arm):
            looks = results.looks[b]
            r = looks['splits']['target_eval'].get(arm)
            return None if r is None else float(score_of(sum(np.array(m) for m in r['tiles'].values()), looks['classes'],
                                                         looks['report_classes']))
        rows = [['recorded (score)'] + [f"{label_score(b, 'recorded'):.1f}" for b in names]]
        for a in ARM_ROWS[1:]:
            if a not in ('aligned', 'source_reader', 'picst_v2') and not a.startswith('decay'):  # not a different first label, or not a look
                rows.append([ARM_TITLE.get(a, a)] + [signed(None if label_score(b, a) is None else label_score(b, a) -
                                                            label_score(b, 'recorded')) for b in names])
        rows.append(['season shift d'] + [f"{results.looks[b]['season_shift']:.2f}" for b in names])
        lines += table(['Arm'] + [TITLE[b] for b in names], rows)
        lines += ['PIC-ST labels with one setting changed: the GSD factor or the season shift d wrong by the given factor, or the '
                  'recorded and the restored look weighted 1:2 or 2:1 (picst: the right factors, weights 1:1):', '']
        lines += table(['Arm'] + [TITLE[b] for b in names],
                       [[a] + [signed(None if label_score(b, a) is None else label_score(b, a) - label_score(b, 'recorded'))
                               for b in names] for a in ('gsd x0.5', 'gsd x0.71', 'picst', 'gsd x1.41', 'gsd x2', 'd x0.5', 'd x2',
                                              'looks 1:2', 'looks 2:1')])
    else:
        lines += ['·', '']

    lines += ['## 5. Would fused looks at test time be enough? (DT-ST, seed 1, test split)', '']
    rows = []
    for b in DIFFERENT:
        for a in ('host', 'picst'):
            r = results.runs.get((b, 'dtst', a, 1))
            if r:
                looks = json.loads((r['folder'] / 'final' / 'looks.json').read_text())
                s = {k: float(score_of(sum(np.array(m) for m in v['tiles'].values()), looks['classes'], looks['report_classes']))
                     for k, v in looks['splits']['target_eval'].items()}
                rows.append([f"{TITLE[b]}, {'DT-ST' if a == 'host' else 'DT-ST + PIC-ST'}", f"{s['recorded']:.1f}",
                             *(f'{s[k]:.1f}' if k in s else '·' for k in ('picst', 'tta'))])
    lines += table(['Model', 'one pass (reported)', 'recorded + restored look', 'generic TTA'], rows) if rows else ['·', '']

    lines += ['## 6. Test IoU per class (seed 1)', '']
    for b, h in product(BENCHMARKS, HOSTS):
        pair = [results.runs.get((b, h, a, 1)) for a in ('host', 'picst', 'decay', *VARIANTS)]
        if pair[0]:
            iou = lambda r: ['·' if (v := r['endpoint']['test_iou'].get(c)) is None else f'{v:.1f}' for c in r['classes']]
            lines += table([TITLE[b]] + pair[0]['classes'], [[n] + iou(r) for n, r in zip((TITLE[h], '+ PIC-ST, fixed weight', '+ PIC-ST, decay', *(f'+ {a}' for a in VARIANTS)), pair) if r])

    lines += ['## 7. Test score every 1000 updates', '']
    rows = [[f'{TITLE[b]}, {TITLE[h]}, {a}' + f', seed {s}' * (s > 1)] + [f"{p['test_score']:.1f}" for p in r['curve']]
            for (b, h, a, s), r in sorted(results.runs.items())]
    if rows:
        lines += table(['Run'] + [f'{i}k' for i in range(max(map(len, rows)) - 1)], [r + ['·'] * (max(map(len, rows)) - len(r)) for r in rows])
    lines += ['## 8. Queue', '']
    lines += [f"{title}: {', '.join(f'{v} {k}' for k, v in sorted(status[part].items())) or 'none finished'}." for title, part in
              (('Jobs of the core', 'core'), ('Jobs that follow the core', 'reader'), ('Jobs that settle the method', 'settle'), ('Jobs of the paper', 'paper'), ('Jobs added after them', 'extra'), ('Other jobs of the suite', 'rest'))] + ['']
    if status['failed']:
        lines += ['Failed (resumed by the next submission): ' + ', '.join(status['failed']) + '.', '']
    return '\n'.join(lines)


def collect(runs, data, probes, output):
    from scripts.queue_v3 import Queue
    queue, results = Queue(data, runs, runs.parent / 'runs_v2', probes), Results(runs)
    blocks = {name: block for block, name, _ in build()}
    states = {name: queue.status(name) for name in blocks}
    status = dict(core=Counter(s for n, s in states.items() if blocks[n] == CORE),
                  reader=Counter(s for n, s in states.items() if blocks[n] == READER),
                  settle=Counter(s for n, s in states.items() if blocks[n] == SETTLE),
                  paper=Counter(s for n, s in states.items() if blocks[n] == PAPER),
                  extra=Counter(s for n, s in states.items() if blocks[n] == EXTRA),
                  rest=Counter(s for n, s in states.items() if blocks[n] not in (CORE, READER, SETTLE, PAPER, EXTRA) and s != 'open'),
                  failed=[n for n, s in states.items() if s == 'failed'])
    building = output.with_name(f'.{output.name}-{uuid.uuid4().hex}')
    building.mkdir(parents=True)
    try:
        (building / 'RESULTS_V3.md').write_text(report(results, status), encoding='utf-8')
        (building / 'results.json').write_text(json.dumps(dict(
            rules=verdicts(results), main_effects=main_effects(results), states=states,
            runs=[{k: v for k, v in r.items() if k != 'folder'} for r in results.runs.values()])), encoding='utf-8')
        for name, state in states.items():  # the evidence behind the tables, and the logs of what failed or is under way
            for path in ([] if name.split('/')[0] in ('source', 'probe', 'looks', 'figures') else (runs / name).rglob('*')):
                if path.name in ('RESULT.json', 'RUN_STATE.json', 'restoration.json', 'protocol.json', 'looks.json',
                                 'evaluation_curve.jsonl', 'complete.json'):
                    copy(path, building / 'runs' / path.relative_to(runs))
                elif path.name == 'training_history.jsonl':  # every 100th update is enough for the plots
                    target = building / 'runs' / path.relative_to(runs)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(''.join(every(path, 100)), encoding='utf-8')
            log = runs / 'logs' / f"{name.replace('/', '__')}.log"
            if state not in ('finished', 'not_applicable') and log.exists():
                text = log.read_text(encoding='utf-8', errors='replace').splitlines()[-200:]
                (building / 'logs').mkdir(exist_ok=True)
                (building / 'logs' / log.name).write_text('\n'.join(text) + '\n', encoding='utf-8')
        for path in runs.glob('looks/*/looks.json'):
            copy(path, building / 'runs' / path.relative_to(runs))
        write_csv(results, building / 'figures')
        for done in runs.glob('figures/*/figures.json'):  # images and a checkpoint each, see export_figures.py
            for path in done.parent.rglob('*.*'):
                copy(path, building / path.relative_to(runs))
        found = [*probes.glob('*/probe.json'), *probes.glob('*/residual.json')]
        if found:  # writes PROBES.md, the verdicts of docs/PROBES_GENERALIZATION.md
            subprocess.run([sys.executable, str(CODE / 'scripts' / 'summarize_probes.py'), '--probes', str(probes)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for path in [*found, *probes.glob('PROBES.md')]:
            copy(path, building / 'probes_v2' / path.relative_to(probes))
        archive = shutil.make_archive(str(building), 'zip', building)
        Path(archive).replace(output.with_suffix('.zip'))  # atomic: several jobs may collect at the same time
        shutil.rmtree(output, ignore_errors=True)
        shutil.copytree(building, output, dirs_exist_ok=True)
    finally:
        shutil.rmtree(building, ignore_errors=True)
    return output


def write_csv(results, folder):
    """metrics.csv: one line per finished run, with the checkpoint that is best on dev (the paper's reading) and the last one.
    curves.csv: every evaluation of every run. Both hold all runs in runs_v3/, whenever they were trained."""
    metrics, curves = [], []
    for (b, h, a, s), r in sorted(results.runs.items()):
        key = dict(benchmark=b, host=h, arm=a, seed=s)
        best = max(r['curve'], key=lambda p: p['dev_score'])
        for reading, p in (('best_dev', best), ('last', r['endpoint'])):
            metrics.append(dict(key, reading=reading, iteration=p['iteration'], dev_score=p['dev_score'], test_score=p['test_score'],
                                **{f'iou_{c}': v for c, v in (p.get('test_iou') or {}).items()}))
        curves += [dict(key, iteration=p['iteration'], dev_score=p['dev_score'], test_score=p['test_score']) for p in r['curve']]
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in (('metrics', metrics), ('curves', curves)):
        with (folder / f'{name}.csv').open('w', newline='', encoding='utf-8') as stream:
            out = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            out.writeheader()
            out.writerows(rows)


def every(path, step):
    """The lines of a JSONL log whose update is a multiple of `step`; a line still being written is skipped."""
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            try:
                if json.loads(line)['iteration'] % step == 0:
                    yield line
            except ValueError:
                pass


def copy(path, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)


if __name__ == '__main__':
    root = CODE.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=root / 'data' / 'rs_bench_v2')
    ap.add_argument('--runs', type=Path, default=root / 'runs_v3')
    ap.add_argument('--probes', type=Path, default=root / 'probes_v2')
    ap.add_argument('--output', type=Path, default=root / 'results_v3')
    a = ap.parse_args()
    print((collect(a.runs.resolve(), a.data.resolve(), a.probes.resolve(), a.output.resolve()) / 'RESULTS_V3.md').read_text(encoding='utf-8'))
