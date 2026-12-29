"""One adaptation run of the v3 suite (docs/EXPERIMENTS_V3.md): one host, with or without a PIC-ST arm, on one benchmark.

  python code/scripts/run_v3.py --benchmark vh2pd_rgb --host dtst --arm picst --seed 1

Every run, whatever the method, trains exactly 9000 updates from the same source model and reports its last model (the
EMA teacher, one forward pass on the recorded image). No target label changes the training or its length; the curve every
1000 updates also gives the second reading of collect_v3.py, the checkpoint that is best on target_dev. A rerun of the same command resumes, or returns at once if finished.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from scripts.dtst_run_control import read_curve, write_json  # noqa: E402
from scripts.run_v2 import S, common, picst_settings, row, state, stcgn_warmup, supervise  # noqa: E402

ENDPOINT = 9000
# host -> (recipe, DT-ST settings, baseline settings); the first three carry PIC-ST arms, the others run as published
HOSTS = {'dtst':      ('recipe_v2.json', 'dtst.json', None),
         's3t':       ('recipe_v2.json', 'dtst_s3t.json', 's3t_sfda.json'),
         'stable_st': ('recipe_stable_st_v2.json', 'dtst_stable_st.json', None),
         'prosfda':   ('recipe_v2.json', 'dtst_prosfda.json', 'prosfda.json'),
         'stcgn':     ('recipe_v2.json', 'dtst_stcgn.json', 'stcgn'),
         'snd':       ('recipe.json', None, None)}
PICST_HOSTS = ('dtst', 's3t', 'stable_st')


def source_checkpoint(data, sources, meta):
    """The source model of a benchmark; benchmarks that share a source task share the model."""
    if meta['source_task'] == 'vh2pd':
        beside = data.parent / 'source_40000.pth'
        return beside if beside.exists() else data / 'source_40000.pth'
    return sources / meta['source_task'] / 'source' / 'last.pth'


def reported(point, meta):
    """row() of run_v2.py plus the reported score: all classes, or the shared ones of a cross-dataset benchmark."""
    out = row(point, meta['classes'])
    for split, key in (('dev', 'metrics'), ('test', 'metrics_test')):
        iou = point[key]['iou_by_class']
        shared = [iou[c] for c in meta.get('report_classes') or () if iou[c] is not None]
        out[f'{split}_score'] = 100 * (float(np.mean(shared)) if shared else point[key]['miou'])
    if 'metrics_test_all_looks' in point:
        fused = dict(point, metrics=point['metrics_all_looks'], metrics_test=point['metrics_test_all_looks'])
        out['all_looks'] = {k: v for k, v in reported({k: v for k, v in fused.items() if not k.endswith('_looks')},
                                                      meta).items() if k != 'iteration'}
    return out


def train(args, run, source, extra):
    recipe, host, baseline = HOSTS[args.host]
    recipe = args.recipe or S / recipe
    if args.host == 'snd':  # author SND: 20000 warm updates, then the SND stage from the source weights and warm banks
        base = [sys.executable, '-u', str(CODE / 'train_SND_remote.py')]
        flags, warm = ['--protocol', 'siamseg_sfuda_b2_v1', '--config', str(recipe)], run / 'warm_stage'
        if not (warm / 'warm' / 'complete.json').exists():
            warm.mkdir(parents=True, exist_ok=True)
            if supervise(args, warm, 'warm', 'train_SND_remote.py',
                         base + ['warm'] + flags + common(args, warm, source) + args.extra, stop=False) == 'paused':
                return None
        cmd = base + ['snd', '--snd-init', 'source', '--warm-checkpoint', str(warm / 'warm' / 'last.pth')] + flags + \
            common(args, run, source) + ['--gsd-stop-updates', str(args.endpoint)] + args.extra
        return None if supervise(args, run, 'snd', 'train_SND_remote.py', cmd, stop=False) == 'paused' else run / 'snd'
    if baseline == 'stcgn':
        source, settings = stcgn_warmup(args, run, source)
        extra = extra + ['--baseline-config', str(settings)]
    elif baseline:
        extra = extra + ['--baseline-config', str(S / baseline)]
    cmd = [sys.executable, '-u', str(CODE / 'train_DTST_remote.py'), '--config', str(recipe), '--dtst-config',
           str(S / host), '--stop-updates', str(args.endpoint)] + common(args, run, source) + extra + args.extra
    state(run, 'running', command=cmd)
    return None if supervise(args, run, 'warm', 'train_DTST_remote.py', cmd, stop=False) == 'paused' else run / 'warm'


def final_test(args, run, stage, settings, last):
    """Score the last checkpoint again, per tile, and check it against the curve. Seed 1 of DT-ST and of DT-ST + PIC-ST
    also answer whether fused looks at test time would do the same job."""
    if not (run / 'final' / 'looks.json').exists():
        cmd = [sys.executable, '-u', str(CODE / 'scripts' / 'evaluate_looks.py'), '--data-root', str(args.root),
               '--checkpoint', str(stage / 'last.pth'), '--output', str(run / 'final')]
        if args.host == 'dtst' and args.arm in ('host', 'picst') and args.seed == 1:
            cmd += ['--arms', 'picst', 'tta']
        if settings and settings['align']:
            cmd += ['--align', str(run / 'restoration.json')]
        if args.limit:
            cmd += ['--limit', str(args.limit)]
        subprocess.run(cmd, cwd=CODE, check=True, env=dict(os.environ, PYTHONPATH=str(CODE)))
    again = json.loads((run / 'final' / 'looks.json').read_text())['splits']['target_eval']['recorded']['miou']
    if abs(again - last['metrics_test']['miou']) > 2e-3:
        raise RuntimeError(f"last.pth scores {again:.4f}, the curve says {last['metrics_test']['miou']:.4f}")


def clean(stage):
    """Drop what only a resumed run needs (about 1 GB); last.pth, the curve and the logs stay."""
    for name in ('resume.pth', 'best_target_val.pth', 'CTR.p', 'CTR_O.p', 'meta_val.p', 'meta_val_mixup.p'):
        (stage / name).unlink(missing_ok=True)
    for name in ('CTR', 'CTR_O', 'meta_val', 'meta_val_mixup'):
        shutil.rmtree(stage / name, ignore_errors=True)


def adapt(args, run, meta):
    from scripts.final_form import resolve
    settings, extra = None, []
    if args.arm == 'picst_v2':
        extra = ['--pheno-config', str(picst_settings(args, 'tree', run))]
    elif args.arm != 'host':
        settings = resolve(meta, args.arm)
        if settings is None:
            return state(run, 'not_applicable', note='the arm changes nothing here (or repeats another arm)')
        write_json(run / 'restoration.json', settings)
        extra = ['--restore-config', str(run / 'restoration.json')]
    source = source_checkpoint(args.data, args.sources, meta)
    if not source.exists():
        raise FileNotFoundError(f'no source model {source}')
    stage = train(args, run, source, extra)
    if stage is None:
        return state(run, 'paused', note='rerun the same command to resume')
    curve = sorted({p['iteration']: p for p in read_curve(stage / 'evaluation_curve.jsonl')}.values(),
                   key=lambda p: p['iteration'])
    if curve[-1]['iteration'] != args.endpoint:
        raise RuntimeError(f"the curve ends at {curve[-1]['iteration']}, not at {args.endpoint}")
    final_test(args, run, stage, settings, curve[-1])
    points = [reported(p, meta) for p in curve]
    write_json(run / 'RESULT.json', dict(
        benchmark=args.benchmark, host=args.host, arm=args.arm, seed=args.seed, classes=list(meta['classes']),
        report_classes=meta.get('report_classes'), endpoint=points[-1], curve=points,
        runtime={k: v for k, v in json.loads((stage / 'complete.json').read_text()).items()
                 if k in ('wall_seconds', 'peak_gpu_memory_mb')}))
    clean(stage)
    clean(run / 'warm_stage' / 'warm')  # SND only
    state(run, 'finished', test_score=points[-1]['test_score'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--benchmark', required=True)
    ap.add_argument('--host', choices=HOSTS, required=True)
    ap.add_argument('--arm', default='host', help="'host' = the host alone; an arm of scripts/restoration.py; or 'picst_v2',"
                    ' the earlier PIC-ST (tree: C0 + plausible C1) for the leaf-on -> leaf-off benchmarks')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--data', type=Path, default=CODE.parent / 'data' / 'rs_bench_v2')
    ap.add_argument('--runs', type=Path, default=CODE.parent / 'runs_v3')
    ap.add_argument('--sources', type=Path, default=CODE.parent / 'runs_v2', help='where run_v2.py --job source wrote')
    ap.add_argument('--hours', type=float, default=1e6)
    # for tests on a CPU only
    ap.add_argument('--endpoint', type=int, default=ENDPOINT, help=argparse.SUPPRESS)
    ap.add_argument('--recipe', type=Path, help=argparse.SUPPRESS)
    ap.add_argument('--limit', type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument('--extra', nargs=argparse.REMAINDER, default=[], help=argparse.SUPPRESS)
    args = ap.parse_args()
    args.data, args.runs, args.sources = args.data.resolve(), args.runs.resolve(), args.sources.resolve()
    args.root = args.data / 'benchmarks' / args.benchmark
    if not (args.root / 'metadata.json').exists():
        ap.error(f'unknown benchmark {args.benchmark}: no {args.root}/metadata.json')
    from scripts.final_form import ARMS, INVERSE_GSD
    if args.arm != 'host' and (args.arm not in (*ARMS, INVERSE_GSD, 'picst_v2') or args.host not in PICST_HOSTS):
        ap.error(f'no arm {args.arm} on {args.host}')
    if (args.host, args.arm) == ('stable_st', 'aligned'):
        ap.error('Stable-ST weights pixels with teacher features on the grid of a 512 pixel input; aligned inputs are smaller')
    run = args.runs / args.benchmark / args.host / args.arm / f'seed{args.seed}'
    run.mkdir(parents=True, exist_ok=True)
    done = run / 'RUN_STATE.json'
    if done.exists() and json.loads(done.read_text())['status'] in ('finished', 'not_applicable'):
        return print(f'== {run} already {json.loads(done.read_text())["status"]}')
    try:
        adapt(args, run, json.loads((args.root / 'metadata.json').read_text(encoding='utf-8')))
    except Exception as error:
        state(run, 'failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
