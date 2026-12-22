"""One job of the rs_bench_v2 suite: source training, the PIC-ST gate, or one adaptation method on one benchmark.

  python code/scripts/run_v2.py --job <job> --benchmark <name> --data data/rs_bench_v2 --runs runs_v2 [--seed 1]

Protocol (identical for every adaptation method):
  * initialisation: the benchmark's source checkpoint (VH->PD: data/source_40000.pth; others: runs_v2/<b>/source);
  * evaluation every 1000 updates on target_dev (selection) and target_eval (official test, reporting only);
  * stop after 2 evaluations without a strictly higher dev mIoU; cap 9000 updates, continued while the cap
    evaluation is a new dev peak until the first decline; hard maximum 30000 updates;
  * report: test metrics at the dev-selected checkpoint and at the actual last evaluation.
Re-running the same command resumes; a finished job is skipped. --hours pauses at the next evaluation.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from scripts.dtst_run_control import read_curve, stop_decision, write_json, digest  # noqa: E402
from scripts.run_baseline_kaggle import stop_at_checkpoint, trim_uncommitted  # noqa: E402

S = CODE / 'kaggle_settings'
CAP, HARD_MAX = 9000, 30000
POLICY = dict(name='rs_bench_v2_dev_no_improvement', mode='no_improvement', metric='dev_miou', min_updates=1000,
              patience_evaluations=2, below_peak_margin=0.0, consecutive_decline_margin=0.0,
              require_continuing_decline=False, eval_period=1000, max_updates=HARD_MAX,
              cap=CAP, rising_cap_rule='continue while the cap evaluation is a new dev peak; stop at first decline',
              target_labels_used_for_stopping='target_dev only')
# job -> (recipe, host dtst settings, baseline settings or None, PIC-ST mode or None)
ADAPT = {
    'dtst':          ('recipe_v2.json', 'dtst.json', None, None),
    'stable_st':     ('recipe_stable_st_v2.json', 'dtst_stable_st.json', None, None),
    's3t_sfda':      ('recipe_v2.json', 'dtst_s3t.json', 's3t_sfda.json', None),
    'prosfda':       ('recipe_v2.json', 'dtst_prosfda.json', 'prosfda.json', None),
    'stcgn':         ('recipe_v2.json', 'dtst_stcgn.json', 'stcgn', None),
}
# PIC-ST on every host. Modes: 'full' / 'c0' use gate G's classes (C0+C1 / C0 only); 'tree', 'veg', 'c0_tree' read no
# target labels at all (fixed a-priori classes; 'c0_tree' drops C1). Job names: picst[_<mode>][_<host>].
PICST_HOSTS = {'': ('recipe_v2.json', 'dtst.json', None),
               '_stable': ('recipe_stable_st_v2.json', 'dtst_stable_st.json', None),
               '_s3t': ('recipe_v2.json', 'dtst_s3t.json', 's3t_sfda.json')}
for _mode, _tag in (('full', ''), ('c0', '_c0'), ('tree', '_tree'), ('veg', '_veg'), ('c0_tree', '_c0_tree')):
    for _host, (_recipe, _dtst, _baseline) in PICST_HOSTS.items():
        ADAPT[f'picst{_tag}{_host}'] = (_recipe, _dtst, _baseline, _mode)
JOBS = ('source', 'gate', 'snd', 'dgle', *ADAPT)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def source_of(args):
    meta = json.loads((args.root / 'metadata.json').read_text())
    if meta['source_task'] == 'vh2pd':
        return args.data.parent / 'source_40000.pth' if (args.data.parent / 'source_40000.pth').exists() \
            else args.data / 'source_40000.pth'
    return args.runs / args.benchmark / 'source' / 'last.pth'


def bands(args):
    meta = json.loads((args.root / 'metadata.json').read_text())
    return 'raw_irrg.json' if meta.get('gsd_study_variant') == 'IRRG' else 'raw_rgb.json'


def cap_decision(curve):
    """Cap rule on dev mIoU: stop at the cap unless the cap evaluation is a new peak, then at the first decline."""
    if not curve:
        return None
    miou = lambda p: p['metrics']['miou']
    peak = max(curve, key=miou)
    at_cap = next((p for p in curve if p['iteration'] == CAP), None)
    before = [miou(p) for p in curve if p['iteration'] < CAP]
    rising = bool(at_cap and before and miou(at_cap) > max(before))
    last = curve[-1]
    if rising:
        if last['iteration'] > CAP and miou(last) < miou(peak) and last['iteration'] < HARD_MAX:
            return dict(iteration=last['iteration'], peak_iteration=peak['iteration'], peak_miou=miou(peak),
                        recent_miou=[miou(last)], reason='Rising cap: first dev evaluation below the peak')
        return None
    if last['iteration'] == CAP:
        return dict(iteration=CAP, peak_iteration=peak['iteration'], peak_miou=miou(peak), recent_miou=[miou(last)],
                    reason='Cap reached without a new dev peak at the cap')
    return None


def decide(curve):
    early = stop_decision(curve, POLICY)
    if early and early['iteration'] <= CAP:
        return early
    capped = cap_decision(curve)
    if capped:
        return capped
    if early:  # beyond the cap only the rising-cap rule applies
        return None
    return None


def state(run, status, **extra):
    write_json(run / 'RUN_STATE.json', dict(status=status, time_utc=now(), **extra))
    print(json.dumps(json.loads((run / 'RUN_STATE.json').read_text())), flush=True)


def row(point, classes):
    out = dict(iteration=point['iteration'], dev_miou=100 * point['metrics']['miou'])
    test = point.get('metrics_test')
    if test:
        out.update(test_miou=100 * test['miou'], test_miou5=100 * test['miou5'],
                   test_iou={c: (None if v is None else 100 * v) for c, v in test['iou_by_class'].items()})
    return out


def write_report(run, curve, classes, note):
    peak = max(curve, key=lambda p: p['metrics']['miou'])
    report = dict(selection='dev mIoU (all classes)', iteration0=row(curve[0], classes),
                  dev_selected=row(peak, classes), last=row(curve[-1], classes),
                  curve=[row(p, classes) for p in curve], note=note)
    (run / 'report').mkdir(parents=True, exist_ok=True)
    write_json(run / 'report' / 'peak_and_endpoint.json', report)
    lines = ['# Test results at the dev-selected checkpoint and at the last evaluation', '',
             '| | iteration | dev mIoU | test mIoU | test mIoU5 |', '|---|---:|---:|---:|---:|']
    for name in ('iteration0', 'dev_selected', 'last'):
        r = report[name]
        lines.append(f"| {name} | {r['iteration']} | {r['dev_miou']:.2f} | {r.get('test_miou', float('nan')):.2f} | "
                     f"{r.get('test_miou5', float('nan')):.2f} |")
    lines += ['', 'Per-class test IoU at the dev-selected checkpoint:', '',
              '| ' + ' | '.join(classes) + ' |', '|' + '---:|' * len(classes),
              '| ' + ' | '.join(f"{report['dev_selected']['test_iou'][c]:.2f}" if report['dev_selected'].get('test_iou') and
                               report['dev_selected']['test_iou'].get(c) is not None else 'nan' for c in classes) + ' |',
              '', note]
    (run / 'report' / 'PEAK_AND_ENDPOINT.md').write_text('\n'.join(lines) + '\n')


def supervise(args, run, stage_name, entry, cmd, stop=True):
    """Launch the trainer, apply the dev stopping rule and the time budget, keep the run resumable."""
    stage = run / stage_name
    if any((stage / n).exists() for n in ('complete.json', 'stopped_early.json')):
        return 'finished'
    killed = (stage / 'started.json').exists() and not (stage / 'resume.pth').exists()
    if killed and not (stage / 'session_pause.json').exists():
        # Killed (time limit, node failure) before its first 500-update checkpoint: nothing to resume, and the
        # trainer refuses to restart over a partial history. Keep it aside and start this stage again.
        stage.rename(run / f'{stage_name}_killed_before_checkpoint_{time.time_ns()}')
    elif (stage / 'resume.pth').exists() and not (stage / 'session_pause.json').exists():
        # Killed after a checkpoint: the trainer resumes from resume.pth; drop the loss log written after it.
        import torch
        trim_uncommitted(run, stage_name, torch.load(stage / 'resume.pth', map_location='cpu', weights_only=False)['iteration'])
    if (stage / 'session_pause.json').exists():
        pause = json.loads((stage / 'session_pause.json').read_text())
        assert digest(stage / 'resume.pth') == pause['resume_checkpoint_sha256']
        trim_uncommitted(run, stage_name, pause['iteration'])
        (stage / 'session_pause.json').rename(stage / f'session_pause_{time.time_ns()}.json')
    token = uuid.uuid4().hex
    identity = 'local:' + token
    env = dict(os.environ, DTST_LOCAL_RUN_ID=token, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               PYTHONPATH=str(CODE) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    env.pop('SLURM_JOB_ID', None)
    write_json(run / 'LAUNCH.json', dict(command=cmd, time_utc=now()))
    deadline = time.monotonic() + args.hours * 3600
    child = subprocess.Popen(cmd, cwd=CODE, env=env)
    outcome = None
    try:
        boundary = None
        while child.poll() is None:
            curve = read_curve(stage / 'evaluation_curve.jsonl')
            decision = decide(curve) if stop else None
            if decision and stop_at_checkpoint(child.pid, run, stage_name, entry, identity, decision, POLICY):
                outcome = 'finished'
                break
            if time.monotonic() >= deadline and boundary is None:
                boundary = curve[-1]['iteration'] if curve else 0
            if boundary is not None and curve and curve[-1]['iteration'] > boundary:
                peak = max(curve, key=lambda p: p['metrics']['miou'])
                pause = dict(iteration=curve[-1]['iteration'], peak_iteration=peak['iteration'],
                             peak_miou=peak['metrics']['miou'], reason='time budget; resume from the saved state')
                if stop_at_checkpoint(child.pid, run, stage_name, entry, identity, pause, POLICY, stop_kind='session_pause'):
                    trim_uncommitted(run, stage_name, pause['iteration'])
                    outcome = 'paused'
                    break
            time.sleep(5)
        code = child.wait()
    finally:
        if child.poll() is None:
            child.terminate(); child.wait()
    if outcome:
        return outcome
    if code != 0:
        raise RuntimeError(f'{entry} exited with {code}; see {stage}/run.log')
    return 'finished'


def common(args, run, source, settings_dir=S):
    return ['--source-checkpoint', str(source), '--data-root', str(args.root), '--workers', '2', '--seed', str(args.seed),
            '--readout-lr-mult', '1', '--gsd-config', str(settings_dir / bands(args)), '--eval-period', '1000',
            '--output', str(run)]


def picst_settings(args, mode, run):
    if mode in ('tree', 'veg', 'c0_tree'):  # fixed a-priori classes; no gate, no target labels
        from scripts.picst_gate import CANDIDATES, C1_PREFERENCE
        classes = len(json.loads((args.root / 'metadata.json').read_text())['classes'])
        candidates, tree = CANDIDATES[classes], C1_PREFERENCE[classes]
        settings = json.loads((S / 'pheno_c0_c1plaus.json').read_text())
        settings.pop('c0_classes', None)
        chosen = [tree] if mode in ('tree', 'c0_tree') else sorted(candidates, key=lambda c: c != tree)
        settings.update(c0_classes=[[c, list(candidates[c])] for c in chosen], tree_class=tree,
                        ground_classes=list(candidates[tree]), vegetation_classes=sorted(candidates))
        if mode == 'c0_tree':
            settings.update(c1=False, c1_plausible=False)
        path = run / 'picst_settings.json'
        write_json(path, settings)
        return path
    gate = args.runs / args.benchmark / 'gate' / 'picst_settings.json'
    if not gate.exists():
        raise RuntimeError(f'Run the gate first: --job gate --benchmark {args.benchmark}')
    settings = json.loads(gate.read_text())
    if not settings.get('c0_classes'):
        return None
    if mode == 'c0':
        settings.update(c1=False, c1_plausible=False)
    path = run / 'picst_settings.json'
    write_json(path, settings)
    return path


def job_source(args, run):
    meta = json.loads((args.root / 'metadata.json').read_text())
    if meta['source_task'] == 'vh2pd':
        return state(run, 'not_needed', note='VH->PD benchmarks reuse source_40000.pth')
    if (run / 'last.pth').exists() and json.loads(read_text_or(run / 'source_training_report.json', '{}')).get('completed'):
        return state(run, 'finished')
    weights = args.data.parent / 'mit_b2_20220624-66e8bf70.pth'
    cmd = [sys.executable, '-u', str(CODE / 'train_SRMP_remote.py'), '--protocol', 'siamseg_sfuda_b2_v1',
           '--task', meta['source_task'], '--stage', 'source', '--data-root', str(args.root), '--output-dir', str(run),
           '--backbone-weights', str(weights), '--steps', '40000', '--batch-size', '2', '--accum-steps', '3',
           '--eval-period', '10000', '--save-period', '500', '--workers', '2', '--seed', '1']
    if (run / 'last.pth').exists():
        cmd += ['--resume-training', str(run / 'last.pth')]
    state(run, 'running', command=cmd)
    subprocess.run(cmd, cwd=CODE, check=True, env=dict(os.environ, PYTHONPATH=str(CODE)))
    state(run, 'finished')


def read_text_or(path, default):
    return path.read_text() if path.exists() else default


def job_gate(args, run):
    if (run / 'picst_settings.json').exists():
        return state(run, 'finished')
    cmd = [sys.executable, '-u', str(CODE / 'scripts/picst_gate.py'), '--data-root', str(args.root),
           '--source', str(source_of(args)), '--output', str(run)]
    subprocess.run(cmd, cwd=CODE, check=True, env=dict(os.environ, PYTHONPATH=str(CODE)))
    state(run, 'finished', gate=json.loads((run / 'gate.json').read_text())['enabled'])


def stcgn_warmup(args, run, source):
    """St-CGN's own source warm-up; returns its checkpoint and the settings file that points to its prototypes."""
    warm = run / 'warmup'
    if not (warm / 'WARMUP_COMPLETE.json').exists():
        subprocess.run([sys.executable, '-u', str(CODE / 'train_stcgn_warmup.py'), '--source-checkpoint', str(source),
                        '--source-root', str(args.root), '--output', str(warm), '--workers', '2', '--seed', str(args.seed)],
                       cwd=CODE, check=True, env=dict(os.environ, PYTHONPATH=str(CODE)))
    settings = json.loads((S / 'stcgn.json').read_text())
    settings['prototypes'] = str((warm / 'stcgn_prototypes.pt').resolve())
    write_json(run / 'stcgn_resolved.json', settings)
    return warm / 'stcgn_warmup.pth', run / 'stcgn_resolved.json'


def job_adapt(args, run):
    recipe, host, baseline, pheno = ADAPT[args.job]
    source = source_of(args)
    extra = []
    if pheno:
        path = picst_settings(args, pheno, run)
        if path is None:
            return state(run, 'not_applicable', note='Gate G enabled no class on this benchmark: PIC-ST equals its host')
        extra += ['--pheno-config', str(path)]
    if baseline == 'stcgn':
        source, settings = stcgn_warmup(args, run, source)
        extra += ['--baseline-config', str(settings)]
    elif baseline:
        extra += ['--baseline-config', str(S / baseline)]
    cmd = [sys.executable, '-u', str(CODE / 'train_DTST_remote.py'), '--config', str(S / recipe),
           '--dtst-config', str(S / host)] + common(args, run, source) + extra
    state(run, 'running', command=cmd)
    outcome = supervise(args, run, 'warm', 'train_DTST_remote.py', cmd)
    if outcome == 'paused':
        return state(run, 'paused', note='rerun the same command to resume')
    curve = read_curve(run / 'warm' / 'evaluation_curve.jsonl')
    write_report(run, curve, list(json.loads((args.root / 'metadata.json').read_text())['classes']),
                 f'{args.job} on {args.benchmark}, seed {args.seed}; iteration 0 is the initial checkpoint.')
    state(run, 'finished')


def job_snd(args, run):
    """Author SND: warm stage (fixed 20000 updates, no stopping) then the SND stage from source weights + warm banks."""
    source = source_of(args)
    base = [sys.executable, '-u', str(CODE / 'train_SND_remote.py')]
    # The warm stage has its own output (as in the author pipeline): the SND stage's protocol adds the warm hashes.
    warm_run = run / 'warm_stage'
    flags = ['--protocol', 'siamseg_sfuda_b2_v1', '--config', str(S / 'recipe.json')]
    if not (warm_run / 'warm' / 'complete.json').exists():
        warm_run.mkdir(parents=True, exist_ok=True)
        outcome = supervise(args, warm_run, 'warm', 'train_SND_remote.py',
                            base + ['warm'] + flags + common(args, warm_run, source), stop=False)
        if outcome == 'paused':
            return state(run, 'paused', note='warm stage paused; rerun to resume')
    cmd = base + ['snd', '--snd-init', 'source', '--warm-checkpoint', str(warm_run / 'warm' / 'last.pth')] + flags +         common(args, run, source)
    outcome = supervise(args, run, 'snd', 'train_SND_remote.py', cmd)
    if outcome == 'paused':
        return state(run, 'paused', note='SND stage paused; rerun to resume')
    write_report(run, read_curve(run / 'snd' / 'evaluation_curve.jsonl'),
                 list(json.loads((args.root / 'metadata.json').read_text())['classes']),
                 f'snd on {args.benchmark}, seed {args.seed}; iteration 0 is the SND-stage start (source weights).')
    state(run, 'finished')


def job_dgle(args, run):
    """DGLE: 4 self-training rounds (seeds -> diffusion -> propagation -> refinement); dev selects over all rounds."""
    cmd = [sys.executable, '-u', str(CODE / 'train_DGLE_remote.py'), 'all', '--output', str(run),
           '--data-root', str(args.root), '--source', str(source_of(args)),
           '--imagenet', str(args.data.parent / 'mit_b2_20220624-66e8bf70.pth'),
           '--sr-weights', str(args.data.parent / 'RealESRGAN_x4plus.pth'), '--seed', str(args.seed),
           '--eval-period', '1000', '--workers', '2']
    if not (run / 'complete.json').exists():
        state(run, 'running', command=cmd)
        subprocess.run(cmd, cwd=CODE, check=True, env=dict(os.environ, PYTHONPATH=str(CODE)))
    curve, offset = [], 0
    for path in sorted(run.glob('round*/refine/evaluation_curve.jsonl')):
        points = list({p['iteration']: p for p in read_curve(path)}.values())  # a resumed round may repeat a point
        for p in points:
            curve.append(dict(p, iteration=offset + p['iteration']))
        offset = curve[-1]['iteration'] if curve else offset
    write_report(run, curve, list(json.loads((args.root / 'metadata.json').read_text())['classes']),
                 f'dgle on {args.benchmark}, seed {args.seed}; iterations are cumulative refinement updates over rounds.')
    state(run, 'finished')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--job', choices=JOBS, required=True)
    ap.add_argument('--benchmark', required=True)
    ap.add_argument('--data', type=Path, default=CODE.parent / 'data' / 'rs_bench_v2')
    ap.add_argument('--runs', type=Path, default=CODE.parent / 'runs_v2')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--hours', type=float, default=1e6)
    args = ap.parse_args()
    args.data, args.runs = args.data.resolve(), args.runs.resolve()
    args.root = args.data / 'benchmarks' / args.benchmark
    if not (args.root / 'metadata.json').exists():
        ap.error(f'unknown benchmark {args.benchmark}: no {args.root}/metadata.json')
    if args.hours < 0.25:
        ap.error('--hours must be at least 0.25')
    run = args.runs / args.benchmark / args.job / (f'seed{args.seed}' if args.job not in ('source', 'gate') else '')
    run = run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    rs = run / 'RUN_STATE.json'
    if rs.exists() and json.loads(rs.read_text())['status'] in ('finished', 'not_applicable', 'not_needed'):
        print(f'== {args.job}:{args.benchmark} seed{args.seed} already {json.loads(rs.read_text())["status"]}')
        return
    try:
        {'source': job_source, 'gate': job_gate, 'snd': job_snd, 'dgle': job_dgle}.get(args.job, job_adapt)(args, run)
    except Exception as error:
        state(run, 'failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
