"""The queue behind run_all.sh: the 99 training runs of docs/EXPERIMENTS_V3.md, section 7, that the paper needs (47, and 52
added after those were read). What has finished in runs_v3/ is skipped. The earlier runs and the rest of the suite run only if they are asked for.

  python code/scripts/queue_v3.py            work through these runs on this GPU until nothing is left to do
  python code/scripts/queue_v3.py --list     show them and their state (with --only . all jobs of the suite)
  V3_ONLY=needed bash run_all.sh             only the images and the 19 most important of the last 37 runs (also: sbatch run_alice.sbatch needed)
  V3_ONLY=figures bash run_all.sh            no training: images, curves, metrics and the best checkpoint of all finished runs
  V3_ONLY='love2vh/dtst' bash run_all.sh     instead of these, every job of the suite whose "<block> <name>" matches
                                             this regular expression

Several SLURM jobs may work on the same folder: each takes the next free job. A job that was cut off (time limit, node
failure) is taken over after 30 minutes without a sign of life and resumes from its last checkpoint. A job that fails is
reported, left for the next submission, and the queue goes on. results_v3.zip is refreshed after every job.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from scripts.final_form import (CONFIRM, FOURTH, FOURTH_PARTS, INVERSE_GSD, ISPRS, LARGE_GAP, METHOD, PARTS, WEIGHT_FROM_1,  # noqa: E402
                                WEIGHT_FROM_1_NO_GSD, shown_models)

CORE, READER, SETTLE, PAPER, EXTRA = 'core', 'reader', 'settle', 'paper', 'extra'
FIGURES = 'figures'  # images and a checkpoint for the paper; PAPER, FIGURES and EXTRA run by default
HOSTS = ('dtst', 's3t', 'stable_st')
# The two candidates for the use of the restored look -> the pairs of benchmark and host that decide on them, most decisive
# first. vh2pd_irrg/dtst/source_reader has run in the core.
CANDIDATES = {
    'source_reader': (('pd2vh_irrg', 'dtst'), ('vh2pd_rgb', 'stable_st'), ('vh2pd_rgb', 'dtst'), ('vh2pd_irrg', 'dtst')),
    'decay': (('vh2pd_irrg', 'dtst'), ('pd2vh_irrg', 'dtst'))}
# The runs that fix the form of the method (seed 1, DT-ST): variant of `decay` -> the benchmarks where it is compared with it
NO_SEASON = 'decay_gsd_bands'
VARIANTS = {
    'decay_nir': ('vh2pd_rgb', 'pd2vh_irrg', 'vh2pd_irrg'), NO_SEASON: ('vh2pd_irrg', 'pd2vh_irrg'),
    'decay_from_1': ('love2pd', 'vh2pd_rgb'), 'decay_tta': ('vh2pd_irrg', 'pd2vh_irrg')}
DIFFERENT = ('vh2pd_rgb', 'vh2pd_irrg', 'pd2vh_irrg', 'love2pd', 'love2vh', 'pdrgb2vh')  # source and target differ
SOURCE_TASK = {'vh2pd_rgb': 'vh2pd', 'vh2pd_irrg': 'vh2pd', 'love2pd': 'loveda_r2u', 'love2vh': 'loveda_r2u'}
FACTORIAL = ('gsd', 'bands', 'season', 'gsd_bands', 'gsd_season', 'bands_season')
# What the core trains besides the pairs of host and PIC-ST, and on which benchmarks (DT-ST host)
ENSEMBLE = ('vh2pd_irrg', 'pd2vh_irrg')  # the generic TTA teacher
RIVALS = {  # other uses of the restored image, where they have their best chance
    'aligned': ('love2pd', 'vh2pd_irrg'), 'restored_only': ('love2pd',), 'source_reader': ('vh2pd_irrg',)}
WITHOUT = {  # operator -> the arm that is PIC-ST without it
    'gsd': ('bands_season', ENSEMBLE), 'season': ('gsd_bands', ENSEMBLE), 'bands': ('gsd_season', ('vh2pd_rgb',))}
USE = ('restored_only', 'aligned', 'source_reader', 'season_both', 'season_native')
ABLATION = {  # DT-ST host; host, picst and (for the first three) tta run in the earlier blocks
    'vh2pd_rgb': ('reversed', 'picst_v2', *FACTORIAL, *USE, 'visible_kept'),
    'vh2pd_irrg': ('reversed', 'picst_v2', *FACTORIAL, *USE),
    'pd2vh_irrg': ('reversed', *FACTORIAL, *(a for a in USE if a != 'aligned')),
    'love2pd': ('tta', 'gsd', 'season', 'restored_only', 'aligned'),
    'love2vh': ('tta', 'gsd', 'bands', 'restored_only', 'aligned')}
NEEDED = 'needed'  # V3_ONLY=needed: only the first list of last_runs(), and the images
STALE, BEAT, WAIT, MAX_WAIT = 1800, 60, 300, 7200  # seconds


def last_runs():
    """(needed, more): the last runs of the paper as (benchmark, host, arm, seed), each list in order of priority. `needed`
    fills the empty cells of the tables and gives DT-ST its three seeds everywhere; `more` makes the results firmer."""
    pair = ('host', METHOD[FOURTH])
    needed = [(FOURTH, host, arm, 1) for host in ('s3t', 'stable_st') for arm in pair]          # main table, the fourth pair
    needed += [(FOURTH, 'prosfda', 'host', 1)]
    needed += [(b, host, WEIGHT_FROM_1, 1) for host in ('s3t', 'stable_st') for b in LARGE_GAP]  # table of the large GSD gap
    needed += [(b, 'prosfda', 'host', 1) for b in LARGE_GAP]
    needed += [(FOURTH, 'dtst', arm, 1) for arm in FOURTH_PARTS.values()]                       # ablation table
    needed += [(FOURTH, 'dtst', arm, seed) for seed in (2, 3) for arm in pair]                  # seeds of the main host
    more = [(b, 's3t', arm, seed) for seed in (2, 3) for b in ('pd2vh_irrg', FOURTH, 'vh2pd_rgb', 'vh2pd_irrg')
            for arm in ('host', METHOD[b])]                                                     # seeds of a second host
    more += [(b, 'dtst', WEIGHT_FROM_1_NO_GSD, 1) for b in LARGE_GAP]                           # does GSD carry gain there?
    return needed, more


def build():
    """[(block, name, needs)], the core first; needs = the source task whose model the job reads (None for a source job)."""
    jobs = {}

    def add(block, name, needs):
        jobs.setdefault(name, (block, name, needs))  # a job of the core is not repeated in a later block

    def run(block, benchmark, host, arm='host', seed=1):
        add(block, f'{benchmark}/{host}/{arm}/seed{seed}', SOURCE_TASK.get(benchmark, benchmark))

    def looks(block, benchmark):
        add(block, f'looks/{benchmark}', SOURCE_TASK.get(benchmark, benchmark))

    def source(block, benchmark):
        add(block, f'source/{benchmark}', None)

    def probe(block, name, benchmark):
        add(block, f'probe/{name}', SOURCE_TASK.get(benchmark, benchmark))

    def pair(block, benchmark, host):
        for arm in ('host', 'picst'):
            run(block, benchmark, host, arm)

    for b in ('vh2pd_irrg', 'vh2pd_rgb'):           # The core. Label quality on the frozen source model (no training)
        looks(CORE, b)
    for b in ('vh2pd_irrg', 'vh2pd_rgb'):           # does it work?
        pair(CORE, b, 'dtst')
    source(CORE, 'loveda_r2u')                       # with another source dataset (its model exists since the v2 suite)?
    looks(CORE, 'love2pd')
    pair(CORE, 'love2pd', 'dtst')
    source(CORE, 'pd2vh_irrg')                       # in the opposite direction?
    looks(CORE, 'pd2vh_irrg')
    pair(CORE, 'pd2vh_irrg', 'dtst')
    pair(CORE, 'vh2pd_rgb', 'stable_st')             # on another host?
    # more than an ensemble of views? is another use of the restored image better? which operator is needed?
    for arm, benchmarks in (('tta', ENSEMBLE), *RIVALS.items(), *WITHOUT.values()):
        for b in benchmarks:
            run(CORE, b, 'dtst', arm)

    for arm, pairs in CANDIDATES.items():            # After the core: who reads the restored look, and for how long?
        for b, host in pairs:
            run(READER, b, host, arm)
    for b in ('vh2pd_rgb', 'love2pd'):               # `decay` on the other benchmarks of the core, and its variants
        run(SETTLE, b, 'dtst', 'decay')
    for arm, benchmarks in VARIANTS.items():
        for b in benchmarks:
            run(SETTLE, b, 'dtst', arm)
    run(SETTLE, 'vh2pd_rgb', 'stable_st', 'decay')   # on another host?

    source(PAPER, 'pdrgb2vh')                        # The runs of the paper. 1. two benchmarks that nobody has read
    for b in CONFIRM:
        looks(PAPER, b)
        for arm in ('host', METHOD[b]):
            run(PAPER, b, 'dtst', arm)
    for host in ('s3t', 'stable_st'):                # 2. the other two hosts
        for b in ISPRS:
            for arm in ('host', METHOD[b]):
                run(PAPER, b, host, arm)
    for part in PARTS.values():                      # 3. the method without one of its parts
        for b, arm in part.items():
            run(PAPER, b, 'dtst', arm)
    run(PAPER, 'love2vh', 'dtst', 'decay_from_1')    # 4. does a large GSD gap ask for more weight?
    for seed in (2, 3):                              # 5. seeds
        for b in ISPRS:
            for arm in ('host', METHOD[b]):
                run(PAPER, b, 'dtst', arm, seed)
    for host in ('prosfda', 'stcgn'):                # 6. other SFDA methods
        for b in ISPRS:
            run(PAPER, b, host)

    for b in ('vh2pd_rgb', 'vh2pd_irrg', 'pd2vh_irrg', *LARGE_GAP, FOURTH):  # images: wait for the runs they show, no training
        add(FIGURES, f'figures/{b}', SOURCE_TASK.get(b, b))

    for b in ISPRS:                                  # Added after these were read. 1. the right GSD factor, or any other?
        run(EXTRA, b, 'dtst', INVERSE_GSD)
    for host in ('s3t', 'stable_st'):                # 2. the other hosts across a large GSD gap
        for b in LARGE_GAP:
            run(EXTRA, b, host)
    for seed in (2, 3):                              # 3. seeds of the weight from 1 across a large GSD gap
        for b in LARGE_GAP:
            for arm in ('host', WEIGHT_FROM_1):
                run(EXTRA, b, 'dtst', arm, seed)
    for runs in last_runs():                         # 4. the last 37, most important first
        for benchmark, host, arm, seed in runs:
            run(EXTRA, benchmark, host, arm, seed)

    # On hold: the rest of the suite
    for b in ('vh2pd_rgb', 'vh2pd_irrg'):           # 1. does it work, and is it more than an ensemble of views?
        looks('1-decide', b)
    for b in ('vh2pd_rgb', 'vh2pd_irrg'):
        for arm in ('host', 'picst', 'tta'):
            run('1-decide', b, 'dtst', arm)
    source('2-cross', 'loveda_r2u')                  # 2. another source dataset, larger acquisition gaps
    for b in ('love2pd', 'love2vh'):
        looks('2-cross', b)
        for arm in ('host', 'picst'):
            run('2-cross', b, 'dtst', arm)
    for name, b in (('ea_vh2pd_irrg', 'vh2pd_irrg'), ('ea_vh2pd_rgb', 'vh2pd_rgb'), ('ea_loveda_r2u', 'loveda_r2u'),
                    ('eb_vh2pd_irrg_native', 'vh2pd_irrg'), ('eb_vh2pd_irrg_gsd', 'vh2pd_irrg'),
                    ('eb_vh2pd_rgb_native', 'vh2pd_rgb'), ('eb_vh2pd_rgb_gsd', 'vh2pd_rgb'), ('ed_loveda_r2u', 'loveda_r2u')):
        probe('3-probes', name, b)                   # 3. docs/PROBES_GENERALIZATION.md; skipped where already done
    source('4-reverse', 'pd2vh_irrg')                # 4. the opposite direction
    looks('4-reverse', 'pd2vh_irrg')
    for arm in ('host', 'picst', 'tta'):
        run('4-reverse', 'pd2vh_irrg', 'dtst', arm)
    for name in ('ea_pd2vh_irrg', 'eb_pd2vh_irrg_native', 'eb_pd2vh_irrg_gsd'):
        probe('4-reverse', name, 'pd2vh_irrg')
    for b in DIFFERENT[:5]:                          # 5. main table: the other two hosts
        for host in HOSTS[1:]:
            for arm in ('host', 'picst'):
                run('5-hosts', b, host, arm)
    for arm in ('tta', *ABLATION['vh2pd_rgb']):      # 6. where does the gain come from? arm by arm over the benchmarks
        for b, arms in ABLATION.items():
            if arm in arms:
                run('6-ablation', b, 'dtst', arm)
    source('7-rgb-reverse', 'pdrgb2vh')              # 7. main table: the sixth benchmark
    looks('7-rgb-reverse', 'pdrgb2vh')
    for host in HOSTS:
        for arm in ('host', 'picst'):
            run('7-rgb-reverse', 'pdrgb2vh', host, arm)
    for host in HOSTS:                               # 8. main table: same acquisition, PIC-ST is its host
        run('8-same', 'loveda_r2u', host)
    for host in ('prosfda', 'stcgn'):                # 9. main table: other SFDA methods
        for b in (*DIFFERENT, 'loveda_r2u'):
            run('9-baselines', b, host)
    for host in HOSTS:                               # 10. seeds 2 and 3 of every main-table pair
        for seed in (2, 3):
            for b in DIFFERENT:
                for arm in ('host', 'picst'):
                    run('10-seeds', b, host, arm, seed)
    for b in (*DIFFERENT, 'loveda_r2u'):             # 11. main table: SND (29000 updates per run)
        run('11-snd', b, 'snd')
    return list(jobs.values())


PROBES = {  # name -> script and arguments, exactly as in the queue of 2026-12-22 (docs/PROBES_GENERALIZATION.md)
    'ea_vh2pd_irrg': ('vh2pd_irrg', 'probe_acquisition.py', '--sign', '-1', '--gate-json', 'GATE'),
    'ea_vh2pd_rgb': ('vh2pd_rgb', 'probe_acquisition.py', '--sign', '-1', '--gate-json', 'GATE'),
    'ea_loveda_r2u': ('loveda_r2u', 'probe_acquisition.py', '--sign', '0'),
    'eb_vh2pd_irrg_native': ('vh2pd_irrg', 'probe_acquisition.py', '--sign', '-1', '--unit', 'tiles', '--scale', '1'),
    'eb_vh2pd_irrg_gsd': ('vh2pd_irrg', 'probe_acquisition.py', '--sign', '-1', '--unit', 'tiles', '--scale', '0.5555556'),
    'eb_vh2pd_rgb_native': ('vh2pd_rgb', 'probe_acquisition.py', '--sign', '-1', '--unit', 'tiles', '--scale', '1'),
    'eb_vh2pd_rgb_gsd': ('vh2pd_rgb', 'probe_acquisition.py', '--sign', '-1', '--unit', 'tiles', '--scale', '0.5555556'),
    'ed_loveda_r2u': ('loveda_r2u', 'probe_residual.py'),
    'ea_pd2vh_irrg': ('pd2vh_irrg', 'probe_acquisition.py', '--sign', '1'),
    'eb_pd2vh_irrg_native': ('pd2vh_irrg', 'probe_acquisition.py', '--sign', '1', '--unit', 'tiles', '--scale', '1'),
    'eb_pd2vh_irrg_gsd': ('pd2vh_irrg', 'probe_acquisition.py', '--sign', '1', '--unit', 'tiles', '--scale', '1.8')}


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def selected(only=''):
    """The jobs of this call: the most important ones (`needed`), those that match `only`, or the blocks PAPER and EXTRA with the source models they read."""
    jobs = build()
    if only == NEEDED:
        names = {f'{b}/{host}/{arm}/seed{seed}' for b, host, arm, seed in last_runs()[0]}
        names |= {name for block, name, _ in jobs if block == FIGURES}
        names |= {f'source/{needs}' for _, name, needs in jobs if name in names}
        return [j for j in jobs if j[1] in names]
    if only:
        return [j for j in jobs if re.search(only, f'{j[0]} {j[1]}')]
    sources = {f'source/{needs}' for block, _, needs in jobs if block in (PAPER, FIGURES, EXTRA)}
    return [j for j in jobs if j[0] in (PAPER, FIGURES, EXTRA) or j[1] in sources]


class Queue:
    def __init__(self, data, runs, sources, probes):
        self.data, self.runs, self.sources, self.probes = data, runs, sources, probes
        self.claims = runs / '.claims'

    def source(self, task):
        """(path of the source model, finished?)"""
        if task == 'vh2pd':
            path = self.data.parent / 'source_40000.pth'
            path = path if path.exists() else self.data / 'source_40000.pth'
            return path, path.exists()
        path = self.sources / task / 'source' / 'last.pth'
        return path, path.exists() and bool(read_json(path.with_name('source_training_report.json')).get('completed'))

    def status(self, name):
        kind, _, rest = name.partition('/')
        if kind == 'source':
            return 'finished' if self.source(rest)[1] else 'open'
        if kind == 'looks':
            return 'finished' if (self.runs / name / 'looks.json').exists() else 'open'
        if kind == 'figures':
            drawn = read_json(self.runs / name / 'figures.json').get('runs')  # drawn again if there is a better seed or another method
            return 'finished' if drawn and shown_models(rest, self.runs) in (drawn, {}) else 'open'
        if kind == 'probe':
            return 'finished' if any((self.probes / rest / f).exists() for f in ('probe.json', 'residual.json')) else 'open'
        return read_json(self.runs / name / 'RUN_STATE.json').get('status', 'open')

    def done(self, name):
        return self.status(name) in ('finished', 'not_applicable')

    def ready(self, name):
        """Images need the finished runs that they show; every other job only its source model."""
        kind, _, rest = name.partition('/')
        if kind != 'figures':
            return True
        return bool(shown_models(rest, self.runs))

    def command(self, name):
        kind, _, rest = name.partition('/')
        scripts, py = CODE / 'scripts', [sys.executable, '-u']
        if kind == 'source':
            return py + [str(scripts / 'run_v2.py'), '--job', 'source', '--benchmark', rest, '--data', str(self.data),
                         '--runs', str(self.sources)]
        if kind == 'looks':
            task = SOURCE_TASK.get(rest, rest)
            return py + [str(scripts / 'evaluate_looks.py'), '--data-root', str(self.data / 'benchmarks' / rest),
                         '--checkpoint', str(self.source(task)[0]), '--output', str(self.runs / name), '--arms', 'all']
        if kind == 'figures':
            return py + [str(scripts / 'export_figures.py'), '--benchmark', rest, '--output', str(self.runs / name),
                         '--data', str(self.data), '--runs', str(self.runs), '--sources', str(self.sources)]
        if kind == 'probe':
            benchmark, script, *extra = PROBES[rest]
            extra = [str(self.sources / benchmark / 'gate' / 'gate.json') if e == 'GATE' else e for e in extra]
            return py + [str(scripts / script), '--data-root', str(self.data / 'benchmarks' / benchmark), '--source',
                         str(self.source(SOURCE_TASK.get(benchmark, benchmark))[0]), '--output', str(self.probes / rest), *extra]
        benchmark, host, arm, seed = name.split('/')
        return py + [str(scripts / 'run_v3.py'), '--benchmark', benchmark, '--host', host, '--arm', arm, '--seed',
                     seed.removeprefix('seed'), '--data', str(self.data), '--runs', str(self.runs), '--sources', str(self.sources)]

    def elsewhere(self, name):
        """Is a program that knows no claims (an older or a private queue) working on this one?"""
        kind, _, rest = name.partition('/')
        if kind == 'source':  # it saves its checkpoint every 500 steps
            path = self.source(rest)[0]
            return path.exists() and self.clock() - path.stat().st_mtime < STALE
        if kind == 'probe':   # it holds probes_v2/.lock while it runs
            return not lock_free(self.probes / '.lock')
        if kind in ('looks', 'figures'):
            return False
        written = []          # a training run writes its log at every update and a checkpoint every 500
        for path in (self.runs / name).glob('*/*'):
            try:
                written.append(path.stat().st_mtime)
            except FileNotFoundError:
                pass          # deleted since the listing
        return bool(written) and self.clock() - max(written) < STALE

    def clock(self):
        """Now, by the clock of the file system that also stamps the claims."""
        self.claims.mkdir(parents=True, exist_ok=True)
        tick = self.claims / f'.clock-{uuid.uuid4().hex}'
        tick.touch()
        try:
            return tick.stat().st_mtime
        finally:
            tick.unlink()


def lock_free(path):
    try:
        import fcntl
    except ImportError:
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False


class Claim:
    """One worker per job: a folder that only one worker can create, with a file touched every minute while it works."""

    def __init__(self, queue, name):
        self.queue, self.path, self.stop = queue, queue.claims / name.replace('/', '__'), threading.Event()

    def age(self):
        beat = self.path / 'beat'
        try:
            return self.queue.clock() - (beat if beat.exists() else self.path).stat().st_mtime
        except FileNotFoundError:
            return 0

    def take(self):
        self.queue.claims.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            if self.age() < STALE:
                return False
            old = self.path.with_name(f'.stale-{uuid.uuid4().hex}')
            try:
                self.path.rename(old)  # only one of several workers succeeds
            except OSError:
                return False
            shutil.rmtree(old, ignore_errors=True)
        try:
            self.path.mkdir()
        except FileExistsError:
            return False
        (self.path / 'beat').touch()
        (self.path / 'owner.json').write_text(json.dumps(dict(slurm_job=os.environ.get('SLURM_JOB_ID'), pid=os.getpid())))
        threading.Thread(target=self._beat, daemon=True).start()
        return True

    def _beat(self):
        while not self.stop.wait(BEAT):
            try:
                (self.path / 'beat').touch()
            except OSError:
                pass

    def release(self):
        self.stop.set()
        shutil.rmtree(self.path, ignore_errors=True)


def say(text):
    print(f"== {datetime.datetime.now():%F %T} {text}", flush=True)


def execute(command, log):
    """Run one job; whatever ends this worker also ends the job's processes, so that none stays on the GPU."""
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(CODE))
    with log.open('a', encoding='utf-8') as stream:
        child = subprocess.Popen(command, cwd=CODE, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=os.name == 'posix')
        try:
            return child.wait()
        finally:
            if child.poll() is None:
                if os.name == 'posix':
                    os.killpg(child.pid, signal.SIGTERM)
                else:
                    child.kill()
                child.wait()


def work(queue, jobs, refresh):
    failed, waited = set(), 0
    while True:
        ran = busy = False
        for block, name, needs in jobs:
            if name in failed or queue.done(name) or (needs and not queue.source(needs)[1]) or not queue.ready(name):
                continue
            claim = Claim(queue, name)
            if queue.elsewhere(name) or not claim.take():
                busy = True
                continue
            try:
                if not queue.done(name):
                    kind = name.partition('/')[0]
                    log = (queue.probes / f"{name.partition('/')[2]}.log" if kind == 'probe' else
                           queue.runs / 'logs' / f"{name.replace('/', '__')}.log")
                    say(f'start {block} {name}')
                    code = execute(queue.command(name), log)
                    if queue.done(name):
                        say(f'done  {block} {name} {queue.status(name)}')
                    else:
                        failed.add(name)
                        tail = log.read_text(encoding='utf-8', errors='replace').splitlines()[-5:]
                        say(f'FAILED {block} {name} (exit {code}); see {log}\n   ' + '\n   '.join(tail))
            finally:
                claim.release()
            refresh()
            ran = True
            break  # start again from the top: a finished source model opens jobs of a higher priority
        if ran:
            waited = 0
        elif busy and waited < MAX_WAIT:
            time.sleep(WAIT)
            waited += WAIT
        else:
            return failed


def main():
    root = CODE.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=root / 'data' / 'rs_bench_v2')
    ap.add_argument('--runs', type=Path, default=root / 'runs_v3')
    ap.add_argument('--sources', type=Path, default=root / 'runs_v2')
    ap.add_argument('--probes', type=Path, default=root / 'probes_v2')
    ap.add_argument('--only', default=os.environ.get('V3_ONLY', ''))
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    queue = Queue(*(p.resolve() for p in (a.data, a.runs, a.sources, a.probes)))
    jobs = selected(a.only)
    if a.list:
        for block, name, _ in jobs:
            running = queue.status(name) != 'finished' and (queue.claims / name.replace('/', '__')).exists()
            print(f"{'running' if running else queue.status(name):15s} {block:14s} {name}")
        if not a.only:
            print(f'({len(build()) - len(jobs)} more jobs do not run now: --list --only . shows them)')
        return
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    from scripts.collect_v3 import collect
    from scripts.prepare_cross import build as prepare
    prepare(queue.data)

    def refresh():
        try:
            collect(queue.runs, queue.data, queue.probes, queue.runs.parent / 'results_v3')
        except Exception as error:  # a table must never stop the experiments
            say(f'results_v3.zip not refreshed: {type(error).__name__}: {error}')

    say(f'{sum(queue.done(n) for _, n, _ in jobs)} of {len(jobs)} jobs are finished')
    failed = work(queue, jobs, refresh)
    refresh()
    left = [n for _, n, _ in jobs if not queue.done(n)]
    say(f'nothing more to do here; {len(left)} jobs left ({len(failed)} failed in this session): {" ".join(left[:20])}')
    say(f'send {queue.runs.parent / "results_v3.zip"}')


if __name__ == '__main__':
    main()
