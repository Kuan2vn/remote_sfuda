#!/usr/bin/env python3
"""Collect the rs_bench_v2 results into results_v2/ and results_v2.zip (small: no checkpoints) to send back.

  python collect_results.py            # reads ./runs_v2, writes ./results_v2/ and ./results_v2.zip

results_v2/summary.md, one table per benchmark: test mIoU at the dev-selected checkpoint and at the last evaluation
(mean +- std over finished seeds), the dev mIoU that selected it, and the status of every run (unfinished runs
show their curve so far). Per run it copies report/*, RUN_STATE.json and, for the gate, gate.json.
"""
import argparse
import json
import shutil
import statistics
import zipfile
from pathlib import Path


def load(path):
    return json.loads(path.read_text()) if path.is_file() else None


def curve(run):
    for stage in ('warm', 'snd'):
        path = run / stage / 'evaluation_curve.jsonl'
        if path.is_file():
            return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return []


def fmt(values):
    values = [v for v in values if v is not None]
    if not values:
        return ''
    if len(values) == 1:
        return f'{values[0]:.2f}'
    return f'{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f} (n={len(values)})'


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', type=Path, default=here / 'runs_v2')
    ap.add_argument('--out', type=Path, default=here / 'results_v2')
    a = ap.parse_args()
    shutil.rmtree(a.out, ignore_errors=True)
    a.out.mkdir(parents=True)
    lines = ['# rs_bench_v2 results', '',
             'Test = official target test split; the checkpoint is selected on the labelled target dev split.', '']
    for bench in sorted(p for p in a.runs.glob('*') if p.is_dir()):
        lines += [f'## {bench.name}', '']
        gate = load(bench / 'gate' / 'gate.json')
        if gate:
            lines += [f"Gate G: enabled = {gate['enabled'] or 'none'}; dev gains = "
                      + ', '.join(f'{k} {v:+.2f}' for k, v in gate['gain'].items()), '']
            (a.out / bench.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(bench / 'gate' / 'gate.json', a.out / bench.name / 'gate.json')
        lines += ['| method | status per seed | test mIoU @dev-selected | test mIoU last | dev mIoU @selected |',
                  '|---|---|---|---|---|']
        for job in sorted(p for p in bench.glob('*') if p.is_dir() and p.name not in ('gate', 'source')):
            selected, last, dev, status = [], [], [], []
            for run in sorted(job.glob('seed*')):
                state = load(run / 'RUN_STATE.json') or {}
                report = load(run / 'report' / 'peak_and_endpoint.json')
                if report and state.get('status') == 'finished':
                    selected.append(report['dev_selected'].get('test_miou'))
                    last.append(report['last'].get('test_miou'))
                    dev.append(report['dev_selected']['dev_miou'])
                    status.append(f"{run.name}: finished")
                else:
                    points = curve(run)
                    note = state.get('status', 'not started')
                    if points:
                        best = max(points, key=lambda p: p['metrics']['miou'])
                        test = best.get('metrics_test') or {}
                        note += f" (it {points[-1]['iteration']}, so far test {100 * test.get('miou', float('nan')):.2f})"
                    status.append(f'{run.name}: {note}')
                dest = a.out / bench.name / job.name / run.name
                for rel in ('report/PEAK_AND_ENDPOINT.md', 'report/peak_and_endpoint.json', 'RUN_STATE.json'):
                    if (run / rel).is_file():
                        dest.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(run / rel, dest / Path(rel).name)
            lines.append(f"| {job.name} | {'; '.join(status)} | {fmt(selected)} | {fmt(last)} | {fmt(dev)} |")
        lines.append('')
    (a.out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with zipfile.ZipFile(here / 'results_v2.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(a.out.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(a.out.parent))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
