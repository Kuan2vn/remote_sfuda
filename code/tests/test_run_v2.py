"""rs_bench_v2 runner: dev stopping rule, PIC-ST settings for 6 and 7 classes, benchmark description."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts import run_v2


def curve(values, start=0):
    return [dict(iteration=start + 1000 * i, metrics={'miou': v}) for i, v in enumerate(values)]


class StoppingRule(unittest.TestCase):
    def test_patience_two(self):
        d = run_v2.decide(curve([.50, .55, .56, .555, .554]))
        self.assertEqual((d['iteration'], d['peak_iteration']), (4000, 2000))

    def test_no_stop_while_improving(self):
        self.assertIsNone(run_v2.decide(curve([.5 + i / 100 for i in range(8)])))

    def test_cap_without_new_peak(self):
        values = [.5 + i / 100 for i in range(9)] + [.575]  # 9000 below the 8000 peak; patience not yet met
        d = run_v2.decide(curve(values))
        self.assertEqual(d['iteration'], 9000)

    def test_rising_cap_continues_then_stops_at_first_decline(self):
        values = [.5 + i / 100 for i in range(10)]            # 9000 is a new peak
        self.assertIsNone(run_v2.decide(curve(values)))
        values += [.61, .615, .60]                            # 10k, 11k new peaks, 12k declines
        self.assertIsNone(run_v2.decide(curve(values[:12])))
        d = run_v2.decide(curve(values))
        self.assertEqual((d['iteration'], d['peak_iteration']), (12000, 11000))

    def test_policy_hard_max(self):
        self.assertEqual(run_v2.POLICY['max_updates'], 30000)


class PicstSettings(unittest.TestCase):
    def _root(self, tmp, classes):
        root = Path(tmp) / 'bench'
        root.mkdir()
        (root / 'metadata.json').write_text(json.dumps({'classes': ['c%d' % i for i in range(classes)]}))
        return root

    def test_fixed_variants_validate(self):
        from scripts.dtst_phenology import validate_phenology
        import benchmark
        for classes, tree in ((6, 3), (7, 5)):
            with tempfile.TemporaryDirectory() as tmp:
                root = self._root(tmp, classes)
                benchmark._SPEC = dict(benchmark.describe(root), num_classes=classes)
                run = Path(tmp) / 'run'
                run.mkdir()
                args = SimpleNamespace(root=root, runs=Path(tmp) / 'runs', benchmark='bench')
                for mode in ('tree', 'veg', 'c0_tree'):
                    s = json.loads(run_v2.picst_settings(args, mode, run).read_text())
                    validate_phenology(s)
                    self.assertEqual(s['tree_class'], tree)
                    self.assertEqual(s['c0_classes'][0][0], tree)
                    self.assertEqual(len(s['c0_classes']), 2 if mode == 'veg' else 1)
                    self.assertEqual(s['c1'], mode != 'c0_tree')
        benchmark._SPEC = None

    def test_gate_off_means_not_applicable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp, 6)
            gate = Path(tmp) / 'runs' / 'bench' / 'gate'
            gate.mkdir(parents=True)
            (gate / 'picst_settings.json').write_text(json.dumps({'enabled': []}))
            args = SimpleNamespace(root=root, runs=Path(tmp) / 'runs', benchmark='bench')
            self.assertIsNone(run_v2.picst_settings(args, 'full', Path(tmp)))


class Queue(unittest.TestCase):
    def test_default_queue_jobs_exist(self):
        import re
        text = (Path(__file__).resolve().parents[2] / 'run_suite_v2.sh').read_text()
        names = ' '.join(re.findall(r'^(?:main|variants)="([^"]+)"', text, re.M)).split()
        self.assertEqual(len(names), 22)
        self.assertEqual(len(set(names)), len(names))
        self.assertFalse(set(names) - set(run_v2.JOBS))
        picst = [n for n in run_v2.ADAPT if n.startswith('picst')]
        self.assertEqual(sorted(picst), sorted(n for n in names if n.startswith('picst')))


class ResumeAfterKill(unittest.TestCase):
    """A SLURM time limit or node failure kills the trainer; resubmitting must continue the same job."""
    def _stage(self, tmp, checkpoint_iteration=None, logged_to=700):
        run = Path(tmp) / 'run'
        stage = run / 'warm'
        stage.mkdir(parents=True)
        (stage / 'started.json').write_text('{}')
        (stage / 'training_history.jsonl').write_text(
            ''.join(json.dumps({'iteration': i}) + chr(10) for i in range(20, logged_to + 1, 20)))
        if checkpoint_iteration is not None:
            import torch
            torch.save({'iteration': checkpoint_iteration}, stage / 'resume.pth')
        return run, stage

    def _relaunch(self, run):
        import sys
        args = SimpleNamespace(hours=1.0)
        return run_v2.supervise(args, run, 'warm', 'train_DTST_remote.py', [sys.executable, '-c', 'pass'])

    def test_killed_before_first_checkpoint_restarts_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, stage = self._stage(tmp, None, 360)
            self.assertEqual(self._relaunch(run), 'finished')
            self.assertFalse(stage.exists())  # moved aside; the trainer starts this stage again
            self.assertEqual(len(list(run.glob('warm_killed_before_checkpoint_*'))), 1)

    def test_killed_after_checkpoint_keeps_resume_and_trims_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, stage = self._stage(tmp, 500, 700)
            self.assertEqual(self._relaunch(run), 'finished')
            self.assertTrue((stage / 'resume.pth').exists())
            its = [json.loads(l)['iteration'] for l in (stage / 'training_history.jsonl').read_text().splitlines()]
            self.assertEqual(max(its), 500)


class BenchmarkDescription(unittest.TestCase):
    def test_legacy_root_defaults(self):
        import benchmark
        with tempfile.TemporaryDirectory() as tmp:
            d = benchmark.describe(tmp)
        self.assertEqual((d['v2'], d['task'], d['num_classes'], d['has_dev']), (False, 'vh2pd', 6, False))


if __name__ == '__main__':
    unittest.main()
