"""Probes of docs/PROBES_GENERALIZATION.md: estimator algebra, tiling, offsets, oracle relabelling, AUROC (CPU only)."""
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import benchmark
from scripts import probe_acquisition as pa
from scripts import probe_residual as pr

benchmark.set_root('/nonexistent')  # 6 ISPRS classes


class Tiling(unittest.TestCase):
    def test_positions_match_prepare_benchmarks(self):
        self.assertEqual(len(pa.positions(6000)), 12)
        self.assertEqual(pa.positions(6000)[-1], 5488)
        self.assertEqual(pa.positions(1024), [0, 512])
        self.assertEqual(pa.positions(300), [0])

    def test_chip_names(self):
        self.assertEqual(pa.chip_position('chips/pd/irrg/2_13_0_1024.png'), ('2_13', 0, 1024))
        self.assertEqual(pa.chip_position(Path('chips/vh/irrg/2_512_0.png')), ('2', 512, 0))
        with self.assertRaises(ValueError):
            pa.chip_position('nochip.png')

    def test_tiles_are_rebuilt_exactly_from_overlapping_chips(self):
        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, (10, 14, 3), dtype=np.uint8)
        label = rng.integers(0, 6, (10, 14)).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for y, x in itertools.product(pa.positions(10, 4, 4), pa.positions(14, 4, 4)):
                ip, lp = Path(tmp) / f'7_1_{x}_{y}.png', Path(tmp) / f'7_1_{x}_{y}_label.png'
                Image.fromarray(image[y:y + 4, x:x + 4]).save(ip)
                Image.fromarray(label[y:y + 4, x:x + 4], mode='L').save(lp)
                rows.append((ip, lp))
            (uid, parts), = pa.units(rows, 'tiles')
            self.assertEqual(uid, '7_1')
            got_image, got_label = pa.load_unit(parts)
            np.testing.assert_array_equal(got_image, image)
            np.testing.assert_array_equal(got_label, label.astype(np.int64))
            self.assertEqual(len(pa.units(rows, 'chips')), len(rows))
            with self.assertRaises(ValueError):  # a missing interior chip leaves a hole
                pa.load_unit([p for p in parts if (p[0], p[1]) != (4, 4)])

    def test_sliding_windows_equal_a_direct_pass_for_a_pointwise_model(self):
        torch.manual_seed(0)
        conv = torch.nn.Conv2d(3, 6, 1)
        t = torch.randn(1, 3, 700, 600)
        with torch.no_grad():
            self.assertTrue(torch.allclose(pa.infer(conv, t), conv(t), atol=1e-5))

    def test_gate_sample_is_picst_gates(self):
        rows = list(range(1000))
        self.assertEqual(pa.uniform(rows, 240, True), rows[::4][:240])
        spread = pa.uniform(rows, 240, False)
        self.assertEqual((len(spread), spread[0], spread[-1]), (240, 0, 999))


class Estimator(unittest.TestCase):
    margins = np.array([-3.0, -1.5, -0.5, 1.0])
    drops = [np.array([-2.0, -2.0, -2.0])]   # the tree margin falls by 2 under the leaf-off edit
    rand = [np.array([-0.5, -0.5, -0.5])]

    def test_target_leaf_off_reproduces_v3(self):  # s = -1: Delta = delta_hat of picst_gate.py
        r = pa.summarise_estimate(self.drops, self.rand, self.margins, -1)
        self.assertEqual((r['D'], r['Delta'], r['Delta_rand']), (-2.0, 2.0, 0.5))
        self.assertEqual((r['pi_star'], r['pi_rand']), (0.75, 0.25))

    def test_target_leaf_on_gives_a_ceiling_when_the_edit_lowers_the_margin(self):
        r = pa.summarise_estimate(self.drops, self.rand, self.margins, 1)
        self.assertEqual((r['Delta'], r['pi_star']), (-2.0, 0.0))

    def test_same_season_abstains(self):
        r = pa.summarise_estimate(self.drops, self.rand, self.margins, 0)
        self.assertEqual((r['D'], r['Delta'], r['pi_star']), (-2.0, 0, 0.25))
        self.assertIsNone(pa.summarise_estimate([], [], self.margins, -1)['D'])

    def test_bounded_offset(self):
        m = np.arange(-50, 50, dtype=float)
        b = pa.bounded_offset(m, 0.8, 60)
        self.assertAlmostEqual(np.mean(m + b > 0), 0.8, delta=0.011)
        self.assertEqual(pa.bounded_offset(m, 0.8, 10), 10)          # capped at Delta
        b = pa.bounded_offset(m, 0.2, -60)
        self.assertLess(b, 0); self.assertAlmostEqual(np.mean(m + b > 0), 0.2, delta=0.011)
        self.assertEqual(pa.bounded_offset(m, 0.2, 60), 0)           # a floor never lowers the class
        self.assertEqual(pa.bounded_offset(m, 0.9, 0), 0)

    def test_closure(self):
        self.assertEqual(pa.closure(0.4, 0.2, 0.4), 1.0)
        self.assertEqual(pa.closure(0.2, 0.2, 0.4), 0.0)
        self.assertAlmostEqual(pa.closure(0.1, 0.2, 0.4), -1.0)
        self.assertIsNone(pa.closure(0.3, 0.4, 0.4))

    def test_offset_confusion_equals_argmax_with_the_offset(self):
        g = torch.Generator().manual_seed(1)
        z, y = torch.randn(6, 2000, generator=g), torch.randint(0, 6, (2000,), generator=g)
        for b, mat in zip((-1.0, 0.0, 0.7), pa.offset_confusion(z, y, 3, (-1.0, 0.0, 0.7))):
            zz = z.clone(); zz[3] += b
            ref = torch.bincount(y * 6 + zz.argmax(0), minlength=36).reshape(6, 6).numpy()
            np.testing.assert_array_equal(mat, ref)

    def test_miou_skips_empty_classes(self):
        mat = np.diag([10, 0, 5]); mat[0, 2] = 5
        self.assertAlmostEqual(pa.miou_of(mat)[0], (10 / 15 + 5 / 10) / 2 * 100)


class Residual(unittest.TestCase):
    def test_cross_fitted_relabelling(self):
        base = np.array([[50, 0, 0], [20, 30, 0], [10, 0, 40]])   # true x predicted; class 0 absorbs
        counts = np.zeros((2, 2, 3), np.int64)
        counts[0, 0] = [25, 2, 1]; counts[0, 1] = [0, 8, 4]       # half 0
        counts[1, 0] = [25, 3, 1]; counts[1, 1] = [0, 7, 4]       # half 1: cluster 1 is mostly class 1
        new = pr.relabel(base, counts, 0)
        self.assertEqual(new.sum(), base.sum())
        np.testing.assert_array_equal(new[:, 1], base[:, 1] + counts[0, 1] + counts[1, 1])
        np.testing.assert_array_equal(new[:, 0], base[:, 0] - counts[0, 1] - counts[1, 1])

    def test_auroc_matches_pair_counting_with_ties(self):
        rng = np.random.default_rng(0)
        s, pos = rng.integers(0, 5, 200).astype(float), rng.random(200) < 0.3
        pairs = [(a > b) + 0.5 * (a == b) for a in s[pos] for b in s[~pos]]
        self.assertAlmostEqual(pr.auroc(s, pos), float(np.mean(pairs)))
        self.assertEqual(pr.auroc(np.array([0., 1.]), np.array([False, True])), 1.0)
        self.assertIsNone(pr.auroc(np.array([0., 1.]), np.array([True, True])))

    def test_kmeans_finds_separated_blobs(self):
        g = torch.Generator().manual_seed(0)
        centres = torch.tensor([[0., 0.], [10., 0.], [0., 10.]])
        x = torch.cat([c + 0.1 * torch.randn(100, 2, generator=g) for c in centres])
        found = pr.kmeans(x, 3)
        self.assertLess(torch.cdist(centres, found).min(1).values.max().item(), 0.2)

    def test_image_halves_keep_chips_of_one_image_together(self):
        self.assertEqual(pr.image_half('chips/loveda/urban_val/image/3514_0_0.png'),
                         pr.image_half('chips/loveda/urban_val/image/3514_512_512.png'))
        self.assertIn(pr.image_half('x/42_0_0.png'), (0, 1))

    def test_null_descriptor_shape(self):
        self.assertEqual(tuple(pr.null_descriptor(torch.zeros(1, 3, 16, 16)).shape), (1, 6, 4, 4))


if __name__ == '__main__':
    unittest.main()
