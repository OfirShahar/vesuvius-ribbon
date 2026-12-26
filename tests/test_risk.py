"""Numerical checks for a frozen CPU selector, no external files needed."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
import zarr

from benchmark.risk_fit import matched
from ribbon.risk import export, features, risk, select
from ribbon.surface import read


class RiskTests(unittest.TestCase):
    def setUp(self):
        r, c = np.mgrid[:11, :13]
        self.grid = np.stack([10 + 20 * r, 30 + 0 * r, 10 + 20 * c], -1).astype("f4")
        self.vol = zarr.zeros((230, 64, 270), chunks=(64, 64, 64), dtype="u1")
        self.vol[:, 28:33, :] = 255

    def test_rigid(self):
        g = self.grid
        g[4:, 5, 1] += 7
        a, x = features(g)
        b, y = features(g[..., [1, 2, 0]] + [9, -3, 5])
        self.assertEqual(a, b)
        np.testing.assert_allclose(x, y, atol=1e-9)

    def test_prefix_and_batch(self):
        x = np.array([0, 2, -1, 3]).reshape(1, 4, 1, 1)
        m = dict(names=["a"], mean=[0], scale=[1], weights=[1], intercept=0)
        p = risk(m, ("a",), x)
        self.assertEqual(p[0, 1], p[0, 2])
        self.assertTrue((np.diff(p, axis=1) >= 0).all())
        with self.assertRaises(ValueError):
            risk(m, ("bad",), x)

    def test_exports(self):
        self.grid[6:, 4, 1] += 40
        for name, direction in [("geom", 1), ("m7", -1)]:
            with tempfile.TemporaryDirectory() as folder:
                out = Path(folder)
                count, total = export(self.grid, out, direction, name, self.vol)
                self.assertEqual(total, 72)
                target = out / "selected.tifxyz"
                saved = read(target)[::direction]
                np.testing.assert_array_equal(saved[:3], self.grid[:3])
                kept = np.isfinite(saved[3:]).all(-1)
                self.assertEqual(count, kept.sum())
                self.assertFalse((kept[1:] & ~kept[:-1]).any())
                p = tifffile.imread(target / "risk.tif")[::direction]
                self.assertTrue(np.isnan(p[:, [0, 1, -2, -1]]).all())
                np.testing.assert_allclose(p, select(self.grid, name, self.vol)[1])

    def test_partial_and_abstain(self):
        self.grid[7, 6] = np.nan
        _, scores, _ = select(self.grid, "geom")
        self.assertEqual(np.isfinite(scores).sum(), 8 * 4)
        self.grid[4, ::2] = np.nan
        result, scores, _ = select(self.grid, "geom")
        self.assertTrue(np.isnan(result[3:]).all())
        self.assertTrue(np.isnan(scores).all())
        with self.assertRaises(ValueError):
            select(self.grid, "m7")
        with self.assertRaises(ValueError):
            select(self.grid[:10], "geom")

    def test_matching_by_step(self):
        e = np.array([[[0, 15, 15], [15, 1, 7]]])
        keep = e < 10
        np.testing.assert_allclose(matched(e, keep.astype(float), keep), [[3, 2, 0]])
        np.testing.assert_allclose(matched(e, np.zeros_like(e), keep), [[3, 1, 4 / 3]])

    def test_cells_share_a_corner(self):
        from benchmark.risk_cells import summarize

        e = np.zeros((1, 3, 3))
        e[:, 1, 1] = 11
        m = np.ones_like(e, dtype=bool)
        self.assertEqual(summarize(e, m)["any_far"], 4)
        m[:, 1, 1] = False
        self.assertEqual(summarize(e, m)["cells"], 0)
