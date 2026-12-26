"""Numerical tests for the continuous evaluation, independent of scan data."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from benchmark.wide import check_reads
from benchmark.wide_score import stats, areas, validate
from benchmark.wide_views import section


class TestWide(unittest.TestCase):
    def setUp(self):
        r, c = np.mgrid[:3, :5]
        ref = np.stack([r * 2, c * 3, np.zeros_like(r)], -1)
        self.w = areas(ref, 1000)
        self.valid = np.ones((3, 5), bool)

    def test_area_and_components(self):
        np.testing.assert_allclose(self.w, 6.0)
        e = np.zeros((3, 5))
        e[1:, 2] = 12
        m = stats(e, self.valid, self.w)
        self.assertEqual(m["kept_mm2"], 48.0)
        self.assertEqual(m["far_mm2"], 24.0)
        self.assertEqual(m["close_mm2"], 24.0)
        self.assertEqual(m["largest_close_mm2"], 12.0)
        self.assertEqual(m["max_close_run"], 3)
        self.assertEqual(m["full_close_columns"], 4)

    def test_no_restart_or_missing_penalty(self):
        e = np.zeros((3, 5))
        e[0] = 4
        e[1, 2] = np.inf
        m = stats(e, self.valid, self.w)
        self.assertEqual(m["max_close_run"], 0)
        self.assertEqual(m["kept_mm2"], 24.0)
        self.assertEqual(m["far_mm2"], 0.0)
        self.assertEqual(m["abstain"], 1)
        self.valid[1, 2] = False
        self.assertEqual(stats(e, self.valid, self.w)["abstain"], 0)

    def test_incomplete_run_remains_invalid(self):
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            with self.assertRaises(RuntimeError):
                check_reads(d, d, "m7", [(1, 2, 3)])
            f = d / "m7/1/2/3"
            f.parent.mkdir(parents=True)
            f.write_bytes(b"1")
            with self.assertRaises(ValueError):
                validate(d, d)
            fresh = d / "new"
            fresh.mkdir()
            check_reads(d, fresh, "m7", [(1, 2, 3)])
            validate(fresh, d)

    def test_no_reference_at_view(self):
        self.assertIsNone(
            section(
                None, None, {"published": np.full((27, 280, 3), np.nan)}, 61, 45, None
            )
        )

    def test_irreversible_stop(self):
        from ribbon.chain import merge

        a = np.ones((11, 6, 3))
        b = a.copy()
        a[8:, 3] = np.nan
        g = merge([a, b])
        self.assertEqual(g.shape, (19, 6, 3))
        self.assertTrue(np.isnan(g[8:, 3]).all())
        self.assertTrue(np.isfinite(g[:, 4]).all())

    def test_reverse_output(self):
        from ribbon.chain import grow
        from ribbon.surface import read
        import zarr
        import tifffile

        v = zarr.zeros((390, 64, 180), chunks=(64, 64, 64), dtype="u1")
        v[:, 29:32, :] = 255
        r, c = np.mgrid[:3, :9]
        seed = np.stack([370 - 20 * r, 30 + c * 0, 10 + c * 20], -1).astype("f4")
        with tempfile.TemporaryDirectory() as name:
            d = Path(name) / "trial"
            grow(seed, v, d, -1, 2, "m7")
            raw = read(d / "front.tifxyz")[::-1]
            np.testing.assert_array_equal(raw[:3], seed)
            np.testing.assert_allclose(raw[:, 4, 0], 370 - 20 * np.arange(19))
            risk = tifffile.imread(d / "selected.tifxyz/risk.tif")[::-1]
            self.assertTrue((np.diff(risk[:, 2:-2], axis=0) >= 0).all())
