"""Tests need no download and create all geometry in temporary directories."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import zarr

from benchmark.selection import expected_counts
from ribbon.pipeline import extend, seed_rows
from ribbon.screen import keep
from ribbon.surface import read


class TestPipeline(unittest.TestCase):
    def setUp(self):
        r, c = np.mgrid[:9, :9]
        self.mesh = np.stack([10 + 20 * r, 32 + 0 * c, 10 + 20 * c], -1).astype("f4")
        self.volume = zarr.zeros((185, 64, 185), chunks=(64, 32, 64), dtype="u1")
        self.volume[:, 30:35, :] = 255
        self.volume[:, 41:46, :] = 255

    def test_return_and_storage_order(self):
        for sign, edge in ((1, 2), (-1, 6)):
            seed = seed_rows(self.mesh, edge, sign)
            with tempfile.TemporaryDirectory() as base:
                out = Path(base) / "extension"
                proposed, accepted = extend(seed, self.volume, out, sign, rows=6)
                self.assertEqual(proposed, 54)
                self.assertGreater(accepted, 0)
                np.testing.assert_allclose(read(out / "front.tifxyz"), self.mesh)
                q = read(out / "checked.tifxyz")
                np.testing.assert_allclose(q[:, 4], self.mesh[:, 4])
                np.testing.assert_allclose(q[::sign][:3], seed)
                with self.assertRaises(FileExistsError):
                    extend(seed, self.volume, out, sign)

    def test_seed_isolation(self):
        seed = seed_rows(self.mesh, 2, 1)
        self.mesh[3:] = np.nan
        self.assertTrue(np.isfinite(seed).all())
        with self.assertRaises(ValueError):
            seed_rows(self.mesh, 1, 1)
        with self.assertRaises(ValueError):
            seed_rows(self.mesh, 8, -1)

    def test_rejection_stops_column(self):
        support = np.ones((6, 9))
        support[2, 4] = 0
        mask = keep(self.mesh[3:], support)
        self.assertTrue(mask[:2, 4].all())
        self.assertFalse(mask[2:, 3:6].any())
        self.assertTrue(mask[:, 2].all())

    def test_support_ties(self):
        errors = np.array([0, 5, 13, 11])
        priority = np.array([1, 0.5, 0.5, 0])
        np.testing.assert_allclose(expected_counts(errors, priority, 2), [2, 1, 0.5])
        np.testing.assert_allclose(expected_counts(errors, priority, 0), [0, 0, 0])

    def test_missing_volume_evidence(self):
        self.volume[:] = 0
        with tempfile.TemporaryDirectory() as base:
            out = Path(base) / "empty"
            _, count = extend(self.mesh[:3], self.volume, out, 1, rows=6)
            self.assertEqual(count, 0)
            self.assertTrue(np.isnan(read(out / "checked.tifxyz")[3:]).all())
