"""Tests for the two-ended gap workflow. No static scan files required."""

from pathlib import Path
from contextlib import redirect_stdout
import io
import unittest
import numpy as np
from ribbon.bridge import repair, MODEL, DIGEST, sha256
from benchmark.bridge.cases import cohort, target
from benchmark.bridge.score import measure
from benchmark.bridge.stats import report


class Plane:
    chunks = (128, 128, 128)
    shape = (512, 512, 512)

    def __getitem__(self, sl):
        z = np.arange(sl[0].start, sl[0].stop)
        return np.broadcast_to(
            ((abs(z - 250) < 2) * 255).astype("u1")[:, None, None], self.chunks
        )


class BridgeTests(unittest.TestCase):
    def setUp(self):
        i, j = np.mgrid[:18, :13]
        self.a = np.stack((0 * i + 250, 60 + 20 * i, 60 + 20 * j), -1).astype("f")

    def test_anchors_and_mask(self):
        self.assertEqual(sha256(MODEL.read_bytes()).hexdigest(), DIGEST)
        a = self.a.copy()
        p = repair(a[:3], a[-3:], Plane())
        np.testing.assert_array_equal(self.a, a)
        np.testing.assert_array_equal(p[:3], a[:3])
        np.testing.assert_array_equal(p[-3:], a[-3:])
        self.assertTrue(np.isnan(p[3:-3, [0, 1, -2, -1]]).all())
        self.assertTrue(np.isfinite(p[3:-3, 2:-2]).all())
        self.assertLess(abs(p[3:-3, 2:-2, 0] - 250).max(), 3)

    def test_wide(self):
        i, j = np.mgrid[:18, :19]
        a = np.stack((0 * i + 250, 60 + 20 * i, 60 + 20 * j), -1).astype("f")
        p = repair(a[:3], a[-3:], Plane())
        self.assertEqual(p.shape, a.shape)
        self.assertEqual(np.isfinite(p[3:-3, :, 0]).sum(), 12 * 15)
        np.testing.assert_array_equal(
            p[[0, 1, 2, -3, -2, -1]], a[[0, 1, 2, -3, -2, -1]]
        )
        with self.assertRaises(ValueError):
            repair(a[:3], a[-3:, :13], Plane())

    def test_demo_mask(self):
        from benchmark.bridge.demo import runs, tiles

        anchors = np.ones((6, 274, 3))
        anchors[4, 172:174] = np.nan
        spans = list(runs(anchors))
        self.assertEqual(spans, [slice(0, 166), slice(180, 274)])
        scored = np.concatenate([tiles(anchors[:, s]) for s in spans])
        self.assertEqual(scored.shape, (28, 6, 13, 3))
        self.assertTrue(np.isfinite(scored).all())

    def test_bad_anchors(self):
        with self.assertRaises(ValueError):
            repair(self.a[:3, :-1], self.a[-3:], Plane())
        self.a[0, 4] = np.nan
        with self.assertRaises(ValueError):
            repair(self.a[:3], self.a[-3:], Plane())

    def test_plane_normal_target(self):
        c = self.a[3:-3].copy()
        c[..., 0] += 4
        normal = np.zeros_like(c)
        normal[..., 0] = 1
        np.testing.assert_allclose(target(c, normal, self.a), -4)

    def test_patch_scoring(self):
        a = np.stack([self.a, self.a + 60])
        p = a[:, 3:-3].copy()
        p[0, :, :, 0] += 11
        s, e = measure(a, p)
        np.testing.assert_array_equal(s[:, :3], [[0, 1, 0], [1, 0, 1]])
        np.testing.assert_allclose(e[0], 11)

    def test_offline(self):
        with redirect_stdout(io.StringIO()):
            s = report("test", None, offline=True)
        self.assertEqual(s["base"], "half")
        np.testing.assert_allclose(s["delta"], [2.678, -3.490, 3.713], atol=0.001)
        self.assertTrue(all(s["checks"].values()))
        self.assertEqual(
            [len(cohort()[k]["used"]) for k in ("PHerc0800", "PHerc1203")], [305, 61]
        )
