import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from benchmark.coverage import footprint
from benchmark.matched import score, inputs, audit, errors
from benchmark.native import dense
from benchmark.community import CASES, key


class ComparisonTests(unittest.TestCase):
    def test_target_and_margin(self):
        y, x = np.mgrid[:40, :40]
        mesh = np.stack([20 * y, x * 20, x * 0], -1).astype(float)
        for s in (-1, 1):
            ref, r, c, ok = inputs(mesh, 15, 20, s, "0211")
            self.assertEqual(ok.sum(), 120)
            self.assertEqual(r[0], 15 + s)
            self.assertEqual(r[-1], 15 + s * 8)
            self.assertAlmostEqual(footprint(ref[3:], ok, 10), 98 * 0.04)
            q = ref[3:].copy()
            q[0, 1] = np.nan
            e = errors(q, mesh, r, c, ok)
            self.assertTrue(np.isinf(e[0, 1]))
            self.assertEqual((e[ok] <= 3).sum(), 119)
            np.testing.assert_allclose(dense(ref)[::20, ::20], ref[2:])

    def test_gap(self):
        g = np.ones((11, 17, 3))
        g[:, 8] = np.nan
        p = dense(g)
        self.assertTrue(np.isnan(p[:, 141:180]).all())
        self.assertTrue(np.isfinite(p[:, :141]).all())

    def test_equal_counts(self):
        e = np.array([[0, 1, 11], [12, 1, 4]])
        ok = np.ones_like(e, bool)
        selected = e <= 1
        r = score(e, e, selected, np.ones_like(e), ok)
        np.testing.assert_allclose(r["support"], [3, 5 / 3, 1])
        np.testing.assert_equal(r["front_kept"], [3, 3, 0])

    def test_stale_fill_rejected(self):
        with TemporaryDirectory() as base:
            p = Path(base)
            d = p / "case"
            d.mkdir()
            (d / "reads.json").write_text("[[1,2,3]]")
            (p / "missing.json").write_text('[["0211",1,2,3]]')
            with self.assertRaises(FileNotFoundError):
                audit(d, p)
            (p / "1/2").mkdir(parents=True)
            (p / "1/2/3").write_bytes(b"x")
            with self.assertRaises(ValueError):
                audit(d, p)
            (p / "missing.json").write_text("[]")
            audit(d, p)

    def test_no_double_count(self):
        for filename in ["community", "calibrated"]:
            d = json.loads(
                (
                    Path(__file__).resolve().parents[1]
                    / "benchmark"
                    / "metrics"
                    / (filename + ".json")
                ).read_text()
            )
            for name, row in d["pooled"].items():
                values = [
                    d[key(o, r, c, s)][name] for o, r, c in CASES for s in (1, -1)
                ]
                np.testing.assert_allclose(row, np.sum(values, axis=0))
            self.assertEqual(d["pooled"]["front"][0], 2119)
