"""Offline regression checks for the ink follow-up. No torch or input cache."""

import unittest

import numpy as np
from benchmark.ink import windows
from benchmark.ink.inputs import manifest, url
from benchmark.ink.score import auc, project_ink
from benchmark.ink.stats import summarize


class InkTests(unittest.TestCase):
    def test_paired_estimates(self):
        rows = windows()
        res = summarize(rows)
        self.assertTrue(res["passed"])
        self.assertEqual(sum(v["sites"] for v in res["scrolls"].values()), 354551)
        self.assertEqual(sum(r["status"] == "ok" for r in rows), 238)
        self.assertEqual(sum(r["status"] == "missingCT" for r in rows), 4)
        for r in rows:
            self.assertEqual("auc" in r, r["status"] == "ok")
            self.assertEqual("sha" in r, r["status"] == "ok")
        np.testing.assert_allclose(res["delta"][0], [0.0385, 0.0204], atol=0.00005)
        np.testing.assert_allclose(
            np.array(res["intervals"]["512"])[:, 0], [0.0179, 0.0570], atol=0.00005
        )
        self.assertEqual(res["intervals"]["0841-512"]["redraws"], 1422)
        a = np.array(res["scrolls"]["1447"]["auc"])
        self.assertLess(a[0, 1, 1], a[0, 2, 1])

    def test_mesh_influence(self):
        rows = [r for r in windows() if not r["mesh"].startswith("20260221022814")]
        res = summarize(rows)
        self.assertAlmostEqual(res["delta"][0][0], 0.0146, places=4)
        lo, hi = np.array(res["intervals"]["512"])[:, 0]
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)
        self.assertFalse(res["passed"])

    def test_tied_scores(self):
        labels = np.array([True, False, True, False])
        self.assertEqual(auc(labels, [1, 1, 1, 1]), 0.5)
        self.assertEqual(auc(labels, [1, 0, 1, 0]), 1.0)

    def test_projection_bounds(self):
        i, j = np.mgrid[:14, :14]
        mesh = np.stack([i, j, i * 0], -1).astype(float)
        uv = np.array([[6.0, 6.0], [8.0, 8.0]])
        p = np.array([[6.4, 5.7, 8.0], [5.0, 11.0, 7.0]])
        np.testing.assert_allclose(project_ink(p, mesh, uv), [[6.4, 5.7], [6.0, 10.0]])

    def test_pinned_inputs(self):
        records = manifest()
        self.assertEqual(len(records), 3360)
        self.assertEqual(sum(size for _, size in records.values()), 5817444386)
        self.assertEqual(len({url(key) for key in records}), len(records))
        for key, (digest, size) in records.items():
            self.assertEqual(len(bytes.fromhex(digest)), 32)
            self.assertGreater(size, 0)
            self.assertTrue(url(key).startswith("https://"))
