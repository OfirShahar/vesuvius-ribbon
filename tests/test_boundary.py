from pathlib import Path
import unittest
import numpy as np
from benchmark.edge_score import areas, triangle_distance, beyond, read_marks
from benchmark.transects import hits
from benchmark.edge_consensus import agree


class EdgeTests(unittest.TestCase):
    def test_triangle_interiors_edges_and_flat(self):
        t = np.array(
            [[[0, 0, 0], [60, 0, 0], [0, 60, 0]], [[0, 0, 0], [1, 0, 0], [2, 0, 0]]],
            float,
        )
        d = triangle_distance(np.array([15, 15, 4]), t)
        np.testing.assert_allclose(d, [4, np.sqrt(13**2 + 15**2 + 4**2)])
        m = np.array([[[0, 0, 0], [0, 60, 0]], [[60, 0, 0], [60, 60, 0]]], float)
        p = np.array([[[30, 30, 4], [30, 30, 11], [30, 30, 10]]], float)
        np.testing.assert_equal(beyond(m, p), [[False, True, False]])

    def test_components_and_fold(self):
        r, c = np.mgrid[:3, :7]
        g = np.stack([r * 20, c * 20, c * 0], -1).astype(float)
        mask = np.ones(r.shape, bool)
        mask[:, 3] = False
        a = areas(g, mask)
        self.assertEqual(a["components"], 2)
        self.assertAlmostEqual(a["largest"], 4 * (20 * 0.00864) ** 2)
        g[0, 1] = g[1, 0]
        self.assertEqual(areas(g[:2, :2], mask[:2, :2])["plausible_quads"], 0)

    def test_station_intersections(self):
        segs = np.array([[[0, 0], [10, 10]], [[10, 10], [20, 0]], [[5, 0], [15, 0]]])
        self.assertEqual(hits(segs, 10), [0.0, 10.0])
        self.assertEqual(hits(segs, 30), [])
        self.assertTrue(
            all(x is None for v in read_marks(Path("-"))["offsets"].values() for x in v)
        )

    def test_agreement_does_not_restart(self):
        r, c = np.mgrid[:2, :6]
        p = np.stack([r * 20, c * 20, c * 0], -1).astype(float)
        raw = p.copy()
        raw[:, 4, -1] = 4
        result = agree(raw, raw, p)
        self.assertTrue(np.isnan(result[:, 4:]).all())
        np.testing.assert_array_equal(result[:, :4], p[:, :4])
