import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import tifffile
from benchmark.atlas import crop, evaluate, predict
from benchmark.atlas_blocks import block_totals
from ribbon.pipeline import extend
from ribbon.surface import read


class Volume:
    shape = (512, 512, 256)
    chunks = (32, 32, 32)

    def __getitem__(self, s):
        z, y, x = s
        data = np.zeros(self.chunks, "u1")
        if x.start <= 88 < x.stop:
            data[:, :, 87 - x.start : 90 - x.start] = 255
        return data


class AtlasTests(unittest.TestCase):
    def test_center(self):
        m = np.ones((15, 14, 3))
        m[0] = np.nan
        self.assertTrue(np.isfinite(crop(m)).all())
        m[1] = np.nan
        self.assertIsNone(crop(m))
        self.assertIsNone(crop(m[:10]))

    def test_same_screen_as_production(self):
        r, c = np.mgrid[:13, :13]
        g = np.stack([100 + 20 * r, 100 + 20 * c, 88 + 0 * r], axis=-1).astype("f4")
        seed = g[:3]
        raw, control, keep, priority = predict(seed, Volume())
        with TemporaryDirectory() as base:
            out = Path(base) / "run"
            extend(seed, Volume(), out, 1)
            np.testing.assert_equal(read(out / "front.tifxyz")[3:], raw)
            np.testing.assert_equal(
                np.isfinite(read(out / "checked.tifxyz")[3:, :, 0]), keep
            )
            np.testing.assert_equal(
                priority,
                np.minimum.accumulate(tifffile.imread(out / "support.tif"), axis=0),
            )
        scores = evaluate(g, Volume())
        self.assertEqual(scores["front"], [72, 72, 0])
        self.assertEqual(scores["checked"], [72, 72, 0])

    def test_blocks(self):
        data = dict(
            front=[72, 71, 0],
            roll=[72, 70, 0],
            front_end=[9, 7, 0],
            roll_end=[9, 9, 0],
            checked=[40, 38, 2],
            support=[40, 37, 2.5],
        )
        rows = {
            f"PHerc0175A-x{i}-y00200-z05800": dict(status="complete", stats=data)
            for i in [810, 820, 1025]
        }
        a = block_totals(rows, 512)
        self.assertEqual(len(a), 2)
        np.testing.assert_equal(a.sum(0), [216, 3, 27, -6, 120, 3, -1.5])

    def test_recorded_counts(self):
        d = json.loads(
            (Path(__file__).parents[1] / "benchmark/metrics/atlas.json").read_text()
        )
        for obj, item in d.items():
            n = item["patches"]["complete"]
            r = item["scores"]
            self.assertEqual(r["front"][0], 72 * n)
            self.assertEqual(sum(r["win_tie_loss"]), n)
            self.assertEqual(r["checked"][0], r["support"][0])
