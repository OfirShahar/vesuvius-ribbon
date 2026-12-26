import tempfile
import unittest
from pathlib import Path
import numpy as np
import zarr
from ribbon.front import advance
from ribbon.surface import read, write, gather
from ribbon.screen import keep
from benchmark.score import distance


class TestSurface(unittest.TestCase):
    def setUp(self):
        r, c = np.mgrid[:9, :8]
        self.mesh = np.stack(
            [20 + 20 * r, np.full_like(r, 30), 10 + 20 * c], -1
        ).astype("f4")
        self.vol = zarr.zeros((200, 60, 160), chunks=(31, 23, 27), dtype="u1")
        self.vol[:, 28:33, :] = 255
        self.vol[:, 42:47, :] = 255

    def test_extend(self):
        for sign in (1, -1):
            seed = self.mesh[::sign][:3]
            p, s = advance(seed, self.vol, 6)
            np.testing.assert_allclose(p, self.mesh[::sign][3:], atol=0.01)
            self.assertTrue(keep(p, s)[:, 3].all())

    def test_dropout(self):
        self.vol[:] = 0
        p, s = advance(self.mesh[:3], self.vol, 4)
        self.assertFalse(keep(p, s).any())

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            mesh = self.mesh.copy()
            mesh[1, 1] = np.nan
            path = Path(d) / "a.tifxyz"
            write(path, mesh, [0.05, 0.05])
            np.testing.assert_allclose(read(path), mesh, equal_nan=True)
            with self.assertRaises(FileExistsError):
                write(path, mesh, [0.05, 0.05])

    def test_distance(self):
        p = self.mesh[3:4, 2] + [10, -3, 12]
        d = distance(p, self.mesh, np.array([3]), np.array([2]))
        self.assertAlmostEqual(d[0], 3.0)

    def test_index(self):
        np.testing.assert_equal(
            gather(
                self.vol,
                np.array(
                    [
                        [1, 31, 1],
                        [198, 44, 159],
                        [-1, 30, 0],
                        [200, 30, 1],
                        [25, 34, 11],
                    ]
                ),
            ),
            [255, 255, 0, 0, 0],
        )


if __name__ == "__main__":
    unittest.main()
