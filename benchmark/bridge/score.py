"""Compute distances after freezing all predictions."""

import numpy as np
from benchmark.score import distance


def measure(ref, pred):
    n, h, w, _ = pred.shape
    i, j, k = np.mgrid[:n, 3:15, 2:11]
    p = pred[:, :, 2:11].reshape(-1, 3)
    d = distance(p, ref.reshape(-1, w, 3), (i * 18 + j).ravel(), k.ravel()).reshape(
        n, h, w - 4
    )
    assert np.isfinite(d).all()
    close = d <= 3
    cells = (
        close[:, :-1, :-1] & close[:, 1:, :-1] & close[:, 1:, 1:] & close[:, :-1, 1:]
    )

    def seam(g, r):
        return np.linalg.norm(g[:, r, 2:11] - g[:, r - 1, 2:11], axis=-1)

    discrepancy = np.abs(seam(pred, 6) - seam(ref, 9))
    return (
        np.stack(
            [
                close.mean((1, 2)),
                (d > 10).mean((1, 2)),
                cells.mean((1, 2)),
                np.median(discrepancy, axis=1),
                d.mean((1, 2)),
            ],
            axis=1,
        ),
        d,
    )
