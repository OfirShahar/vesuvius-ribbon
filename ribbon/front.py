"""Predict a strip from a three-row seed. Coordinates are scanner ZYX voxels."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from .surface import frame, gather, SUB


def advance(seed, volume, rows, lateral=True):
    """Move a front by five voxels, estimating curvature from the recent path."""
    mask, x, step, normal = frame(seed)
    cols = np.flatnonzero(mask)
    interior = np.r_[False, np.diff(cols) == 1] & np.r_[np.diff(cols) == 1, False]
    v = unit(step)
    depth = np.arange(-10, 11, dtype="f4")
    out = np.full((rows, len(mask), 3), np.nan, "f4")
    strengths = []
    for t in range(rows * SUB):
        across = np.roll(x, -1, axis=0) - np.roll(x, 1, axis=0)
        normal[interior] = unit(np.cross(v, across)[interior])
        pred = x + 5 * v
        # Sample along the normal, then smooth the binary occupancy profile.
        samples = pred[:, None, :] + depth[:, None] * normal[:, None, :]
        field = gaussian_filter1d(
            (gather(volume, samples) > 127).astype("f4"), 1.6, axis=1
        )
        y = pred
        for k in range(4):
            midpoint = (np.roll(y, 1, axis=0) + np.roll(y, -1, axis=0)) * 0.5
            chord = ((midpoint - pred) * normal).sum(-1)
            target = np.where(interior & lateral, 0.37 * chord.clip(-8, 8), 0)
            cost = 0.024 * (depth - target[:, None]) ** 2 - field
            j = cost.argmin(1)
            idx = np.arange(len(j))
            lo = cost[idx, np.maximum(0, j - 1)]
            hi = cost[idx, np.minimum(len(depth) - 1, j + 1)]
            sub = 0.5 * (lo - hi) / np.maximum(lo + hi - 2 * cost[idx, j], 1e-5)
            d = depth[j] + sub.clip(-0.5, 0.5)
            y = pred + d[:, None] * normal
        strengths.append(field[idx, j])
        dv = unit(y - x)
        v = unit(0.55 * v + 0.45 * dv)
        # Counter drift along the front as the frame turns.
        transverse = unit(across)
        if lateral:
            v[interior] = unit(
                (v - 0.22 * (v * transverse).sum(1, keepdims=True) * transverse)[
                    interior
                ]
            )
        x = y
        if (t + 1) % SUB == 0:
            out[t // SUB, mask] = x
    support = np.zeros(out.shape[:2], "f4")
    support[:, mask] = np.stack(strengths).reshape(rows, SUB, -1).mean(1)
    return out, support


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-6)
