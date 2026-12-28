"""Use the fixed cohort from the original local M7 cache."""

import json
from pathlib import Path
import numpy as np
from ribbon.surface import read
from ribbon.front import unit

OBJECTS = {"dev": ("PHerc0175A", "PHerc0306B"), "test": ("PHerc0800", "PHerc1203")}


def cohort():
    return json.loads(Path(__file__).with_name("cohort.json").read_text())


def cut(mesh):
    a, b = (len(mesh) - 18) // 2, (mesh.shape[1] - 13) // 2
    if min(a, b) < 0:
        return
    m = mesh[a : a + 18, b : b + 13].copy()
    if np.isfinite(m).all():
        return m


def target(base, normal, mesh):
    # Find approximately the signed offset at which the local plane intersects the normal.
    i, j = np.mgrid[3:15, 0:13]
    uv = np.stack([i, j], -1)
    xy = uv.astype(float)
    for _ in range(4):
        r, c = np.minimum(np.maximum(xy.astype(int), 0), [16, 11]).transpose(2, 0, 1)
        a, b = (xy - np.stack([r, c], -1)).transpose(2, 0, 1)[..., None]
        p, q, t, u = mesh[r, c], mesh[r + 1, c], mesh[r, c + 1], mesh[r + 1, c + 1]
        mix = p + u - q - t
        d = base - (p + a * (q - p) + b * (t - p) + a * b * mix)
        jac = np.stack([q - p + b * mix, t - p + a * mix], -1)
        xy = np.clip(
            xy + (np.linalg.pinv(jac) @ d[..., None])[..., 0], uv - 2, uv + 2
        ).clip([0, 0], [17, 12])
    n = unit(np.cross(jac[..., 0], jac[..., 1]))
    signed = (n * d).sum(-1)
    ratio = (n * normal).sum(-1)
    return (
        (-signed * np.sign(ratio) / np.maximum(abs(ratio), 0.55))
        .clip(-12, 12)
        .astype("f")
    )
