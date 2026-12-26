"""Optional support, deformation and reverse-consistency filters."""

import numpy as np
from scipy.ndimage import minimum_filter1d
from .surface import frame, read
from .front import advance
import tifffile


def keep(rows, support):
    # 20-voxel pitch. Reject stretched and compressed transverse edges.
    gap = np.linalg.norm(np.diff(rows, axis=1), axis=-1)
    safe = (gap >= 12) & (gap <= 30)
    ok = (
        (support >= 0.28)
        & np.pad(safe, ((0, 0), (1, 0)))
        & np.pad(safe, ((0, 0), (0, 1)))
    )
    return np.logical_and.accumulate(
        minimum_filter1d(ok, 3, axis=1, mode="constant"), axis=0
    )


def trim(path, sign):
    mesh = read(path / "front.tifxyz")[::sign]
    accepted = keep(mesh[3:], tifffile.imread(path / "support.tif")[::sign])
    mesh[3:][~accepted] = np.nan
    return mesh[::sign], accepted


def check(folder, sign, vol):
    raw = read(folder / "front.tifxyz")[::sign]
    _, accepted = trim(folder, sign)
    if len(raw) < 6:
        raise ValueError("Return check requires at least three proposed rows")
    reverse = advance(raw[-1:-4:-1], vol, len(raw) - 5)[0][-1]
    mask, edge, _, normal = frame(raw[:3])
    error = np.full(raw.shape[1], np.nan, "f4")
    error[mask] = np.abs(((reverse[mask] - edge) * normal).sum(1))
    good = error <= 4
    return error, accepted & good
