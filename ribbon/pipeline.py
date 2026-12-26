"""End-to-end extension. Nothing in this module imports the benchmark."""

import json
import numpy as np
import tifffile
from .surface import read, write, frame
from .front import advance
from .screen import trim, check


def seed_rows(mesh, edge, direction):
    """Return a copy of the seed in growth order, ending at the requested edge."""
    if direction not in (-1, 1):
        raise ValueError("Direction must be +1 or -1")
    indices = edge + direction * np.arange(-2, 1)
    if indices.min() < 0 or indices.max() >= len(mesh):
        raise ValueError("Need three seed rows ending at the chosen edge")
    return mesh[indices]


def load_mesh(path):
    meta = json.loads((path / "meta.json").read_text())
    scale = np.asarray(meta["scale"])
    if scale.shape != (2,) or not np.allclose(scale, [0.05, 0.05]):
        raise ValueError("Expected 20-voxel grid spacing on both axes")
    return read(path)


def extend(seed, volume, out, direction, rows=8, screen=True, save_trim=True):
    """Write a new strip. Only three input rows are available to the tracker."""
    if seed.ndim != 3 or seed.shape[0] != 3 or seed.shape[1] < 2 or seed.shape[2] != 3:
        raise ValueError(
            "Expected three rows, at least two columns and ZYX coordinates"
        )
    if not 3 <= rows <= 12 or direction not in (-1, 1):
        raise ValueError("Choose 3 to 12 rows and direction +1 or -1")
    frame(seed)
    out.mkdir(parents=True, exist_ok=False)
    front, support = advance(seed, volume, rows)
    raw = np.concatenate([seed, front])
    scale = [0.05, 0.05]
    write(out / "front.tifxyz", raw[::direction], scale)
    tifffile.imwrite(out / "support.tif", support[::direction])
    produced = np.isfinite(front).all(-1).sum()
    if not screen:
        return int(produced), None
    if save_trim:
        trimmed, _ = trim(out, direction)
        write(out / "trimmed.tifxyz", trimmed, scale)
    error, keep = check(out, direction, volume)
    raw[3:][~keep] = np.nan
    write(out / "checked.tifxyz", raw[::direction], scale)
    tifffile.imwrite(out / "checked.tifxyz" / "return_error.tif", error[None, :])
    return int(produced), int(keep.sum())
