"""Grow consecutive eight-row strips without a reference beyond the seed."""
import numpy as np
import tifffile
from .pipeline import extend
from .surface import read, write
from .risk import export


def merge(grids):
    """Combine in growth order. No path resumes after its first rejection."""
    g = np.concatenate([grids[0][:3]] + [block[3:] for block in grids])
    keep = np.logical_and.accumulate(np.isfinite(g[3:]).all(-1), axis=0)
    g[3:][~keep] = np.nan
    return g


def grow(seed, volume, out, direction, blocks, variant):
    if (
        direction not in (-1, 1)
        or blocks not in (2, 3)
        or variant not in ("geom", "m7")
    ):
        raise ValueError("Specify direction, two or three blocks and a risk variant")
    out.mkdir(parents=True, exist_ok=False)
    paths = []
    for i in range(blocks):
        d = out / str(i)
        extend(seed, volume, d, direction)
        raw = read(d / "front.tifxyz")[::direction]
        export(raw, d, direction, variant, volume)
        paths.append(d)
        seed = raw[-3:].copy()
    counts = {}
    for name in ("front", "checked", "selected"):
        g = merge([read(d / (name + ".tifxyz"))[::direction] for d in paths])
        write(out / (name + ".tifxyz"), g[::direction], [0.05, 0.05])
        counts[name] = int(np.isfinite(g[3:]).all(-1).sum())
    for name in ("support.tif", "selected.tifxyz/risk.tif"):
        a = np.concatenate([tifffile.imread(d / name)[::direction] for d in paths])
        if name.endswith("risk.tif"):
            a = np.maximum.accumulate(a, axis=0)
        tifffile.imwrite(out / name, a[::direction])
    record = "selected.tifxyz/model.txt"
    (out / record).write_text((paths[0] / record).read_text())
    return counts
