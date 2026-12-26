"""Rank proposed extensions using local geometry and optional registered M7 evidence."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.special import expit
from .surface import gather


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-8)


def features(grid, volume=None):
    """Input in growth order. Exactly three seed rows followed by the proposed rows."""
    p = np.asarray(grid, dtype=np.float64)
    if (
        p.ndim != 3
        or p.shape[-1] != 3
        or len(p) < 4
        or p.shape[1] < 3
        or not np.isfinite(p).all()
    ):
        raise ValueError(
            "Expected a complete strip with three seed rows and at least three columns"
        )
    step = np.diff(p, axis=0)
    v = step[2:]
    w = np.gradient(p, axis=1)
    t = w[3:]
    n = unit(np.cross(step, w[1:]))
    normal = n[2:]
    span = np.diff(p, axis=1)
    a = norm(span)

    def neighbors(x):
        return np.maximum(
            np.pad(x, ((0, 0), (1, 0)), mode="edge"),
            np.pad(x, ((0, 0), (0, 1)), mode="edge"),
        )

    def angle(x, y):
        return norm(unit(x) - unit(y))

    j = np.arange(1, len(v) + 1)[:, None]
    delta = p[3:] - p[2]
    metrics = dict(
        length=np.abs(norm(v) - 20),
        width=neighbors(abs(a[3:] - 20)),
        width_change=neighbors(abs(a[3:] - a[2])),
        shear=abs((unit(v) * unit(t)).sum(-1)),
        bend=angle(v, step[1:-1]),
        spread=neighbors(norm(np.diff(v, axis=1))),
        curve=neighbors(norm(np.diff(normal, axis=1))),
        normal_turn=norm(normal - n[1:-1]),
        from_seed=angle(v, step[1]),
        drift=abs((delta * n[1]).sum(-1)) / j,
        straight_loss=abs(norm(delta) / j - 20),
        fold=neighbors(np.maximum(0, -(unit(span[3:]) * unit(span[2:-1])).sum(-1))),
    )
    if volume is not None:
        # Four equally spaced probes per edge. Measure occupancy and offsets along the local normal.
        q = (
            p[2:-1, :, None, :]
            + v[:, :, None, :] * np.arange(1, 5)[None, None, :, None] / 4
        )
        normal_offsets = np.arange(-8, 9)
        xyz = (
            q[:, :, :, None, :]
            + normal[:, :, None, None, :] * normal_offsets[None, None, None, :, None]
        )
        occupancy = gather(volume, xyz) > 127
        center = occupancy[..., 6:11].mean(axis=-1)
        metrics.update(
            weak=1 - center.mean(-1),
            weakest=1 - center.min(-1),
            empty=(~occupancy.any(-1)).mean(-1),
            off_center=np.where(occupancy, abs(normal_offsets), 9).min(-1).mean(-1),
            adjacent=occupancy[..., abs(normal_offsets) >= 5].mean(axis=(-2, -1)),
        )
    columns = {"step": np.broadcast_to(j, v.shape[:2])}
    for key, x in metrics.items():
        x = np.log1p(x)
        columns[key] = x
        columns[key + "_max"] = np.maximum.accumulate(x, axis=0)
        columns[key + "_mean"] = np.cumsum(x, axis=0) / j
        columns[key + "_local"] = maximum_filter1d(x, 3, axis=1, mode="nearest")
    return tuple(columns), np.stack(list(columns.values()), axis=-1)


def risk(model, names, x):
    """Relative score, not an estimate of physical sheet identity."""
    if list(names) != model["names"]:
        raise ValueError("Feature schema mismatch")
    z = (x - np.asarray(model["mean"])) / np.asarray(model["scale"])
    point = expit((z * np.asarray(model["weights"])).sum(-1) + model["intercept"])
    return np.maximum.accumulate(point, axis=-2)


def select(grid, variant, volume=None):
    """Filter a raw eight-step strip in growth order, retaining seed registration."""
    import json
    from pathlib import Path

    if variant not in ("geom", "m7") or (variant == "m7" and volume is None):
        raise ValueError("Use geom, or m7 with a registered volume")
    if grid.ndim != 3 or len(grid) != 11 or grid.shape[-1] != 3 or grid.shape[1] < 5:
        raise ValueError("Expected 3 seed and 8 proposal rows, at least 5 columns")
    model = json.loads(
        (Path(__file__).parent / "models" / ("both-" + variant + ".json")).read_text()
    )
    scores = np.full((8, grid.shape[1]), np.nan)
    usable = np.isfinite(grid).all((0, 2))
    cuts = np.flatnonzero(np.diff(np.r_[False, usable, False]))
    for lo, hi in cuts.reshape(-1, 2):
        if hi - lo < 5:
            continue
        names, x = features(grid[:, lo:hi], volume if variant == "m7" else None)
        scores[:, lo + 2 : hi - 2] = risk(model, names, x)[:, 2:-2]
    kept = scores <= model["threshold"]
    result = grid.copy()
    result[3:][~kept] = np.nan
    return result, scores, model["threshold"]


def export(grid, out, direction, variant, volume=None):
    """Save an independent proposal with a score map for the eight new rows."""
    import tifffile
    from .surface import write

    if direction not in (1, -1):
        raise ValueError("Specify 1 or -1")
    selected, scores, threshold = select(grid, variant, volume)
    target = out / "selected.tifxyz"
    write(target, selected[::direction], [0.05, 0.05])
    tifffile.imwrite(target / "risk.tif", scores[::direction])
    (target / "model.txt").write_text(
        f"{variant} threshold {threshold} direction {direction}\n"
    )
    return int((scores <= threshold).sum()), int(np.isfinite(scores).sum())
