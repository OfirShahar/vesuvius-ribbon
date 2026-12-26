"""Score a continuous strip against the original registration, using reference face areas."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.ndimage import label, minimum_filter
import tifffile
from ribbon.surface import read
from .wide import COLS
from .community import NAMES
from .matched import errors
from .selection import expected_counts


def faces(mask):
    return mask[:-1, :-1] & mask[1:, :-1] & mask[1:, 1:] & mask[:-1, 1:]


def areas(reference, pitch=9.362):
    ref = reference.astype("f8")
    a, b, c, d = ref[:-1, :-1], ref[1:, :-1], ref[1:, 1:], ref[:-1, 1:]

    def area(x, y):
        return np.linalg.norm(np.cross(x - a, y - a), axis=-1) * 0.5

    return (area(b, c) + area(c, d)) * (pitch / 1000) ** 2


def stats(e, valid, weights):
    produced = valid & np.isfinite(e)
    good = produced & (e <= 3)
    bad = produced & (e > 10)
    active = faces(produced)
    close = faces(good)
    far = active & ~faces(~bad)
    regions, n = label(close)
    bins = np.bincount(regions[close], weights=weights[close], minlength=n + 1)
    runs = np.logical_and.accumulate(good, axis=0).sum(0)
    return dict(
        sites=int(valid.sum()),
        kept=int(produced.sum()),
        abstain=int((valid & ~produced).sum()),
        close=int(good.sum()),
        far=int(bad.sum()),
        available_mm2=float(weights[faces(valid)].sum()),
        kept_mm2=float(weights[active].sum()),
        close_mm2=float(weights[close].sum()),
        far_mm2=float(weights[far].sum()),
        largest_close_mm2=float(bins.max()),
        max_close_run=int(runs.max()),
        full_close_columns=int((runs == len(e)).sum()),
    )


def validate(folder, data):
    if (folder / "incomplete.json").exists() or json.loads(
        (folder / "missing.json").read_text()
    ):
        raise ValueError(f"incomplete run in {folder}")
    reads = json.loads((folder / "reads.json").read_text())
    if not reads:
        raise ValueError("missing audit")
    for key in reads:
        f = data.joinpath(*map(str, key))
        if not f.is_file() or not f.stat().st_size:
            raise FileNotFoundError(f)


def load_grids(inputs, data, local, recto, fibre=None):
    validate(local, data)
    mesh = read(inputs / NAMES["0211"])
    grids = {"published": mesh[53:80, COLS]}
    if recto:
        validate(recto, data)
        grids["recto"] = np.load(recto / "recto.npy")
    if fibre:
        if not recto:
            raise ValueError("Provide both Recto outputs")
        validate(fibre, data)
        grids["fibre"] = np.load(fibre / "recto.npy")
    for name in ["front", "checked", "selected"]:
        grids[name] = read(local / (name + ".tifxyz"))
    for name, g in grids.items():
        a = g[::4, ::4] if name in ("recto", "fibre") else g
        if a.shape != (27, 280, 3):
            raise ValueError(a.shape)
        np.testing.assert_allclose(a[:3], grids["published"][:3], atol=1e-5)
        if name in ["checked", "selected"]:
            m = np.isfinite(a).all(-1)
            if (m[1:] & ~m[:-1]).any():
                raise ValueError("discontinuous prefix")
            np.testing.assert_array_equal(a[m], grids["front"][m])
    return mesh, grids


def run(inputs, data, local, out, recto=None, render=False, fibre=None):
    mesh, grids = load_grids(inputs, data, local, recto, fibre)
    out.mkdir(exist_ok=False, parents=True)
    r = np.arange(56, 80)
    c = np.arange(10, 290)
    valid = minimum_filter(np.isfinite(mesh).all(-1), 5, mode="constant")[56:80, COLS]
    valid[:, [0, 1, -2, -1]] = False
    ref = grids["published"][3:]
    weights = areas(ref)
    report = {}
    maps = {}
    for name, grid in grids.items():
        if name == "published":
            continue
        p = grid[12::4, ::4] if name in ("recto", "fibre") else grid[3:]
        e = errors(p, mesh, r, c, valid)
        maps[name] = e
        row = stats(e, valid, weights)
        row["sensitivity_mm2"] = {
            str(t): float(weights[faces(valid & (e <= t))].sum())
            for t in (2, 3, 4, 5, 10)
        }
        print(name, row)
        row["blocks"] = [
            stats(e[j : j + 8], valid[j : j + 8], weights[j : j + 7])
            for j in range(0, 24, 8)
        ]
        row["by_row"] = [
            [
                int(v.sum()),
                int(np.isfinite(t).sum()),
                int((t <= 3).sum()),
                int(((t > 10) & np.isfinite(t)).sum()),
            ]
            for v, t in zip(valid, e)
        ]
        report[name] = row
    support = np.minimum.accumulate(tifffile.imread(local / "support.tif"), axis=0)
    if not np.isfinite(maps["front"][valid]).all():
        raise ValueError("incomplete raw proposal")
    for name in ["checked", "selected"]:
        report[name]["matched_support"] = sum(
            expected_counts(e[v], p[v], int(np.isfinite(x[v]).sum()))
            for v, e, p, x in zip(valid, maps["front"], support, maps[name])
        ).tolist()
    (out / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    np.savez(out / "errors.npz", valid=valid, **maps)
    if render:
        from .wide_views import render_all

        render_all(data / "0211", out, grids, report, valid, maps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "data", "local", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--recto", type=Path)
    ap.add_argument("--fibre", type=Path)
    ap.add_argument("--render", action="store_true")
    run(**vars(ap.parse_args()))
