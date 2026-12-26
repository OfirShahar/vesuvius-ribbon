"""A continuous lateral growth trial on PHerc0306B. Store grids in height x growth order."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import monotonic
import numpy as np
from scipy.ndimage import zoom
from .community import NAMES
from ribbon.surface import read, open_volume
from ribbon.pipeline import extend

ROWS = (45, 56, 68, 80, 92)
STATIONS = (40, 80, 120, 160, 200, 220)
START, STOP, EDGE = 39, 99, 351


def inputs(root):
    seed = read(root / NAMES["0306B"])[START:STOP, EDGE - 2 : EDGE + 1].copy()
    if not np.isfinite(seed).all():
        raise ValueError("Invalid seed")
    return seed


def axes(seed, row):
    edge = seed[:, -1].astype(float)
    z = round(edge[row - START, 0])
    origin = np.array([np.interp(z, edge[:, 0], coord) for coord in edge.T])
    d = (seed[row - START, -1] - seed[row - START, 0]).astype(float)
    d[0] = 0
    d /= np.linalg.norm(d)
    n = np.array([0, d[2], -d[1]])
    return origin, d, n


def plane(seed, row):
    origin, d, n = axes(seed, row)
    y, x = np.mgrid[-70:71, -45:256]
    return origin + x[..., None] * d + y[..., None] * n


def plan(seed, out):
    q = (
        seed[:, -1, None]
        + (seed[:, -1, None] - seed[:, 0, None]) * np.arange(-3, 14)[None, :, None] / 2
    )
    n = np.cross(*np.gradient(q, axis=(0, 1)))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    positions = [(q + t * n).reshape(-1, 3) for t in range(-62, 63, 15)]
    positions += [plane(seed, r).reshape(-1, 3)[::3] for r in ROWS]
    p = np.concatenate(positions)
    keys = np.unique(np.floor(p / 128).astype(int), axis=0).tolist()
    print(len(keys), "planned CT keys")
    out.write_text(json.dumps([["0306B", *k] for k in keys]))


def track(seed, root, out):
    path = root / "PHerc0306B/m7.zarr/0"
    vol = open_volume(path)
    seen = set()

    class Audit:
        shape = vol.shape
        chunks = vol.chunks

        def __getitem__(self, s):
            k = tuple(t.start // d for t, d in zip(s, self.chunks))
            seen.add(k)
            return vol[s]

    extend(seed.transpose(1, 0, 2), Audit(), out, 1, rows=12)
    (out / "reads.json").write_text(json.dumps(sorted(seen)))
    for k in seen:
        f = path.joinpath(*map(str, k))
        if not f.is_file():
            raise FileNotFoundError(f)


def solve(seed, data, out, solver):
    os.environ.setdefault("RECTO_DEVICE", "cpu")
    os.environ["RECTO_KERNELS"] = "0"
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(0)
    sys.path.insert(0, str(solver.resolve()))
    from recto_local_solver import volume
    from recto_local_solver.solve import solve_area

    out.mkdir(parents=True, exist_ok=False)
    z, y, x = json.loads((data / ".zarray").read_text())["shape"]
    axis = {"z": [0, z - 1], "x": [x / 2] * 2, "y": [y / 2] * 2}
    volume.configure(str(data), None, axis, gpu_cache_gb=1)
    orig = volume.Store.read
    reads = set()
    missing = set()

    def audited(obj, k, dest):
        key = tuple(map(int, k))
        reads.add(key)
        ok = orig(obj, k, dest)
        if not ok:
            missing.add(key)
            (out / "missing.json").write_text(
                json.dumps([["0306B", *v] for v in sorted(missing)])
            )
        return ok

    known = np.zeros((237, 57), bool)
    known[:, :9] = True
    grid = np.zeros((*known.shape, 3), "f8")
    grid[:, :9] = zoom(seed[..., ::-1].astype("f8"), (237 / 60, 3, 1), order=1)
    np.testing.assert_allclose(grid[::4, :9:4], seed[..., ::-1])
    volume.Store.read = audited
    try:
        res = solve_area(grid, known, ~known, out / "work", fibre_step=False)
    finally:
        volume.Store.read = orig
        (out / "reads.json").write_text(json.dumps(sorted(reads)))
    (out / "solver.json").write_text(json.dumps(res["record"], default=str))
    if missing:
        raise RuntimeError("Incomplete CT reads, discard and repeat")
    g = res["frame"].copy()
    g[known] = grid[known]
    g[~(known | res["solved"])] = np.nan
    np.save(out / "recto.npy", g[..., ::-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plan", "track", "solve", "trace"])
    for k in ["inputs", "data", "out"]:
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    seed = inputs(a.inputs)
    t = monotonic()
    if a.action == "plan":
        plan(seed, a.out)
    if a.action == "track":
        track(seed, a.inputs, a.out)
    if a.action == "solve":
        solve(seed, a.data / "0306B", a.out, a.data / "solver")
    if a.action == "trace":
        from .transects import trace

        trace(seed, a.data / "0306B", a.out)
    print("elapsed", monotonic() - t)
