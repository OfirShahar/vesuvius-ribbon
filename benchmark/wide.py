"""One continuous 24-row PHerc0211 extension with the frozen eight-row model."""
import argparse
from pathlib import Path
import json
import os
import sys
from time import monotonic
import numpy as np
from scipy.ndimage import zoom
from ribbon.surface import read
from ribbon.chain import grow
from .atlas import Mirror
from .community import NAMES

COLS = slice(10, 290)
ROWS = (61, 69, 77)
COLUMNS = (45, 115, 185, 255)


def plan(mesh, out):
    points = mesh[53:80, COLS]
    points = points[np.isfinite(points).all(-1)]
    keys = []
    for tag, size, margin in [("0211", 128, 66), ("m7", 192, 40)]:
        seen = set()
        for a in np.ndindex(3, 3, 3):
            blocks = ((points + (np.array(a) - 1) * margin) // size).astype(int)
            seen.update(map(tuple, blocks.tolist()))
        if tag == "0211":
            for r in ROWS:
                for c in COLUMNS:
                    q = mesh[r, c]
                    if np.isfinite(q).all():
                        for u in (-61, 0, 61):
                            for v in (-61, 0, 61):
                                seen.add(
                                    tuple(
                                        ((q + [0, u, v]) // size).astype(int).tolist()
                                    )
                                )
        print(tag, len(seen))
        keys.extend([[tag, *k] for k in sorted(seen)])
    with out.open("x") as f:
        json.dump(keys, f)


def check_reads(data, out, tag, keys):
    reads = [[tag, *map(int, k)] for k in sorted(keys)]
    (out / "reads.json").write_text(json.dumps(reads))
    missing = [
        k
        for k in reads
        if not data.joinpath(*map(str, k)).is_file()
        or not data.joinpath(*map(str, k)).stat().st_size
    ]
    (out / "missing.json").write_text(json.dumps(missing))
    if missing:
        raise RuntimeError(f"Discard incomplete run, {len(missing)} missing chunks")


def track(seed, data, out):
    v = Mirror(data / "m7")
    print(grow(seed, v, out, 1, 3, "m7"))
    check_reads(data, out, "m7", v.reads)


def solve(seed, data, out, refine=None):
    os.environ.setdefault("RECTO_DEVICE", "cpu")
    os.environ["RECTO_KERNELS"] = "0"
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(0)
    solver = data / "solver"
    sys.path.insert(0, str(solver.resolve()))
    from recto_local_solver import volume
    from recto_local_solver.solve import solve_area

    out.mkdir(exist_ok=False, parents=True)
    axis = json.loads(
        (solver / "recto_local_solver/data/axis_PHerc0211.json").read_text()
    )
    volume.configure(str((data / "0211").resolve()), None, axis, gpu_cache_gb=2)
    orig = volume.Store.read
    reads = set()
    missing = set()

    def audited(obj, k, dest):
        key = tuple(map(int, k))
        reads.add(key)
        ok = orig(obj, k, dest)
        if not ok:
            missing.add(key)
            (out / "incomplete.json").write_text(
                json.dumps([["0211", *v] for v in sorted(missing)])
            )
        return ok

    known = np.zeros((105, 1117), bool)
    known[:9] = True
    grid = np.zeros((*known.shape, 3), "f8")
    grid[:9] = zoom(seed[..., ::-1].astype("f8"), (3, 1117 / 280, 1), order=1)
    np.testing.assert_allclose(grid[:9:4, ::4], seed[..., ::-1])
    from recto_local_solver import hsolve

    original_frame = hsolve.frame_strip
    if refine is not None:
        # Reuse the saved primary frame. Only the upstream fibre stage is new.
        from .wide_score import validate

        validate(refine, data)
        frame = np.load(refine / "recto.npy")[..., ::-1].copy()
        np.testing.assert_allclose(frame[known], grid[known])
        valid = np.isfinite(frame).all(-1) & ~known
        meta = json.loads((refine / "solver.json").read_text())
        if int(valid.sum()) != meta["solved"]:
            raise ValueError("inconsistent frame")

        def replay(p, v, area, *args):
            np.testing.assert_array_equal(area, ~known)
            np.testing.assert_allclose(p[v], frame[v])
            # The bridge count is only logged upstream. Use the saved record below.
            return (
                np.where(valid[..., None], frame, p),
                valid,
                np.zeros_like(valid),
                meta["patches"],
            )

        hsolve.frame_strip = replay
    volume.Store.read = audited
    try:
        res = solve_area(
            grid,
            known,
            ~known,
            out / "work",
            focus=(1.0, 4.3),
            fibre_step=refine is not None,
        )
    finally:
        hsolve.frame_strip = original_frame
        volume.Store.read = orig
        check_reads(data, out, "0211", reads)
    if missing:
        raise RuntimeError("Discard run with missing inputs")
    if refine is not None:
        np.testing.assert_allclose(res["frame"][valid], frame[valid])
        res["record"].update(bridged=meta["bridged"], replayed_frame=True)
    print(res["record"])
    (out / "solver.json").write_text(json.dumps(res["record"], default=str))
    g = res["frame" if refine is None else "fibre_step"].copy()
    g[known] = grid[known]
    g[~(known | res["solved"])] = np.nan
    np.save(out / "recto.npy", g[..., ::-1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("plan", "track", "solve"))
    for k in ("inputs", "data", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument(
        "--refine",
        type=Path,
        help="replay a completed frame and run the upstream fibre stage",
    )
    a = ap.parse_args()
    if a.refine and a.action != "solve":
        ap.error("Refinement requires solve")
    m = read(a.inputs / NAMES["0211"])
    t = monotonic()
    if a.action == "plan":
        plan(m, a.out)
    else:
        seed = m[53:56, COLS].copy()
        if not np.isfinite(seed).all():
            raise ValueError("incomplete seed")
        if a.action == "track":
            track(seed, a.data, a.out)
        else:
            solve(seed, a.data, a.out, a.refine)
    print("seconds", monotonic() - t)
