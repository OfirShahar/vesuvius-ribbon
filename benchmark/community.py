"""Pinned community comparison. Run in a separate CPU process on local volumes only."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import monotonic
import numpy as np
from scipy.ndimage import zoom
from ribbon.surface import read, open_volume
from ribbon.pipeline import extend, seed_rows

CASES = [
    ("0343", 39, 89),
    ("0343", 60, 169),
    ("0343", 81, 169),
    ("0306B", 49, 268),
    ("0306B", 70, 184),
    ("0306B", 91, 184),
] + [("0211", 43, c) for c in [80, 150, 220]]
NAMES = {
    "0343": "20261007213123-on-20250521140437-8.64um.tifxyz",
    "0306B": "20261028110559-on-20250521133212-8.64um.tifxyz",
    "0211": "20261028201525-on-20250821151803-9.362um.tifxyz",
}


def key(o, r, c, sign):
    return f"{o}-{r}-{c}-{sign:+}"


def recto(seed, ct, out, axis, focus):
    from recto_local_solver import volume
    from recto_local_solver.solve import solve_area

    volume.configure(str(ct), None, axis)
    # The upstream local reader silently fills absent chunks. Record every read.
    orig = volume.Store.read
    seen = set()

    def audited(store, k, dest):
        seen.add(tuple(map(int, k)))
        return orig(store, k, dest)

    volume.Store.read = audited
    known = np.zeros((41, 65), bool)
    known[:9] = True
    p = np.zeros((41, 65, 3), "f8")
    p[:9] = zoom(seed[..., ::-1].astype("f8"), (3, 65 / 17, 1), order=1)
    np.testing.assert_allclose(p[:9:4, ::4], seed[..., ::-1])
    try:
        result = solve_area(
            p, known, ~known, out / "work", focus=focus, fibre_step=False
        )
    finally:
        volume.Store.read = orig
        (out / "reads.json").write_text(json.dumps(sorted(seen)))
    missing = [k for k in seen if not (ct / ("/".join(map(str, k)))).is_file()]
    f = result["frame"][..., ::-1].copy()
    f[known] = p[known, ::-1]
    f[~(known | result["solved"])] = np.nan
    np.save(out / "recto.npy", f)
    (out / "solver.json").write_text(json.dumps(result["record"], default=str))
    return missing


def run(a):
    os.environ.update(RECTO_DEVICE="cpu", RECTO_KERNELS="0")
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(0)
    sys.path.insert(0, str(a.solver.resolve()))
    todo = []
    a.out.mkdir(parents=True, exist_ok=False)
    for o, r, c in CASES:
        mesh = read(a.inputs / NAMES[o])
        for sign in (1, -1):
            name = key(o, r, c, sign)
            if a.only and name not in a.only:
                continue
            start = monotonic()
            out = a.out / name
            seed = seed_rows(mesh, r, sign)[:, c - 8 : c + 9]
            if not np.isfinite(seed).all():
                raise ValueError("incomplete seed")
            ct = a.data / o
            z, y, x = json.loads((ct / ".zarray").read_text())["shape"]
            axis = {"z": [0, z - 1], "x": [x / 2] * 2, "y": [y / 2] * 2}
            print(name, flush=True)
            if a.method == "recto":
                out.mkdir()
                focus = (1.0, 2.0)
                if a.published_axis and o == "0211":
                    axis = json.loads(
                        (
                            a.solver / "recto_local_solver/data/axis_PHerc0211.json"
                        ).read_text()
                    )
                    focus = (1.0, 4.3)
                missing = recto(seed, ct, out, axis, focus)
                todo.extend([(o, *k) for k in missing])
            else:
                path = (
                    a.data / "m7"
                    if o == "0211"
                    else a.inputs / ("PHerc" + o) / "m7.zarr" / "0"
                )
                vol = open_volume(path)
                seen = set()

                class Audit:
                    shape = vol.shape
                    chunks = vol.chunks

                    def __getitem__(self, s):
                        k = tuple(int(t.start // d) for t, d in zip(s, self.chunks))
                        seen.add(k)
                        return vol[s]

                extend(seed, Audit(), out, 1)
                (out / "reads.json").write_text(json.dumps(sorted(seen)))
                missing = [
                    k for k in seen if not (path / ("/".join(map(str, k)))).is_file()
                ]
                tag = "m7" if o == "0211" else "PHerc" + o + "/m7.zarr/0"
                todo.extend([(tag, *k) for k in missing])
            print(
                name,
                "missing",
                len(missing),
                "seconds",
                round(monotonic() - start, 2),
                flush=True,
            )
            (a.out / "missing.json").write_text(json.dumps(sorted(set(todo))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("method", choices=("recto", "ribbon"))
    for k in ["inputs", "data", "solver", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--only", nargs="+")
    ap.add_argument(
        "--published-axis",
        action="store_true",
        help="Use upstream PHerc0211 axis and focus",
    )
    run(ap.parse_args())
