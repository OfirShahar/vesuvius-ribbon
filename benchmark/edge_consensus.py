"""Post-hoc diagnostic. Require the screened Ribbon path to stay close to a Recto triangle."""
import argparse
import json
from pathlib import Path
import numpy as np
from .edge_score import beyond, compare, read_marks
from .community import NAMES, CASES, key
from .matched import inputs as strip_inputs, errors
from .boundary import inputs
from .selection import expected_counts
from ribbon.surface import read


def agree(grid, checked, recto):
    # Each row here follows the growth direction. Exclude seed rows from the decision.
    accepted = np.isfinite(checked[:, 3:]).all(-1)
    near = ~beyond(recto, grid[:, 3:], 3.0)
    keep = np.logical_and.accumulate(near & accepted, axis=1)
    out = checked.copy()
    out[:, 3:][~keep] = np.nan
    return out


def previous(root, local, recto):
    pooled = np.zeros((2, 3))
    rows = {}
    for o, r, c in CASES:
        mesh = read(root / NAMES[o])
        for sign in (1, -1):
            k = key(o, r, c, sign)
            d = local / k
            raw = read(d / "front.tifxyz")
            checked = read(d / "checked.tifxyz")
            f = np.load(recto / k / "recto.npy")
            consensus = agree(
                raw.transpose(1, 0, 2), checked.transpose(1, 0, 2), f.transpose(1, 0, 2)
            ).transpose(1, 0, 2)
            ref, rr, cc, ok = strip_inputs(mesh, r, c, sign, o)
            err = errors(raw[3:], mesh, rr, cc, ok)
            totals = np.zeros((2, 3))
            for t in range(8):
                pool = ok[t] & np.isfinite(checked[3 + t]).all(-1)
                sel = np.isfinite(consensus[3 + t, pool]).all(-1)
                n = int(sel.sum())
                for j, priority in enumerate((np.zeros(len(sel)), sel.astype(float))):
                    totals[j] += expected_counts(err[t, pool], priority, n)
            rows[k] = totals.tolist()
            pooled += totals
    rows["pooled"] = pooled.tolist()
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "local", "recto", "marks", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--old", nargs=2, type=Path)
    a = ap.parse_args()
    mesh = read(a.root / NAMES["0306B"])
    seed = inputs(a.root)
    g, h = [
        read(a.local / (k + ".tifxyz")).transpose(1, 0, 2) for k in ("front", "checked")
    ]
    f = np.load(a.recto / "recto.npy")
    new = agree(g, h, f)
    result = compare(mesh, seed, new, read_marks(a.marks))
    if a.old:
        result["historical"] = previous(a.root, *a.old)
    with a.out.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
