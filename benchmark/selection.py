"""Post-hoc test of screening at matched yield and distance from the seed."""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import minimum_filter

from ribbon.surface import read
from .score import distance


def expected_counts(errors, priority, count):
    """Expected hits and large errors for top priorities with uniform tie breaking."""
    if count == 0:
        return np.zeros(3)
    if not 0 < count <= len(errors):
        raise ValueError("Invalid count")
    cutoff = np.partition(priority, -count)[-count]
    above = priority > cutoff
    tied = priority == cutoff
    weights = above.astype(float) + tied * ((count - above.sum()) / tied.sum())
    return np.array([count, weights[errors <= 3].sum(), weights[errors > 10].sum()])


def evaluate(mesh, folder, edge, lo, hi):
    valid = minimum_filter(np.isfinite(mesh).all(-1), size=5, mode="constant")
    valid &= (mesh[..., 0] >= lo + 20) & (mesh[..., 0] < hi - 20)
    totals = np.zeros((3, 3))
    for sign in (1, -1):
        d = folder / str(sign)
        rows = edge + sign * np.arange(1, 9)
        raw = read(d / "front.tifxyz")[::sign][3:]
        checked = read(d / "checked.tifxyz")[::sign][3:]
        support = tifffile.imread(d / "support.tif")[::sign]
        priority = np.minimum.accumulate(support, axis=0)
        with np.load(d / "paths.npz") as archive:
            mask = archive["mask"]
        for t, row in enumerate(rows):
            c = np.flatnonzero(valid[row] & mask)
            if not len(c):
                continue
            selected = np.isfinite(checked[t, c]).all(-1)
            n = selected.sum()
            if not n:
                continue
            err = distance(raw[t, c], mesh, np.full_like(c, row), c)
            totals[0] += expected_counts(err, np.zeros(len(c)), n)
            totals[1] += expected_counts(err, priority[t, c], n)
            totals[2] += expected_counts(err, selected.astype(float), n)
    return totals


def run(inputs, output, dest):
    checked = json.loads((output / "return.json").read_text())
    result = {}
    for obj, name, center, lo, hi in [
        ("0343", "20261007213123-on-20250521140437-8.64um.tifxyz", 60, 9500, 11000),
        ("0306B", "20261028110559-on-20250521133212-8.64um.tifxyz", 70, 8200, 9700),
    ]:
        mesh = read(inputs / name)
        for edge in (center - 21, center, center + 21):
            key = f"{obj}-{edge}"
            a = evaluate(mesh, output / key, edge, lo, hi)
            np.testing.assert_allclose(a[2], checked[key][0][0])
            result[key] = a
    for obj in ("0343", "0306B", ""):
        total = sum(v for k, v in result.items() if k.startswith(obj))
        print(obj or "Pooled", "count, expected within 3, expected over 10")
        print(total.round(2))
        print((total[:, 1:] / total[:, :1]).round(5))
    with dest.open("x") as f:
        json.dump({k: v.tolist() for k, v in result.items()}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    run(args.inputs, args.out, args.dest)
