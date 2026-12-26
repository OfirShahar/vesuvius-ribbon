"""Summarize six locked comparisons and exploratory screening. No fitting."""

import json
import numpy as np
from scipy.ndimage import minimum_filter
from ribbon.surface import read
from benchmark.score import distance
from ribbon.screen import trim


def tally(e):
    return np.array([len(e), (e <= 3).sum(), (e > 10).sum()], dtype=int)


def summarize(mesh, root, edge, zlo, zhi):
    eligible = minimum_filter(np.isfinite(mesh).all(-1), size=5, mode="constant")
    eligible &= (mesh[..., 0] >= zlo + 20) & (mesh[..., 0] < zhi - 20)
    counts = {}
    for sign in (1, -1):
        folder = root / str(sign)
        mask = np.load(folder / "paths.npz")["mask"]
        rows = edge + sign * np.arange(1, 9)
        i, c = np.nonzero(eligible[rows] & mask)
        _, keep = trim(folder, sign)
        for m in ("front", "greedy", "independent", "march", "roll"):
            p = read(folder / (m + ".tifxyz"))[::sign][3:]
            pred = p[i, c]
            valid = np.isfinite(pred).all(-1)
            d = np.full(len(i), np.inf)
            d[valid] = distance(pred[valid], mesh, rows[i[valid]], c[valid])
            for k, use in [
                ("all", i >= 0),
                ("last", i == 7),
                ("retained", keep[i, c]),
                ("last_retained", keep[i, c] & (i == 7)),
            ]:
                counts.setdefault(k, {}).setdefault(m, np.zeros(3, int))
                counts[k][m] += tally(d[use])
    metrics = json.loads((root / "metrics.json").read_text())
    for m, t in counts["all"].items():
        assert np.isclose(t[1] / t[0], metrics[m]["all_rows"]["within3"])
    return {k: {m: v.tolist() for m, v in row.items()} for k, row in counts.items()}


def report(a, b, folder):
    res = {}
    for mesh, obj, mid, lo, hi in [
        (a, "0343", 60, 9500, 11000),
        (b, "0306B", 70, 8200, 9700),
    ]:
        for edge in (mid - 21, mid, mid + 21):
            key = f"{obj}-{edge}"
            res[key] = summarize(read(mesh), folder / key, edge, lo, hi)
    for obj in ("0343", "0306B", ""):
        for kind in ("all", "last", "retained", "last_retained"):
            print(obj, kind)
            for m in res[key][kind]:
                v = np.sum([r[kind][m] for k, r in res.items() if k.startswith(obj)], 0)
                print(m, v, np.round(v[1:] / v[0], 4))
    print(
        "Each triple records count, within 3, over 10. Retention uses the front mask for all."
    )
    (folder / "counts.json").write_text(json.dumps(res, indent=1) + "\n")
