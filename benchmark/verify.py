"""Run and score the return test from the stored meshes."""

import json
import numpy as np
from scipy.ndimage import minimum_filter
from ribbon.surface import read
from benchmark.score import distance
from benchmark.report import tally


def evaluate(folder, edge, mesh, lo, hi):
    eligible = minimum_filter(np.isfinite(mesh).all(-1), size=5, mode="constant")
    eligible &= (mesh[..., 0] >= lo + 20) & (mesh[..., 0] < hi - 20)
    total = np.zeros((2, 2, 3), int)
    for sign in (1, -1):
        base = folder / str(sign)
        kept = read(base / "checked.tifxyz")[::sign][3:]
        idx = edge + sign * np.arange(1, 9)
        i, c = np.nonzero(eligible[idx] & np.isfinite(kept).all(-1))
        for j, name in enumerate(("checked", "greedy")):
            p = read(base / (name + ".tifxyz"))[::sign][3:]
            d = distance(p[i, c], mesh, idx[i], c)
            total[j] += [tally(d), tally(d[i == 7])]
    return total


def verify(a, b, root):
    res = {}
    for mesh, obj, mid, lo, hi in [
        (a, "0343", 60, 9500, 11000),
        (b, "0306B", 70, 8200, 9700),
    ]:
        for edge in (mid - 21, mid, mid + 21):
            key = f"{obj}-{edge}"
            res[key] = evaluate(root / key, edge, read(mesh), lo, hi).tolist()
    for obj in ("0343", "0306B", ""):
        tally_sum = np.sum([v for k, v in res.items() if k.startswith(obj)], axis=0)
        print(obj, "front then greedy, all then last", tally_sum)
        print(tally_sum[:, :, 1:] / tally_sum[:, :, :1])
    (root / "return.json").write_text(json.dumps(res, indent=1) + "\n")
