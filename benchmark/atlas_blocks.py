"""Post-hoc sensitivity to spatial grouping, holding the two scrolls fixed."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from .atlas_inputs import BANDS


def block_totals(records, pitch):
    bins = {}
    for name, rec in sorted(records.items()):
        if rec["status"] != "complete":
            continue
        center = re.fullmatch(r"PHerc\w+-x(\d+)-y(\d+)-z(\d+)", name)
        key = tuple(int(x) // pitch for x in center.groups())
        values = rec["stats"]
        a, b, c, d, s, t = (
            values[k]
            for k in ("front", "roll", "front_end", "roll_end", "checked", "support")
        )
        if s[0] != t[0] or a[0] != b[0] or c[0] != d[0]:
            raise ValueError(name)
        bins.setdefault(key, np.zeros(7))
        bins[key] += [
            a[0],
            a[1] - b[1],
            c[0],
            c[1] - d[1],
            s[0],
            s[1] - t[1],
            s[2] - t[2],
        ]
    return np.stack(list(bins.values()))


def compare(folder, pitch, draws=10000):
    rng = np.random.default_rng(20261226)
    point = np.zeros(7)
    trials = np.zeros((draws, 7))
    counts = {}
    for obj in BANDS:
        records = json.loads((folder / (obj + ".json")).read_text())
        blocks = block_totals(records, pitch)
        counts[obj] = n = len(blocks)
        point += blocks.sum(0)
        trials += rng.multinomial(n, np.full(n, 1 / n), size=draws) @ blocks
    stats = {}
    for name, j, k in [
        ("raw_hits", 1, 0),
        ("endpoint_hits", 3, 2),
        ("screen_hits", 5, 4),
        ("screen_severe", 6, 4),
    ]:
        interval = np.percentile(100 * trials[:, j] / trials[:, k], [2.5, 97.5])
        stats[name] = [
            round(float(v), 4) for v in [100 * point[j] / point[k], *interval]
        ]
    return dict(blocks=counts, percentage_points=stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    a = ap.parse_args()
    print(json.dumps({str(p): compare(a.folder, p) for p in [512, 1024]}, indent=2))
