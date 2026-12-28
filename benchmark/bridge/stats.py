import json, sys
from pathlib import Path
import numpy as np
from .cases import OBJECTS, cohort


def report(split, folder, offline=False):
    d = {}
    for obj in OBJECTS[split]:
        if offline:
            data = json.loads(Path(__file__).with_name("metrics.json").read_text())[obj]
            a = {k: np.array(v) for k, v in data["scores"].items()}
            center = np.array(data["blocks"])
            ids = cohort()[obj]["used"]
            if any(t.shape != (len(ids), 5) for t in a.values()):
                raise ValueError(obj)
        else:
            a = dict(np.load(folder / (obj + "-metrics.npz")))
            ids = a.pop("ids")
            center = a.pop("centers")
        complete = cohort()[obj]["complete"]
        d[obj] = (a, center, len(ids) / complete)

    def summary(s):
        return np.r_[s[:, :3].mean(0) * 100, np.median(s[:, 3]), s[:, 4].mean()]

    macro = {key: np.mean([summary(a[key]) for a, c, v in d.values()], 0) for key in a}
    base = max(
        [key for key in macro if key not in ("path", "bridge", "regularized")],
        key=lambda k: macro[k][0],
    )
    print(
        "Equal scroll mean. Within 3 %, beyond 10 %, close cells %, median seam error, mean distance"
    )
    for key, values in macro.items():
        print(f"{key:14}", *(f"{s:8.3f}" for s in values))
    print("Primary comparison", base)
    print("Coverage, delta (pp), Wins, ties, losses")
    deltas = []
    details = {}
    for obj, (a, center, coverage) in d.items():
        diff = (a["bridge"][:, :3] - a[base][:, :3]) * 100
        deltas.append(diff.mean(0))
        print(
            obj,
            round(coverage, 4),
            np.round(diff.mean(0), 3),
            int((diff[:, 0] > 0).sum()),
            int((diff[:, 0] == 0).sum()),
            int((diff[:, 0] < 0).sum()),
        )
    for width in [512, 1024]:
        rng = np.random.default_rng(20261228)
        reps = []
        for obj, (a, center, coverage) in d.items():
            diff = (a["bridge"][:, :3] - a[base][:, :3]) * 100
            if offline:
                b = center[:, 0 if width == 512 else 1]
            else:
                _, b = np.unique(
                    np.floor(center / width).astype(int), axis=0, return_inverse=True
                )
            counts = np.bincount(b)
            n = len(counts)
            sums = np.zeros((n, 3))
            np.add.at(sums, b, diff)
            w = rng.multinomial(n, np.full(n, 1 / n), size=10000)
            reps.append((w @ sums) / (w @ counts)[:, None])
            print(
                width,
                obj,
                n,
                "blocks",
                np.round(np.percentile(reps[-1][:, 0], [2.5, 97.5]), 3),
            )
        ci = np.percentile(np.mean(reps, axis=0), [2.5, 97.5], axis=0)
        details[width] = ci.tolist()
        print(width, "paired intervals", np.round(ci, 3))
    delta = np.mean(deltas, 0)
    checks = dict(
        gain=delta[0] >= 2,
        positive=all(t[0] > 0 for t in deltas),
        ci=details[512][0][0] > 0,
        severe=delta[1] <= 0,
        seam=macro["bridge"][3] < macro["half"][3],
        coverage=all(v >= 0.8 for a, c, v in d.values()),
    )
    checks = {k: bool(v) for k, v in checks.items()}
    print("checks", checks)
    summary = dict(
        base=base,
        means={k: v.tolist() for k, v in macro.items()},
        delta=delta.tolist(),
        ci=details,
        checks=checks,
    )
    if not offline:
        (folder / "stats.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    report("test", None, offline=True)
