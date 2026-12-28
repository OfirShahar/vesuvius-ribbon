"""Recompute paired ROC AUC summaries and block intervals from per-window scores."""

from collections import Counter
import numpy as np


def summarize(rows, draws=10000):
    """Average within meshes, then scrolls. Bootstrap paired spatial blocks."""
    if draws < 1:
        raise ValueError("Positive bootstrap size required")
    obj = sorted({r["obj"] for r in rows})
    groups = {o: [r for r in rows if r["obj"] == o] for o in obj}
    info = {}
    for o, g in groups.items():
        ok = [r for r in g if r["status"] == "ok"]
        labels = np.array([r["mesh"] for r in ok])
        meshes = sorted(set(labels))
        assert len(meshes) == len({r["mesh"] for r in g})
        a = np.array([r["auc"] for r in ok])
        if a.shape != (len(ok), 2, 4, 2) or not ((0 <= a) & (a <= 1)).all():
            raise ValueError("Invalid AUC matrix")
        meshstats = {
            s: dict(
                windows=int((labels == s).sum()), auc=a[labels == s].mean(0).tolist()
            )
            for s in meshes
        }
        avg = np.mean([t["auc"] for t in meshstats.values()], axis=0)
        info[o] = dict(
            counts=dict(Counter(r["status"] for r in g)),
            meshes=meshstats,
            candidates=len(g),
            complete=sum(r["status"] != "missingCT" for r in g),
            sites=sum(r["n"] for r in ok),
            ink=sum(r["ink"] for r in ok),
            geo=np.array([r["geo"] for r in g]).sum(0).tolist(),
            auc=avg.tolist(),
        )
    mean = np.mean([info[o]["auc"] for o in obj], axis=0)
    delta = mean[:, 1] - mean[:, 2]
    intervals = {}
    for width in [512, 1024]:
        rng = np.random.default_rng(20261227)
        boot = []
        for o, g in groups.items():
            ok = [r for r in g if r["status"] == "ok"]
            a = np.array([r["auc"] for r in ok])
            diff = (a[:, :, 1] - a[:, :, 2]).reshape(len(a), 4)
            _, midx = np.unique([r["mesh"] for r in ok], return_inverse=True)
            coords = np.array([r["block" + str(width)] for r in ok])
            blocks, bidx = np.unique(coords, axis=0, return_inverse=True)
            n = len(blocks)
            # A sampled block contributes to every mesh it intersects.
            sums = np.zeros((n, midx.max() + 1, 4))
            counts = np.zeros(sums.shape[:2])
            np.add.at(sums, (bidx, midx), diff)
            np.add.at(counts, (bidx, midx), 1)
            assert np.allclose(
                (sums.sum(0) / counts.sum(0)[:, None]).mean(0),
                np.diff(np.array(info[o]["auc"])[:, [2, 1]], axis=1).reshape(4),
            )
            sims = []
            rejected = 0
            # Condition on each mesh appearing at least once. Keep the RNG
            # stream stable by requesting only the remaining draws.
            while sum(map(len, sims)) < draws:
                w = rng.multinomial(
                    n, np.full(n, 1 / n), size=draws - sum(map(len, sims))
                )
                good = (w @ counts > 0).all(1)
                rejected += int((~good).sum())
                w = w[good]
                sims.append(
                    (
                        (w @ sums.reshape(n, -1)).reshape(len(w), counts.shape[1], 4)
                        / (w @ counts)[:, :, None]
                    ).mean(1)
                )
            sample = np.concatenate(sims)
            boot.append(sample)
            intervals[f"{o}-{width}"] = dict(
                blocks=n,
                redraws=rejected,
                ci=np.percentile(sample, [2.5, 97.5], axis=0).tolist(),
            )
        intervals[str(width)] = np.percentile(
            np.mean(boot, axis=0), [2.5, 97.5], axis=0
        ).tolist()
    checks = {
        "gain": delta[0, 0] >= 0.02,
        "CI": intervals["512"][0][0] > 0,
        "v4": delta[0, 1] > 0,
        "complete": sum(v["complete"] for v in info.values()) >= 0.8 * len(rows),
    }
    for o, v in info.items():
        ref, ribbon, roll, rev = np.array(v["auc"])[0, :, 0]
        checks[o + " gain"] = ribbon > roll
        checks[o + " reference"] = ref >= 0.7
        checks[o + " orientation"] = ref > rev
    return dict(
        order="projected / nominal, reference / Ribbon / roll / reversed reference, V3 / V4. CI columns projected V3 V4 nominal V3 V4. Geometry Ribbon / roll total close severe across all complete M7 grids.",
        scrolls=info,
        macro=mean.tolist(),
        delta=delta.tolist(),
        intervals=intervals,
        checks={k: bool(v) for k, v in checks.items()},
        passed=all(checks.values()),
    )
