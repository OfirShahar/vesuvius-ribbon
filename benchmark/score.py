"""Score saved extensions against hidden mesh rows. Never imported by the tracker."""

import json
import numpy as np
import cv2
from scipy.ndimage import minimum_filter
from ribbon.surface import read, SUB

METHODS = (
    "linear",
    "greedy",
    "single",
    "joint",
    "march",
    "roll",
    "independent",
    "front",
)


def distance(p, mesh, r, c):
    # Gauss-Newton projection to the bilinear surface within +/-2 grid cells.
    uv = np.stack([r, c], -1).astype(float)
    xy = uv.copy()
    for iteration in range(6):
        ij = np.floor(xy).astype(int)
        ij = np.minimum(ij, np.stack([r, c], -1) + 1)
        i, j = ij.T
        a, b = (xy - ij).T[:, :, None]
        x, y, z, w = mesh[i, j], mesh[i + 1, j], mesh[i, j + 1], mesh[i + 1, j + 1]
        mix = w + x - y - z
        err = p - (x + a * (y - x) + b * (z - x) + a * b * mix)
        if iteration == 5:
            break
        jac = np.stack([y - x + b * mix, z - x + a * mix], -1)
        xy = uv + np.clip(
            xy - uv + (np.linalg.pinv(jac) @ err[..., None])[..., 0], -2, 2
        )
    return np.linalg.norm(err, axis=-1)


def stats(values):
    return dict(
        n=len(values),
        produced=int(np.isfinite(values).sum()),
        within3=float(np.mean(values <= 3)),
        over10=float(np.mean(values > 10)),
        median=float(np.median(values)),
        p90=float(np.percentile(values, 90)),
    )


def score(mesh, edge, zlo, zhi, out):
    eligible = minimum_filter(np.isfinite(mesh).all(-1), size=5, mode="constant")
    eligible &= (mesh[..., 0] >= zlo + 20) & (mesh[..., 0] < zhi - 20)
    arrays = []
    panels = []
    for sign in (1, -1):
        folder = out / str(sign)
        archive = np.load(folder / "paths.npz")
        mask = archive["mask"]
        hits = archive["hits"]
        n = len(hits) // SUB
        rows = edge + sign * np.arange(1, n + 1)
        if rows.min() < 0 or rows.max() >= len(mesh):
            raise ValueError("reference too small")
        ok = eligible[rows] & mask
        i, c = np.nonzero(ok)
        errors = []
        jumps = []
        images = []
        for method in METHODS:
            p = read(folder / (method + ".tifxyz"))[::sign]
            np.testing.assert_allclose(
                p[:3], mesh[edge + sign * np.arange(-2, 1)], equal_nan=True
            )
            p = p[3:]
            valid = np.isfinite(p[i, c]).all(-1)
            dist = np.full(len(i), np.inf)
            dist[valid] = distance(
                p[i[valid], c[valid]], mesh, rows[i[valid]], c[valid]
            )
            e = np.full(ok.shape, np.nan)
            e[ok] = np.nan_to_num(dist, nan=np.inf)
            errors.append(e)
            gap = np.linalg.norm(np.diff(p, axis=1), axis=-1)
            jumps.append((gap > 30) & ok[:, 1:] & ok[:, :-1])
            pic = np.zeros((*e.shape, 3), np.uint8)
            pic[e <= 3] = (130, 190, 30)
            pic[(e > 3) & (e <= 10)] = (20, 188, 245)
            pic[e > 10] = (94, 65, 214)
            pic = cv2.resize(pic, (3 * len(mask), 72), interpolation=cv2.INTER_NEAREST)
            panel = np.full((77, pic.shape[1] + 128, 3), 25, np.uint8)
            panel[:72, 128:] = pic
            cv2.putText(panel, method, (8, 41), 0, 0.7, (245, 245, 245), 1, cv2.LINE_AA)
            images.append(panel)
        title = np.full((40, images[0].shape[1], 3), 25, np.uint8)
        cv2.putText(
            title,
            f"edge {edge}    direction {sign:+d}    green <=3 vox    amber 3-10    red >10    dark unscored",
            (9, 26),
            0,
            0.63,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        panels.extend([title] + images)
        arrays.append((np.stack(errors), np.stack(jumps), ok))
    cv2.imwrite(str(out / "review.png"), np.vstack(panels))
    errors, jumps, ok = [np.concatenate(x, axis=-1) for x in zip(*arrays)]
    res = {}
    for name, e, j in zip(METHODS, errors, jumps):
        res[name] = dict(
            all_rows=stats(e[ok]),
            last=stats(e[-1, ok[-1]]),
            jumps30=int(j.sum()),
            hits_by_row=[stats(v[m])["within3"] for v, m in zip(e, ok)],
        )
    res["eligible_edges"] = int(sum((m[:, 1:] & m[:, :-1]).sum() for _, _, m in arrays))
    rng = np.random.default_rng(20261225)
    for k in range(len(METHODS) - 1):
        delta = (errors[-1, -1] <= 3).astype(int) - (errors[k, -1] <= 3)
        # Opposite extensions at the same columns remain paired.
        block = (np.arange(len(delta)) % (len(delta) // 2)) // 32
        counts = np.bincount(block, ok[-1])
        gain = np.bincount(block, delta)
        idx = rng.integers(len(gain), size=(10000, len(gain)))
        diff = gain[idx].sum(1) / counts[idx].sum(1)
        res[METHODS[k]]["front_minus_last_ci"] = np.percentile(
            diff, [2.5, 97.5]
        ).tolist()
    (out / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    for k in METHODS:
        a = res[k]
        print(
            k,
            *(
                round(a[s][t], 4)
                for s in ("last", "all_rows")
                for t in ("within3", "over10")
            ),
            a["jumps30"],
            a.get("front_minus_last_ci"),
        )
