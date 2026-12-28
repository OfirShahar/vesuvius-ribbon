"""Measure fresh within-window AUCs and report drift from published values."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from scipy.ndimage import map_coordinates
from . import windows


def bilinear(mesh, uv):
    ij = np.minimum(
        np.maximum(np.floor(uv).astype(int), 0), np.array(mesh.shape[:2]) - 2
    )
    i, j = ij.T
    a, b = (uv - ij).T[:, :, None]
    x, y, z, w = mesh[i, j], mesh[i + 1, j], mesh[i, j + 1], mesh[i + 1, j + 1]
    mix = w + x - y - z
    return x + a * (y - x) + b * (z - x) + a * b * mix, np.stack(
        [y - x + b * mix, z - x + a * mix], -1
    )


def project_ink(p, mesh, uv):
    xy = uv.copy().astype("d")
    for _ in range(5):
        x, J = bilinear(mesh, xy)
        step = (np.linalg.pinv(J) @ (p - x)[..., None])[..., 0]
        xy = np.clip(uv + np.clip(xy - uv + step, -2, 2), 0.10, 12.85)
    return xy


def auc(y, s):
    assert y.dtype == bool and 0 < y.sum() < len(y)
    return (rankdata(s)[y].mean() - (y.sum() + 1) * 0.5) / (~y).sum()


def scorecase(pred, gs, uv, p, y):
    vals = []
    for mode in [True, False]:
        for g, im in zip([*gs, gs[0]], pred.transpose(1, 0, 2, 3)):
            xy = project_ink(p, g, uv) if mode else uv
            vals.append(
                [
                    auc(
                        y,
                        map_coordinates(pic, (xy * 20 - 2).T, order=1, mode="nearest"),
                    )
                    for pic in im
                ]
            )
    return np.array(vals).reshape(2, 4, 2)


def score(out, predictions, window):
    rows = windows()
    changes = []
    for r in rows:
        ix = r["ix"]
        if r["status"] != "ok" or (window is not None and window != ix):
            continue
        pred = np.load(predictions / f"{ix}.npy")
        if pred.shape != (2, 4, 256, 256) or not np.isfinite(pred).all():
            raise ValueError(f"Bad prediction for {ix}")
        with np.load(out / "queries" / f"{ix}.npz") as inputs:
            new = scorecase(pred, **inputs)
        changes.append(np.abs(new - r["auc"]).max())
        r["auc"] = new.tolist()
    if not changes:
        raise ValueError("No matching eligible window")
    print(
        f"{len(changes)} windows. Largest absolute per-window AUC difference {max(changes):.8g}"
    )
    if window is None:
        with (out / "rescored.json").open("x") as f:
            json.dump(rows, f, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--window", type=int)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    score(args.out, args.predictions or args.out / "preds", args.window)
