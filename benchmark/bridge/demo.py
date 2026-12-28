"""Run Ribbon Bridge on masked rows of a PHerc. 211 segment with optional CT views."""

import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from ribbon.bridge import CheckedVolume, MODEL, DIGEST, correct, features
from ribbon.surface import read, write
from benchmark.demo import MESH, prepare
from .score import measure


def runs(anchors):
    """Return maximal runs of adjacent nine-column interiors with complete anchors."""

    def complete(j):
        return np.isfinite(anchors[:, 9 * j : 9 * j + 13]).all()

    for ok, group in groupby(range(30), key=complete):
        if ok:
            ids = list(group)
            yield slice(9 * ids[0], 9 * ids[-1] + 13)


def tiles(g):
    return np.stack([g[:, j : j + 13] for j in range(0, g.shape[1] - 12, 9)])


def render(path, out, grids, changes):
    import cv2
    from benchmark.wide_views import (
        open_volume,
        surface,
        section,
        save,
        put,
        LABELS,
        COLORS,
        COLUMNS,
    )

    vol = open_volume(path)
    panel = np.full((540, 1380, 3), 24, np.uint8)
    put(
        panel,
        18,
        32,
        "PHerc. 211    /    same hidden rows 62 to 73    /    CT sampled on each mesh",
        size=0.8,
    )
    for i, (name, g) in enumerate(grids.items()):
        img = surface(path, vol, g, height=221, width=5461, first=3, factor=1)
        save(out / f"{name}.png", img)
        y = 72 + 105 * i
        put(panel, 18, y, LABELS[name], COLORS[name])
        small = cv2.resize(img, (1365, 55), interpolation=cv2.INTER_AREA)
        panel[y + 10 : y + 65, 7:1372] = small[..., None]
    put(
        panel,
        18,
        388,
        "Change in sites within 3 voxels per window (out of 108)    /    green = gain, orange = loss",
    )
    for j, change in enumerate(changes):
        x = 7 + (9 * j + 2) * 5
        if change is None:
            put(panel, x, 453, "n/a", size=0.5)
            continue
        cv2.rectangle(
            panel,
            (x, 451),
            (x + 41, 451 - change),
            COLORS["bridge" if change >= 0 else "half"],
            -1,
        )
        put(panel, x, 490, f"{change:+d}", size=0.5)
    put(
        panel,
        18,
        524,
        "Vesuvius Challenge   /   black = no proposal    /    open individual images at native resolution for fibers",
    )
    save(out / "overview.png", panel)
    valid = [j for j in range(30) if changes[j] is not None]
    for c in [
        *COLUMNS,
        *[16 + 9 * f(valid, key=changes.__getitem__) for f in (max, min)],
    ]:
        section(path, vol, grids, 68, c, out, row0=59)


def demo(inputs, out, fetch=False, views=False):
    if out.exists():
        raise FileExistsError(out)
    if sha256(MODEL.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Model checksum mismatch")
    data = inputs / "native"
    prepare(inputs, data, fetch, views)
    volume = CheckedVolume(data / "m7")
    anchors = read(inputs / MESH)[[59, 60, 61, 74, 75, 76], 10:284]
    spans = list(runs(anchors))
    if spans != [slice(0, 166), slice(180, 274)]:
        raise ValueError("Unexpected anchor mask")
    out.mkdir(parents=True)
    methods = ("chord", "half", "bridge")
    for s in spans:
        folder = out / str(s.start + 10)
        left, right = anchors[:3, s], anchors[3:, s]
        write(folder / "before.tifxyz", left, [0.05] * 2)
        write(folder / "after.tifxyz", right, [0.05] * 2)
        x = features(left, right, volume)
        half = np.concatenate([x["front"][:6], x["back"][6:]])
        for name, p in zip(methods, (x["chord"], half, correct(MODEL, **x))):
            p[:, [0, 1, -2, -1]] = np.nan
            write(
                folder / f"{name}.tifxyz", np.concatenate([left, p, right]), [0.05] * 2
            )

    # Only access the withheld rows after both methods have written both strips.
    ref = read(inputs / MESH)[59:77, 10:284]
    grids = {"published": ref}
    changes = [None] * 30
    scores = {}
    for name in methods:
        grids[name] = np.full_like(ref, np.nan)
        counts = []
        far = 0
        for s in spans:
            g = read(out / str(s.start + 10) / f"{name}.tifxyz")
            grids[name][:, s] = g
            _, d = measure(tiles(ref[:, s]), tiles(g[3:-3]))
            close = (d <= 3).sum((1, 2)).tolist()
            counts.extend(close)
            far += int((d > 10).sum())
            if name == "chord":
                continue
            for j, n in enumerate(close, s.start // 9):
                changes[j] = -n if name == "half" else changes[j] + n
        scores[name] = dict(sites=len(counts) * 108, close=sum(counts), far=far)
    report = json.dumps(dict(scores=scores, paired_changes=changes), indent=2)
    (out / "scores.json").write_text(report + "\n")
    print(scores)
    if views:
        grids.pop("chord")
        render(data / "0211", out, grids, changes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, default=Path("inputs"))
    ap.add_argument("--out", type=Path, default=Path("run/bridge-demo"))
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--views", action="store_true")
    demo(**vars(ap.parse_args()))
