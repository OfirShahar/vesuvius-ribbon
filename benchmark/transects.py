"""Seed-only views and intersections with fixed native CT sections."""
from pathlib import Path
import cv2
import numpy as np
from .boundary import ROWS, STATIONS, axes, plane
from .native import open_volume, sample


def lines(seed, row, mesh):
    center, d, n = axes(seed, row)
    p = mesh - center
    segments = []
    for group in [
        (p[:-1, :-1], p[1:, :-1], p[1:, 1:]),
        (p[:-1, :-1], p[:-1, 1:], p[1:, 1:]),
    ]:
        tri = np.stack(group, -2).reshape(-1, 3, 3)
        z = tri[..., 0]
        for t in tri[(z.min(1) <= 0) & (z.max(1) > 0)]:
            pair = []
            for u, v in zip(t, np.roll(t, 1, axis=0)):
                if (u[0] > 0) != (v[0] > 0):
                    q = u - u[0] / (v[0] - u[0]) * (v - u)
                    pair.append((q @ d, q @ n))
            segments.append(pair)
    return np.array(segments).reshape(-1, 2, 2)


def hits(segs, x):
    points = []
    for (a, b), (c, d) in segs:
        if min(a, c) <= x < max(a, c):
            points.append(float(b + (x - a) * (d - b) / (c - a)))
    return sorted(set(round(t, 4) for t in points))


def image(seed, row, path, vol):
    v = sample(path, vol, plane(seed, row))
    lo, hi = np.percentile(v, [1, 99.7])
    return np.clip((v - lo) * 248 / (hi - lo), 0, 248).astype("u1")


def put(im, p, s, color=(236, 236, 236), size=0.5):
    cv2.putText(im, s, p, 0, size, color, 1, cv2.LINE_AA)


def base(field, scale=4):
    w, h = 301 * scale, 141 * scale
    img = np.full((h + 51, w + 89, 3), 25, "u1")
    img[31 : 31 + h, 46 : 46 + w] = cv2.resize(
        field, (w, h), interpolation=cv2.INTER_LINEAR
    )[..., None]

    def pt(u, v):
        return np.rint(
            [46 + (u + 45.5) * scale - 0.5, 31 + (v + 70.5) * scale - 0.5]
        ).astype(int)

    for u in (0, *STATIONS):
        x, _ = pt(u, 0)
        put(img, (x - 10, 22), str(u))
        cv2.line(img, (x, 31), (x, 30 + h), (130, 110, 65), 1)
    for v in range(-60, 61, 10):
        _, y = pt(0, v)
        for x in (7, w + 50):
            put(img, (x, y + 5), str(v), size=0.43)
        for u in (0, *STATIONS):
            x, _ = pt(u, v)
            cv2.line(img, (x - 3, y), (x + 3, y), (194, 159, 81), 1)
    return img, pt


def overlay(img, pt, segs, color):
    for (x, y), (u, v) in segs:
        ok, a, b = cv2.clipLine(
            (46, 31, img.shape[1] - 89, img.shape[0] - 51), pt(x, y), pt(u, v)
        )
        if ok:
            cv2.line(img, a, b, color, 2, cv2.LINE_AA)


def trace(seed, path, out):
    vol = open_volume(path)
    out.mkdir(parents=True, exist_ok=False)
    for r in ROWS:
        img, pt = base(image(seed, r, path, vol))
        overlay(img, pt, lines(seed, r, seed), (30, 210, 255))
        put(img, (4, 22), f"r{r}")
        put(
            img,
            (50, len(img) - 4),
            f"PHerc0306B   XY   Z {int(axes(seed,r)[0][0])}     Seed only    /    axes in native voxels, positive down",
        )
        cv2.imwrite(str(out / f"ct-{r}.png"), img)
    from .annotate import write

    write(out)
