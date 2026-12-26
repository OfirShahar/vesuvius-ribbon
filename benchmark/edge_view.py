"""Paired CT plots on a fixed strip. Never fill unsupported surface coordinates."""
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from .boundary import ROWS, STATIONS, START, STOP, EDGE, axes
from .native import sample, open_volume
from .transects import base, image, lines, overlay, put

COLORS = {
    "Published": (247, 194, 95),
    "Recto": (41, 152, 255),
    "Ribbon": (121, 231, 98),
    "Checked": (136, 235, 217),
}


def flatten(path, vol, g):
    y, x = np.mgrid[:241, :1181]
    step = (len(g) - 1) // 59
    uv = np.stack([x / 20, 2 + y / 20]) * step
    valid = map_coordinates(np.isfinite(g[..., 0]).astype(float), uv, order=1) > 0.99999
    q = np.stack(
        [
            map_coordinates(np.nan_to_num(plane), uv, order=1)
            for plane in g.transpose(2, 0, 1)
        ],
        axis=-1,
    )
    q[~valid] = np.nan
    n = np.cross(*np.gradient(q, axis=(0, 1)))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-7)
    pieces = []
    for j in range(0, q.shape[1], 120):
        s = np.s_[:, j : j + 120]
        pieces.append(
            np.mean([sample(path, vol, q[s] + n[s] * t) for t in (-1, 0, 1)], 0)
        )
    v = np.hstack(pieces)
    ok = np.isfinite(v)
    avg = gaussian_filter(np.nan_to_num(v), 7) / np.maximum(
        gaussian_filter(ok.astype(float), 7), 1e-9
    )
    out = np.zeros(v.shape, "u1")
    out[ok] = np.clip(128 + 4 * (v - avg)[ok], 10, 255)
    return out


def render(mesh, seed, grids, marks, path, out):
    surfaces = {"Published": mesh[START:STOP, EDGE - 2 : EDGE + 13]}
    for k in ("Recto", "Ribbon", "Checked"):
        if k in grids:
            surfaces[k] = grids[k]
    vol = open_volume(path)
    sheet = np.full((172 + 292 * len(surfaces), 1222, 3), 23, "u1")
    put(
        sheet,
        (20, 34),
        "PHerc0306B    /    continuous growth at the lateral mesh boundary",
        size=0.87,
    )
    put(
        sheet,
        (20, 64),
        "Seed ends at column 351. Growth runs down. Horizontal axis follows mesh rows 39 to 98. Five section positions marked above each view.",
        size=0.50,
    )
    put(
        sheet,
        (20, 91),
        "Each view spans 10.19 x 2.07 mm nominally. Black indicates no surface. The bottom of the published texture is the reference limit.",
    )
    for i, (name, g) in enumerate(surfaces.items()):
        y = 145 + 292 * i
        put(sheet, (20, y - 13), name, COLORS[name], 0.63)
        for r in ROWS:
            x = 20 + 20 * (r - START)
            put(sheet, (x - 10, y - 11), str(r))
            cv2.line(sheet, (x, y - 6), (x, y - 1), (225, 225, 225), 1)
        flat = flatten(path, vol, g)
        sheet[y : y + 241, 20:1201] = flat[..., None]
        cv2.imwrite(str(out / (name + ".png")), flat)
    put(
        sheet,
        (20, len(sheet) - 45),
        "Native CT at normal offsets -1, 0, +1 with identical local contrast. The lower panels show hypotheses. Fiber texture alone cannot establish sheet identity.",
        size=0.46,
    )
    put(
        sheet,
        (20, len(sheet) - 18),
        "Source    Vesuvius Challenge    /    PHerc0306B   20250521133212    /    8.64 um per voxel    /    Private review",
    )
    cv2.imwrite(str(out / "surface.png"), sheet)
    for r in ROWS:
        img, pt = base(image(seed, r, path, vol), scale=3)
        views = []
        for name, g in surfaces.items():
            pic = img.copy()
            overlay(pic, pt, lines(seed, r, g), COLORS[name])
            for x, y in zip(STATIONS, marks["offsets"][str(r)]):
                if y is not None:
                    cv2.circle(pic, pt(x, y), 6, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.circle(pic, pt(x, y), 6, (249, 76, 235), 2, cv2.LINE_AA)
            put(pic, (5, 22), name, COLORS[name], 0.54)
            put(
                pic,
                (50, len(pic) - 5),
                f"PHerc0306B   row {r}   Z {int(axes(seed,r)[0][0])}    /    circles are visual estimates    /    native voxels",
            )
            views.append(pic)
        cv2.imwrite(str(out / f"xy-{r}.png"), np.vstack(views))
