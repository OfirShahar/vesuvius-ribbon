"""Matched native CT sections and surface samples. No gap filling."""
from itertools import product
import cv2
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from ribbon.surface import open_volume
from .sections import draw


def sample(path, vol, p):
    """Require every chunk in the trilinear footprint of each valid pixel."""
    ok = np.isfinite(p).all(-1)
    out = np.full(ok.shape, np.nan)
    if not ok.any():
        return out
    q = p[ok]
    a = np.floor(q).astype(int)
    lo = a.min(0)
    hi = a.max(0) + 2
    if (lo < 0).any() or (hi > vol.shape).any():
        raise ValueError("outside CT")
    for k in product(*(range(i // 128, (j - 1) // 128 + 1) for i, j in zip(lo, hi))):
        f = path.joinpath(*map(str, k))
        if f.exists() and f.stat().st_size == 128**3:
            continue
        start = np.array(k) * 128
        if ((a + 1 >= start) & (a < start + 128)).all(1).any():
            raise FileNotFoundError(f)
    data = vol[tuple(slice(i, j) for i, j in zip(lo, hi))]
    out[ok] = map_coordinates(data, (q - lo).T, order=1, output=float)
    return out


def dense(grid):
    y, x = np.mgrid[:161, :321]
    uv = np.stack([y / 20 + 2, x / 20]) * ((len(grid) - 1) / 10)
    p = np.stack(
        [
            map_coordinates(np.nan_to_num(g), uv, order=1)
            for g in grid.transpose(2, 0, 1)
        ],
        -1,
    )
    mask = map_coordinates(np.isfinite(grid[..., 0]).astype(float), uv, order=1)
    p[mask < 0.99999] = np.nan
    return p


def texture(path, vol, grid):
    p = dense(grid)
    n = np.cross(*np.gradient(p, axis=(0, 1)))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    v = np.mean([sample(path, vol, p + t * n) for t in (-1, 0, 1)], axis=0)
    ok = np.isfinite(v)
    base = gaussian_filter(np.nan_to_num(v), 7) / np.maximum(
        gaussian_filter(ok.astype(float), 7), 1e-8
    )
    output = np.zeros(v.shape, np.uint8)
    output[ok] = np.clip(128 + 4 * (v - base)[ok], 10, 255)
    return output


def panel(path, grids, name, out, report, learned=False):
    vol = open_volume(path)
    center = np.rint(grids[0][8, 8]).astype(int)
    z, y, x = center
    xy = sample(
        path,
        vol,
        np.moveaxis(np.mgrid[z : z + 1, y - 60 : y + 60, x - 60 : x + 60], 0, -1)[0],
    )
    low, high = np.percentile(xy, [1, 99.7])
    field = np.clip(235 * (xy - low) / max(high - low, 1), 0, 235).astype("u1")
    tile = cv2.resize(
        cv2.cvtColor(field, cv2.COLOR_GRAY2BGR),
        (240, 240),
        interpolation=cv2.INTER_NEAREST,
    )
    img = np.full((575, 1344, 3), 22, np.uint8)
    white = (238, 238, 238)

    def text(x, y, s, col=white, scale=0.53):
        cv2.putText(img, s, (x, y), 0, scale, col, 1, cv2.LINE_AA)

    pitch = 9.362 if name.startswith("0211") else 8.64
    text(
        10,
        26,
        f"PHerc{name}     /     row 6 section at ZYX {z} {y} {x}     /     {pitch} um per voxel",
        scale=0.66,
    )
    labels = [
        "Published mesh",
        "Recto frame",
        "Ribbon",
        "Ribbon selected" if learned else "Ribbon checked",
    ]
    colors = [(255, 213, 99), (40, 168, 255), (160, 240, 88), (160, 240, 88)]
    for i, (g, title, col) in enumerate(zip(grids, labels, colors)):
        left = 336 * i + 8
        text(left, 62, title, col, 0.67)
        pane = tile.copy()
        draw(pane, g, center, col)
        img[78:318, left + 40 : left + 280] = pane
        t = texture(path, vol, g)
        img[358:519, left : left + 321] = t[..., None]
        cv2.line(img, (left + 46, 310), (left + 46 + round(500 / pitch), 310), white, 2)
        if i:
            n, h, b = report[["recto", "front", "front_kept"][i - 1]]
            text(
                left,
                343,
                f"{h}/{n} within 3    {b} over 10" if n else "No vertices retained",
                scale=0.51,
            )
        else:
            text(left, 343, "Withheld geometry")
    text(
        10,
        542,
        "Top    Native XY, same contrast and plane. Bar 250 um.     Bottom    CT on each surface, local contrast, growth downward. Black indicates gaps.",
    )
    text(
        10,
        565,
        "Counts use eligible grid vertices. Textures use the full grid. Only the reference mesh is used to choose the XY plane. Source    Vesuvius Challenge.",
        scale=0.49,
    )
    if not cv2.imwrite(str(out / (name + ".png")), img):
        raise OSError(name)
