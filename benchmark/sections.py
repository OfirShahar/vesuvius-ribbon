"""XY intersections at fixed quantiles of every held-out strip. Background is M7."""

import cv2
import numpy as np
import zarr

from ribbon.surface import read
from ribbon.screen import trim


def draw(pic, grid, center, color):
    # Split each quad on its main diagonal. Ignore triangles touching holes.
    p = grid - center
    for a, b, c in [
        (p[:-1, :-1], p[1:, :-1], p[1:, 1:]),
        (p[:-1, :-1], p[:-1, 1:], p[1:, 1:]),
    ]:
        tri = np.stack([a, b, c], -2).reshape(-1, 3, 3)
        z = tri[:, :, 0]
        for t in tri[(z.min(1) <= 0) & (z.max(1) > 0)]:
            xy = []
            for i, j in ((0, 1), (1, 2), (2, 0)):
                u, v = t[i], t[j]
                if (u[0] > 0) != (v[0] > 0):
                    cut = u - u[0] / (v[0] - u[0]) * (v - u)
                    xy.append(tuple(np.rint((cut[:0:-1] + 60) * 2 + 0.5).astype(int)))
            cv2.line(pic, *xy, color, 2, cv2.LINE_AA)


def gallery(mesh, vol, folder, edge):
    rows = []
    for sign in (1, -1):
        d = folder / str(sign)
        ref = mesh[edge + sign * np.arange(-2, 9)]
        surfaces = [
            ref,
            read(d / "greedy.tifxyz"),
            read(d / "front.tifxyz"),
            trim(d, sign)[0],
        ]
        cols = np.flatnonzero(np.isfinite(ref[8, :, 0]))
        for frac in (0.25, 0.5, 0.75):
            j = cols[round(frac * (len(cols) - 1))]
            center = np.rint(ref[8, j]).astype(int)
            z, y, x = center
            field = vol[z, y - 60 : y + 60, x - 60 : x + 60]
            tile = cv2.resize(
                cv2.cvtColor(field // 2, cv2.COLOR_GRAY2BGR),
                (240, 240),
                interpolation=cv2.INTER_NEAREST,
            )
            band = np.full((286, 960, 3), 23, np.uint8)
            for i, (name, p) in enumerate(
                zip(("reference", "nearest", "front", "trimmed"), surfaces)
            ):
                pane = tile.copy()
                color = [
                    (252, 201, 62),
                    (35, 152, 255),
                    (140, 245, 59),
                    (140, 245, 59),
                ][i]
                draw(pane, p[:, max(0, j - 12) : j + 13], center, color)
                band[46:, i * 240 : i * 240 + 240] = pane
                cv2.putText(
                    band, name, (i * 240 + 8, 39), 0, 0.56, color, 1, cv2.LINE_AA
                )
            label = f"{folder.name}    direction {sign:+}   col {j}   ZYX {z} {y} {x}    M7 prediction    width 120 vox"
            cv2.putText(band, label, (7, 17), 0, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
            rows.append(band)
    cv2.imwrite(str(folder / "xy.png"), np.vstack(rows))
