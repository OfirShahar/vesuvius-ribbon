"""Regenerate the summary plot from the released window scores."""

import argparse
from pathlib import Path
import numpy as np
import cv2
from . import windows
from .stats import summarize


def plot(path):
    rows = windows()
    d = summarize(rows)
    W, H = 1080, 586
    im = np.full((H * 2, W * 2, 3), (250, 250, 248), "u1")
    ink = (57, 44, 32)
    gray = (108, 93, 79)
    blue = (155, 102, 17)
    red = (37, 97, 185)

    def txt(x, y, t, scale=0.52, color=ink, bold=False):
        cv2.putText(
            im,
            t,
            (x * 2, y * 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale * 2,
            color,
            3 if bold else 2,
            cv2.LINE_AA,
        )

    def line(x, y, X, Y, c, t=1):
        cv2.line(im, (x * 2, y * 2), (X * 2, Y * 2), c, t * 2, cv2.LINE_AA)

    def x(v):
        return int(385 + (v + 0.04) * 3080)

    txt(36, 47, "Ink detection after surface extension", 0.94, ink, True)
    txt(
        37,
        81,
        "Difference in ROC AUC between Ribbon and the two-row control. Positive values favor Ribbon.",
        0.54,
        gray,
    )
    txt(38, 132, "Reader V3", 0.58, blue, True)
    txt(256, 132, "Windows", 0.49, gray)
    txt(941, 132, "Change", 0.49, gray)
    for tick in [-0.04, -0.02, 0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12]:
        xx = x(tick)
        line(xx, 146, xx, 476, (215, 213, 211) if tick else gray, 1 if tick else 2)
        txt(xx - 22, 502, f"{tick:+.2f}" if tick else " 0", 0.44, gray)

    def draw(y, label, n, a, ci, color):
        txt(38, y + 6, label, 0.52, ink, True)
        txt(266, y + 6, str(n), 0.5, gray)
        lo, hi = ci
        line(x(lo), y, x(hi), y, color, 3)
        for u in (lo, hi):
            line(x(u), y - 7, x(u), y + 7, color, 2)
        cv2.circle(im, (x(a) * 2, y * 2), 15, color, -1, cv2.LINE_AA)
        txt(936, y + 6, f"{a:+.4f}", 0.54, color, True)

    for y, (o, t) in zip([176, 232], d["scrolls"].items()):
        a = np.array(t["auc"])[0]
        draw(
            y,
            "PHerc. " + str(int(o)),
            t["counts"]["ok"],
            a[1, 0] - a[2, 0],
            np.array(d["intervals"][o + "-512"]["ci"])[:, 0],
            blue,
        )
    draw(
        290,
        "Both scrolls",
        238,
        d["delta"][0][0],
        np.array(d["intervals"]["512"])[:, 0],
        blue,
    )
    trim = [
        r for r in rows if r["mesh"] != "20260221022814-auto_grown_20260220174252405"
    ]
    omit = summarize(trim)
    draw(
        352,
        "Omit smallest mesh",
        230,
        omit["delta"][0][0],
        np.array(omit["intervals"]["512"])[:, 0],
        red,
    )
    line(38, 388, 1042, 388, (201, 198, 194))
    txt(38, 425, "Reader V4", 0.58, blue, True)
    draw(
        456,
        "Both scrolls",
        238,
        d["delta"][0][1],
        np.array(d["intervals"]["512"])[:, 1],
        blue,
    )
    txt(
        37,
        542,
        "Equal mesh weights within each scroll, equal scroll weights overall. Bars show paired 95% intervals",
        0.49,
        gray,
    )
    txt(
        37,
        566,
        "from 10,000 spatial resamples of 512-voxel blocks. The omission check was exploratory.",
        0.49,
        gray,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
    if not ok:
        raise ValueError("PNG encoding failed")
    with path.open("xb") as f:
        f.write(buf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    plot(parser.parse_args().path)
