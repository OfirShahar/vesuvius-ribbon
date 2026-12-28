"""Generate the full-cohort paired change plot from the compact score table."""

import json
from pathlib import Path
import sys
import cv2
import numpy as np


def plot(output):
    data = json.loads(Path(__file__).with_name("metrics.json").read_text())
    img = np.full((1240, 2200, 3), 250, "u1")
    dark = (60, 46, 31)
    grey = (108, 93, 80)
    blue = (166, 109, 12)
    orange = (46, 93, 188)

    def txt(x, y, s, size=0.5, col=dark, b=False):
        cv2.putText(
            img,
            s,
            (2 * x, 2 * y),
            cv2.FONT_HERSHEY_SIMPLEX,
            size * 2,
            col,
            3 if b else 2,
            cv2.LINE_AA,
        )

    def line(x, y, u, v, col, t=1):
        cv2.line(img, (x * 2, y * 2), (u * 2, v * 2), col, t * 2, cv2.LINE_AA)

    txt(32, 46, "Bridging 12 missing rows on a papyrus surface", 0.91, dark, True)
    txt(
        33,
        80,
        "Each mark is one patch. Change in vertices within three voxels of the trace, out of 108 sites per patch.",
        0.54,
        grey,
    )
    txt(32, 124, "Reference agreement", 0.57, dark, True)
    for x, s in [
        (340, "Halfway join"),
        (535, "Bridge"),
        (702, "Change"),
        (881, "Over 10 voxels"),
    ]:
        txt(x, 124, s, 0.54, dark, True)
    for i, (key, data0) in enumerate(data.items()):
        a, b = [np.array(data0["scores"][k]) for k in ["half", "bridge"]]
        y = 164 + 39 * i
        line(32, y - 27, 1068, y - 27, (218, 219, 218))
        txt(32, y, f"PHerc. {int(key[5:])}   /   {len(a)} patches", 0.55)
        txt(341, y, f"{a[:,0].mean():.2%}", 0.59)
        txt(536, y, f"{b[:,0].mean():.2%}", 0.59, blue, True)
        txt(703, y, f"{100*(b-a)[:,0].mean():+.2f} pp", 0.59, blue, True)
        txt(882, y, f"{a[:,1].mean():.2%} to {b[:,1].mean():.2%}", 0.51)
        d = np.sort(np.rint((b - a)[:, 0] * 108).astype(int))
        mid = 374
        top = 264
        bottom = 522
        left = 73 + 526 * i
        scale = 1.8
        assert max(abs(d)) < 64
        for k in [-50, -25, 0, 25, 50]:
            y = mid - round(k * scale)
            line(left, y, left + 455, y, grey if k == 0 else (226, 226, 226))
            txt(left - 43, y + 5, f"{k:+d}" if k else "0", 0.40, grey)
        txt(left, 248, key, 0.52, dark, True)
        for j, k in enumerate(d):
            x = left + round(455 * j / (len(d) - 1))
            line(
                x,
                mid,
                x,
                mid - round(k * scale),
                blue if k > 0 else orange if k < 0 else grey,
                1 if i == 0 else 3,
            )
        txt(
            left,
            bottom,
            f"{(d>0).sum()} improved     {(d==0).sum()} tied     {(d<0).sum()} declined",
            0.50,
            dark,
            True,
        )
    txt(
        32,
        569,
        "Patches sorted by change within each scroll. Both methods use the same two boundaries and M7 predictions.",
        0.50,
        grey,
    )
    txt(
        32,
        597,
        "The halfway join uses six rows from each direction. Bridge predicts a normal correction to the blended surface.",
        0.50,
        grey,
    )
    ok, png = cv2.imencode(
        ".png", cv2.resize(img, (1100, 620), interpolation=cv2.INTER_AREA)
    )
    if not ok:
        raise IOError(output)
    with output.open("xb") as f:
        f.write(png)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
