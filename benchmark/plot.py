"""Create a compact figure from the six metrics files. No imagery needed."""

import json
from pathlib import Path
import cv2
import numpy as np

base = Path(__file__).resolve().parent
im = np.full((650, 1160, 3), (248, 248, 246), np.uint8)
dark = (52, 39, 26)
colors = [(141, 123, 110), (187, 97, 51), (92, 120, 2)]


def label(x, y, text, size=0.57, col=dark, bold=1):
    cv2.putText(
        im, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, col, bold, cv2.LINE_AA
    )


label(36, 48, "Extending a papyrus mesh from three seed rows", 1.03, dark, 2)
label(
    38,
    83,
    "Agreement within 3 voxels after eight rows of growth. Both directions pooled per band.",
    0.66,
)
for i, name in enumerate(["Nearest peak", "Two-row update", "Advancing front"]):
    x = [38, 260, 520][i]
    cv2.rectangle(im, (x, 112), (x + 18, 130), colors[i], -1)
    label(x + 28, 128, name, 0.61)
for x, title in [(38, "PHerc0343"), (606, "PHerc0306B")]:
    label(x, 184, title, 0.76, dark, 2)
    for q in range(0, 101, 25):
        y = 527 - int(q * 3.05)
        label(x, y + 5, str(q) + "%", 0.48)
        cv2.line(im, (x + 53, y), (x + 500, y), (220, 218, 212), 1)
    for i, path in enumerate(sorted((base / "metrics").glob(title[5:] + "-*.json"))):
        r = json.loads(path.read_text())
        for j, m in enumerate(("greedy", "roll", "front")):
            v = r[m]["last"]["within3"] * 100
            xx = x + 68 + i * 148 + j * 42
            y = 527 - int(v * 3.05)
            cv2.rectangle(im, (xx, y), (xx + 36, 526), colors[j], -1)
            label(xx - 1, y - 7, f"{v:.1f}", 0.46)
        label(x + 92 + i * 148, 558, "Row " + path.stem.split("-")[1], 0.54)
label(
    38,
    604,
    "3,886 evaluated endpoints. PHerc0343 row 60 was used for development.",
    0.58,
)
label(
    38,
    631,
    "Reference geometry can share M7 evidence. Agreement does not establish sheet identity.",
    0.58,
)
assert cv2.imwrite(str(base.parent / "docs" / "comparison.png"), im)
