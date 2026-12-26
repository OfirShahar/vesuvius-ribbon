"""Plot all paired strips from the aggregate metrics without CT or mesh files."""
import json
from pathlib import Path
import cv2
import numpy as np

base = Path(__file__).resolve().parent
d = json.loads((base / "metrics/community.json").read_text())
img = np.full((976, 1140, 3), (250, 250, 248), np.uint8)
ink, muted = (55, 40, 25), (108, 90, 78)
a, b = (107, 122, 0), (32, 100, 200)


def text(x, y, label, color=ink, scale=0.56, weight=1):
    cv2.putText(img, label, (x, y), 0, scale, color, weight, cv2.LINE_AA)


text(36, 51, "Local surface growth on 18 matched strips", ink, 1.03, 2)
text(36, 89, "Share of target vertices within three voxels of the published mesh, across all eight rows", muted, 0.65)
text(36, 144, "Scroll")
text(181, 144, "Row / col / sign")
for pct in (0, 25, 50, 75, 100):
    x = 366 + round(5.3 * pct)
    text(x - 12, 144, f"{pct}%", muted, 0.48)
    cv2.line(img, (x, 155), (x, 848), (224, 222, 218), 1)
text(937, 144, "Recto", b, 0.58, 2)
text(1030, 144, "Ribbon", a, 0.58, 2)
for i, k in enumerate(k for k in d if "-" in k):
    o, row, col, sign = k.split("-", 3)
    y = 179 + 38 * i
    if i % 6 == 0:
        text(36, y + 6, "PHerc" + o, ink, 0.57, 2)
    if i and i % 2 == 0:
        cv2.line(img, (178, y - 19), (1104, y - 19), (215, 212, 208), 1)
    text(180, y + 6, f"{row}  /  {int(col):3}  /  {sign}")
    vals = [d[k][m][1] / d[k][m][0] for m in ("recto", "front")]
    x1, x2 = [366 + round(530 * v) for v in vals]
    cv2.line(img, (x1, y), (x2, y), muted, 2, cv2.LINE_AA)
    cv2.circle(img, (x1, y), 9, b, 2, cv2.LINE_AA)
    cv2.circle(img, (x2, y), 5, a, -1, cv2.LINE_AA)
    text(937, y + 6, f"{vals[0]:.1%}", b)
    text(1030, y + 6, f"{vals[1]:.1%}", a)
text(36, 895, "2,119 vertices   /   Recto frame with default focus and approximate axis   /   Ribbon with M7", ink, 0.62)
text(36, 933, "Strips share seeds. Reference meshes may share M7 evidence. Two locations were chosen for illustration.", muted)
if not cv2.imwrite(str(base.parent / "docs/strips.png"), img):
    raise OSError("Could not write plot")
