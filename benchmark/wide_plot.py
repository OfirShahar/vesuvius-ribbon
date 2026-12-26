"""Visualize continuous cell coverage and large deviations from aggregate counts."""
import json
from pathlib import Path
import cv2
import numpy as np


def plot(report, dest):
    names = {
        "recto": "Recto frame",
        "fibre": "Recto + fibre",
        "front": "Ribbon raw",
        "checked": "Fixed checks",
        "selected": "Learned stops",
    }
    img = np.full((285 + len(report) * 105, 1390, 3), 255, np.uint8)
    ink = (57, 42, 21)
    muted = (109, 95, 79)

    def put(x, y, s, size=0.68, color=ink, t=1):
        cv2.putText(
            img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, t, cv2.LINE_AA
        )

    put(42, 58, "Continuous growth on PHerc0211", 1.26, ink, 2)
    put(
        43,
        106,
        "One 52 mm seed edge     /     24 new rows     /     218.01 sq mm of evaluable reference surface",
        0.78,
        muted,
    )
    put(265, 165, "All corners within 3 voxels", 0.79, ink, 2)
    put(927, 165, "Any corner over 10 voxels", 0.79, ink, 2)
    for idx, (key, row) in enumerate(report.items()):
        y = 218 + idx * 105
        put(42, y + 3, names[key], 0.75, ink, 2)
        put(42, y + 33, f"{row['kept_mm2']:.1f} kept", 0.6, muted)
        for x, width, cap, label, col in [
            (265, 520, row["available_mm2"], "close_mm2", (109, 125, 0)),
            (927, 300, 25, "far_mm2", (67, 81, 196)),
        ]:
            v = row[label]
            end = round(x + v * width / cap)
            cv2.rectangle(img, (x, y - 18), (x + width, y + 18), (242, 239, 234), -1)
            if label == "close_mm2":
                cv2.rectangle(
                    img,
                    (x, y - 18),
                    (round(x + row["kept_mm2"] * width / cap), y + 18),
                    (213, 201, 186),
                    -1,
                )
            cv2.rectangle(img, (x, y - 18), (end, y + 18), col, -1)
            put(x + width + 16, y + 7, f"{v:.2f}", 0.75, col, 2)
    put(
        42,
        len(img) - 57,
        "Areas in square millimeters on separate scales. Left bar includes other kept cells in gray.",
        0.7,
        muted,
    )
    put(
        42,
        len(img) - 20,
        "All methods use the same three seed rows. Ribbon uses M7. Recto uses CT. Surface agreement does not establish sheet identity.",
        0.55,
        muted,
    )
    if not cv2.imwrite(str(dest), img):
        raise OSError(dest)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    plot(
        json.loads((root / "benchmark/metrics/wide.json").read_text()),
        root / "docs/wide.png",
    )
