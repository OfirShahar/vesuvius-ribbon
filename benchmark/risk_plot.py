"""Regenerate the aggregate comparison from held-out score triples."""
from pathlib import Path
import json
import cv2
import numpy as np


def plot(data, path):
    img = np.full((670, 1240, 3), 255, np.uint8)
    ink = (55, 42, 25)
    muted = (109, 93, 80)
    blue = (150, 95, 33)
    teal = (92, 117, 0)

    def label(x, y, s, size=0.65, color=ink, thick=1):
        cv2.putText(
            img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA
        )

    label(42, 59, "Large deviations from the published surface", 1.21, ink, 2)
    label(
        43,
        104,
        "PHerc0800 and PHerc1203    /    458 patches    /    24,048 positions per policy",
        0.76,
        muted,
    )
    label(44, 152, "Number over 10 voxels    /    lower is better", 0.66, muted)
    for i, (key, name) in enumerate(
        [
            ("scan_step", "Match each scroll and step"),
            ("patch_step", "Match each patch and step"),
        ]
    ):
        left = 45 + 602 * i
        label(left, 207, name, 0.86, ink, 2)
        for j, (policy, title, color) in enumerate(
            [
                ("support", "M7 support", muted),
                ("checked", "Fixed checks", blue),
                ("geom", "Geometry", teal),
                ("m7", "Geometry + M7", teal),
            ]
        ):
            v = sum(row[policy][key][2] for row in data.values())
            y = 266 + j * 75
            label(left, y, title, 0.64)
            x = left + 168
            cv2.rectangle(img, (x, y - 20), (x + 290, y + 4), (242, 241, 237), -1)
            cv2.rectangle(
                img, (x, y - 20), (x + round(290 * v / 660), y + 4), color, -1
            )
            label(
                x + 300,
                y,
                f"{v:.1f}" if policy == "support" else f"{v:.0f}",
                0.69,
                color,
                2,
            )
    cv2.line(img, (42, 546), (1196, 546), (212, 206, 197), 1)
    label(
        43,
        588,
        "Each comparison ranks the same raw Ribbon output. Ties contribute fractional counts.",
        0.69,
        muted,
    )
    label(
        43,
        630,
        "The exported strip uses a separate fixed threshold and retains 22,866 positions.",
        0.69,
        muted,
    )
    if not cv2.imwrite(str(path), img):
        raise OSError(path)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "benchmark/metrics/risk-transfer.json").read_text())
    plot(data, root / "docs/risk.png")
