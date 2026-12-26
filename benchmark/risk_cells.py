"""Exploratory check of intact grid cells among the 8 by 9 new positions."""
from pathlib import Path
import argparse
import json
import numpy as np
from .atlas_inputs import TRANSFER
from ribbon.risk import risk


def cells(mask):
    return mask[:, :-1, :-1] & mask[:, 1:, :-1] & mask[:, :-1, 1:] & mask[:, 1:, 1:]


def summarize(err, accepted):
    full = cells(accepted)
    severe = full & ~cells(err <= 10)
    accurate = full & cells(err <= 3)
    return dict(
        cells=int(full.sum()),
        all_close=int(accurate.sum()),
        any_far=int(severe.sum()),
        patches_without_cells=int((~full.any((1, 2))).sum()),
        patches_with_far_cell=int(severe.any((1, 2)).sum()),
    )


def compare(folder, fit):
    results = {}
    model = json.loads((fit / "both-m7.json").read_text())
    for obj in TRANSFER:
        data = np.load(folder / (obj + ".npz"))
        err = data["e"][:, 0]
        selected = risk(model, data["names"], data["x"][:, 0]) <= model["threshold"]
        results[obj] = {
            key: summarize(err, m)
            for key, m in [
                ("raw", np.ones_like(selected)),
                ("checked", data["keep"]),
                ("selected", selected),
            ]
        }
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "fit"):
        ap.add_argument(k, type=Path)
    a = ap.parse_args()
    print(json.dumps(compare(a.folder, a.fit), indent=2))
