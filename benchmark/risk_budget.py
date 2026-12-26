"""Review budgets by step. Use --transfer for the frozen two-object test."""
import argparse
import json
from pathlib import Path
import numpy as np
from .atlas_inputs import BANDS, TRANSFER
from .risk_fit import counts, matched
from .selection import expected_counts
from ribbon.risk import risk


def compare(folder, fit, transfer=False):
    report = {}
    for obj in TRANSFER if transfer else BANDS:
        source = "both" if transfer else next(o for o in BANDS if o != obj)
        d = np.load(folder / (obj + ".npz"))
        e = d["e"][:, 0]
        keep = d["keep"]
        summary = {"raw": counts(e)}
        for name in ["checked", "support", "geom", "m7"]:
            if name in ("geom", "m7"):
                model = json.loads((fit / (source + "-" + name + ".json")).read_text())
                n = len(model["names"])
                scores = risk(model, d["names"][:n], d["x"][:, 0, :, :, :n])
                accepted = scores <= model["threshold"]
            elif name == "checked":
                scores = 1.0 - keep
                accepted = keep
            else:
                scores = -d["support"]
                accepted = None
            row = {}
            if accepted is not None:
                row["fixed"] = counts(e[accepted])
                row["full_rejections"] = int((~accepted.any((1, 2))).sum())
                row["patches_with_severe"] = int(
                    (accepted & (e > 10)).any((1, 2)).sum()
                )
                row["endpoints"] = counts(e[:, -1][accepted[:, -1]])
            row["scan_step"] = sum(
                expected_counts(
                    e[:, j].ravel(), -scores[:, j].ravel(), keep[:, j].sum()
                )
                for j in range(8)
            ).tolist()
            row["patch_step"] = matched(e, -scores, keep).sum(0).tolist()
            summary[name] = row
        report[obj] = summary
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "fit"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--transfer", action="store_true")
    a = ap.parse_args()
    print(json.dumps(compare(a.folder, a.fit, a.transfer), indent=2))
