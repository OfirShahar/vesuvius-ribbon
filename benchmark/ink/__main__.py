"""Print the paired ink evaluation from the included table or a fresh replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from . import windows, TABLE
from .stats import summarize


def report(rows, result):
    print(
        "Projected ROC AUC   reader   n    reference   control    Ribbon   change   95% interval (512)"
    )
    for reader in range(2):
        for obj, group in [*result["scrolls"].items(), ("mean", None)]:
            a = group["auc"] if group else result["macro"]
            ci = (
                result["intervals"][obj + "-512"]["ci"]
                if group
                else result["intervals"]["512"]
            )
            lo, hi = np.array(ci)[:, reader]
            ref, ribbon, roll, _ = np.array(a)[0, :, reader]
            n = sum(
                1
                for r in rows
                if r["status"] == "ok" and (not group or r["obj"] == obj)
            )
            print(
                f"{obj:>15}       V{reader+3} {n:4}       {ref:.4f}    {roll:.4f}    {ribbon:.4f}  {ribbon-roll:+.4f}   [{lo:+.4f}, {hi:+.4f}]"
            )
    weighted = []
    for o, v in result["scrolls"].items():
        ok = [r for r in rows if r["obj"] == o and r["status"] == "ok"]
        a = np.array([r["auc"] for r in ok])[:, 0, :, 0]
        weighted.append((a[:, 1] - a[:, 2]).mean())
        print(
            o, v["counts"], v["sites"], "sites, V3 wins", int((a[:, 1] > a[:, 2]).sum())
        )
    print(
        "Equal windows within each scroll, V3 change",
        round(float(np.mean(weighted)), 5),
    )
    print("Nominal V3, V4 changes", np.round(result["delta"][1], 5))
    print(
        "1024-block intervals, projected V3 and V4",
        np.round(np.array(result["intervals"]["1024"])[:, :2].T, 5),
    )
    print("Decision checks", result["checks"])
    for mesh in sorted(set(r["mesh"] for r in rows)):
        trimmed = summarize([r for r in rows if r["mesh"] != mesh])
        print(
            "Without",
            mesh,
            "V3 change",
            round(trimmed["delta"][0][0], 5),
            np.round(np.array(trimmed["intervals"]["512"])[:, 0], 5),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Full primary summary including geometry and controls",
    )
    args = parser.parse_args()
    rows = windows(args.table)
    result = summarize(rows)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        report(rows, result)
