"""Audit inputs and score local growth on the three-scroll comparison."""
import argparse
import json
from pathlib import Path
import numpy as np
import tifffile
from scipy.ndimage import minimum_filter
from ribbon.surface import read
from .community import CASES, NAMES, key
from .score import distance
from .selection import expected_counts
from .coverage import sensitivity

BANDS = {"0343": (9520, 10980), "0306B": (8220, 9680)}


def inputs(mesh, r, c, sign, o):
    rr = r + sign * np.arange(-2, 9)
    cc = c + np.arange(-8, 9)
    ref = mesh[rr[:, None], cc]
    ok = minimum_filter(np.isfinite(mesh).all(-1), 5, mode="constant")[rr[3:, None], cc]
    if o in BANDS:
        lo, hi = BANDS[o]
        z = ref[3:, :, 0]
        ok &= (z >= lo) & (z < hi)
    ok[:, [0, -1]] = False
    return ref, rr[3:], cc, ok


def errors(p, mesh, rr, cc, ok):
    err = np.full(ok.shape, np.inf)
    i, j = np.where(ok & np.isfinite(p).all(-1))
    if len(i):
        err[i, j] = distance(p[i, j], mesh, rr[i], cc[j])
    return err


def counts(e):
    return np.array([len(e), (e <= 3).sum(), (e > 10).sum()])


def score(raw, recto, selected, support, ok):
    report = {}
    priority = np.minimum.accumulate(support, axis=0)
    sel = ok & selected
    for k, e in [("front", raw), ("recto", recto)]:
        report[k] = counts(e[ok])
        report[k + "_end"] = counts(e[-1, ok[-1]])
        report[k + "_kept"] = counts(e[sel])
    report["support"] = sum(
        expected_counts(e[m], p[m], s.sum())
        for e, p, m, s in zip(raw, priority, ok, sel)
    )
    return report


def audit(d, vol):
    keys = json.loads((d / "reads.json").read_text())
    if not keys:
        raise ValueError("empty volume audit")
    for k in keys:
        path = vol.joinpath(*map(str, k))
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    # Replenishing the cache does not repair a previously incomplete run.
    if json.loads((d.parent / "missing.json").read_text()):
        raise ValueError(f"Incomplete runs under {d.parent}")


def run(a):
    a.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for o, r, c in CASES:
        mesh = read(a.inputs / NAMES[o])
        for sign in (1, -1):
            k = key(o, r, c, sign)
            d = a.local / k
            b = (a.recto / k).resolve()
            audit(b, a.data / o)
            audit(
                d,
                a.data / "m7"
                if o == "0211"
                else a.inputs / ("PHerc" + o) / "m7.zarr" / "0",
            )
            ref, rr, cc, ok = inputs(mesh, r, c, sign, o)
            raw = read(d / "front.tifxyz")
            checked = read(d / "checked.tifxyz")
            if a.learned:
                from ribbon.risk import select
                from .atlas import Mirror

                vol = Mirror(
                    a.data / "m7"
                    if o == "0211"
                    else a.inputs / ("PHerc" + o) / "m7.zarr" / "0"
                )
                checked, _, _ = select(raw, "m7", vol)
                for k_read in vol.reads:
                    if not vol.file(k_read).is_file():
                        raise FileNotFoundError(vol.file(k_read))
                vol.block.cache_clear()
            recto = np.load(b / "recto.npy")
            for p in (raw, checked, recto[::4, ::4]):
                np.testing.assert_allclose(p[:3], ref[:3], atol=1e-5)
            sel = np.isfinite(checked[3:]).all(-1)
            np.testing.assert_array_equal(checked[3:][sel], raw[3:][sel])
            e = errors(raw[3:], mesh, rr, cc, ok)
            f = errors(recto[12::4, ::4], mesh, rr, cc, ok)
            report = score(e, f, sel, tifffile.imread(d / "support.tif"), ok)
            report["sensitivity"] = sensitivity(ref[3:], ok, e, f, sel, o)
            results[k] = {n: v.tolist() for n, v in report.items()}
            if a.render:
                from .native import panel

                panel(
                    a.data / o, [ref, recto, raw, checked], k, a.out, report, a.learned
                )
    for label in [*dict.fromkeys(o for o, _, _ in CASES), "pooled"]:
        rows = [
            row
            for k, row in results.items()
            if "-" in k and (label == "pooled" or k.startswith(label + "-"))
        ]
        totals = {n: np.sum([row[n] for row in rows], axis=0).tolist() for n in rows[0]}
        print(label, totals)
        results[label] = totals
    if a.render:
        from .gallery import gallery

        gallery(a.out, results, a.published_axis, a.learned)
    (a.out / "community.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "data", "local", "recto", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument(
        "--learned",
        action="store_true",
        help="Use learned export in fourth panel instead of fixed checks",
    )
    ap.add_argument("--render", action="store_true")
    ap.add_argument(
        "--published-axis",
        action="store_true",
        help="Label gallery for the alternate PHerc0211 run",
    )
    run(ap.parse_args())
