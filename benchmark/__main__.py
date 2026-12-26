"""Reproduce all six two-direction comparisons and verify the resulting files."""

import argparse
import hashlib
from pathlib import Path
from time import monotonic
from ribbon.pipeline import extend, load_mesh, seed_rows
from ribbon.surface import open_volume
from .controls import controls
from .score import score
from .sections import gallery
from .report import report
from .verify import verify

CASES = [
    ("0343", "20261007213123-on-20250521140437-8.64um.tifxyz", 60, 9500, 11000),
    ("0306B", "20261028110559-on-20250521133212-8.64um.tifxyz", 70, 8200, 9700),
]


def reproduce(inputs, output):
    output.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    for obj, filename, center, lo, hi in CASES:
        mesh = load_mesh(inputs / filename)
        vol = open_volume(inputs / ("PHerc" + obj) / "m7.zarr" / "0")
        for edge in (center - 21, center, center + 21):
            case = output / f"{obj}-{edge}"
            for sign in (1, -1):
                seed = seed_rows(mesh, edge, sign)
                folder = case / str(sign)
                # Keep the original benchmark file set. trim() is recomputed for review.
                extend(seed, vol, folder, sign, save_trim=False)
                controls(seed, vol, folder, sign)
            score(mesh, edge, lo, hi, case)
            gallery(mesh, vol, case, edge)
            print(case, round(monotonic() - start, 1), "s elapsed", flush=True)
    a, b = [inputs / item[1] for item in CASES]
    report(a, b, output)
    verify(a, b, output)


def compare(output):
    manifest = Path(__file__).with_name("outputs.sha256").read_text().splitlines()
    changes = []
    for row in manifest:
        digest, name = row.split("  ")
        path = output / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            changes.append(name)
    if changes:
        raise SystemExit(
            f"{len(changes)} output mismatches, including {changes[:5]}. Compare numeric metrics and package versions."
        )
    print(len(manifest), "output hashes verified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    reproduce(a.inputs, a.out)
    compare(a.out)
