"""Extend a tifxyz edge using an aligned M7 level-zero surface prediction."""

import argparse
from pathlib import Path
from .pipeline import extend, load_mesh, seed_rows
from .surface import open_volume


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mesh", type=Path, help="20-voxel tifxyz mesh")
    ap.add_argument("array", type=Path, help="local uint8 ZYX Zarr v2 array")
    ap.add_argument("out", type=Path, help="fresh output directory")
    ap.add_argument("--edge", type=int, required=True, help="zero-based row index")
    ap.add_argument("--direction", type=int, choices=(-1, 1), default=1)
    ap.add_argument("--rows", type=int, choices=range(3, 13), default=8)
    ap.add_argument(
        "--raw-only", action="store_true", help="omit both screening passes"
    )
    ap.add_argument(
        "--risk",
        choices=("geom", "m7"),
        help="also export a learned selection of the raw eight-row front",
    )
    ap.add_argument(
        "--blocks",
        choices=(1, 2, 3),
        type=int,
        default=1,
        help="repeat eight-row growth with persistent stops, requires --risk for multiple blocks",
    )
    a = ap.parse_args()
    if a.blocks > 1 and not a.risk:
        ap.error("Multiple blocks require --risk")
    if a.risk and (a.rows != 8 or a.raw_only):
        ap.error("--risk requires --rows 8 and is incompatible with --raw-only")
    seed = seed_rows(load_mesh(a.mesh), a.edge, a.direction)
    if a.risk and seed.shape[1] < 5:
        ap.error("--risk requires at least five columns")
    volume = open_volume(a.array)
    if a.blocks > 1:
        from .chain import grow

        counts = grow(seed, volume, a.out, a.direction, a.blocks, a.risk)
        print(
            f"{counts['front']} proposed, {counts['checked']} checked, {counts['selected']} selected"
        )
        print("Inspect the combined strips against CT before merging.")
        return
    proposed, accepted = extend(
        seed, volume, a.out, a.direction, a.rows, screen=not a.raw_only
    )
    print(f"{proposed} proposed extension vertices in {a.out}")
    if accepted is not None:
        print(f"{accepted} passed both filters")
    if a.risk:
        from .risk import export

        raw = load_mesh(a.out / "front.tifxyz")[:: a.direction]
        count, total = export(raw, a.out, a.direction, a.risk, volume)
        print(f"{count} of {total} scorable proposals selected by {a.risk}")
    print("Check against CT before merging. A proposal can cross sheets.")


if __name__ == "__main__":
    main()
