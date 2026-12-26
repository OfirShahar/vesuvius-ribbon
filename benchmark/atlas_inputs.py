"""Prepare separate local ATLAS-15k test inputs from the listed public parquet shards."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import numpy as np
import tifffile
from .inputs import HERE, SCANS, check

BANDS = {"PHerc0175A": (5600, 7100), "PHerc0306B": (8200, 9700)}


TRANSFER = {"PHerc0800": (11500, 12500), "PHerc1203": (11000, 12500)}


def prepare(parquet, root, transfer=False):
    bands = TRANSFER if transfer else BANDS
    prefix = "transfer" if transfer else "atlas"
    import pyarrow.parquet as pq

    counts = {o: 0 for o in bands}
    for line in (HERE / (prefix + "-source.sha256")).read_text().splitlines():
        check(parquet, line, False)
        f = pq.ParquetFile(parquet / line.split("  ")[1])
        fields = [
            "id",
            "scan",
            "scroll",
            "box_min_xyz",
            "box_max_xyz",
            "3DINK_PRIZE_ALLOWED",
            "x",
            "y",
            "z",
        ]
        for batch in f.iter_batches(batch_size=16, columns=fields, use_threads=False):
            for i, obj in enumerate(batch.column("scroll").to_pylist()):
                if obj not in bands:
                    continue
                lo, hi = bands[obj]
                if (
                    batch.column("box_min_xyz")[i].as_py()[2] < lo
                    or batch.column("box_max_xyz")[i].as_py()[2] >= hi
                ):
                    continue
                name = batch.column("id")[i].as_py()
                if not re.fullmatch(obj + r"-x\d+-y\d+-z\d+", name):
                    raise ValueError(name)
                if not batch.column("3DINK_PRIZE_ALLOWED")[i].as_py():
                    raise ValueError(name)
                if (
                    "/volumes/" + SCANS[obj] + "-"
                    not in batch.column("scan")[i].as_py()
                ):
                    raise ValueError(name)
                dest = root / obj / "verified_patches" / name
                dest.mkdir(exist_ok=False, parents=True)
                for axis in "xyz":
                    arr = np.asarray(batch.column(axis)[i].as_py(), dtype="f4")
                    tifffile.imwrite(dest / (axis + ".tif"), arr[::10, ::10])
                counts[obj] += 1
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parquet", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("--fetch-m7", action="store_true")
    ap.add_argument("--transfer", action="store_true")
    a = ap.parse_args()
    lines = (
        (HERE / ("transfer-m7.sha256" if a.transfer else "atlas-m7.sha256"))
        .read_text()
        .splitlines()
    )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda line: check(a.root, line, a.fetch_m7), lines))
    print(len(lines), "M7 files verified", flush=True)
    print(prepare(a.parquet, a.root, a.transfer))
