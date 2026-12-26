"""Run the 52 mm PHerc0211 Ribbon test from checksummed public inputs on CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from ribbon.surface import read
from .cache import verify
from .community import NAMES
from .inputs import BASE, HERE
from .wide import COLS, track
from .wide_score import run

MESH = NAMES["0211"]
SEGMENT = "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh"


def prepare(inputs, data, fetch, views):
    def get(line):
        digest, key = line.split("  ")
        if key.startswith(MESH + "/"):
            if key.split("/", 1)[1] not in {"meta.json", "x.tif", "y.tif", "z.tif"}:
                raise ValueError(key)
            f = inputs / key
            if fetch and not f.exists():
                with urlopen(f"{BASE}/{SEGMENT}/{key}", timeout=60) as response:
                    buf = response.read(1_000_000)
                if sha256(buf).hexdigest() != digest:
                    raise ValueError(f"Upstream mismatch {key}")
                f.parent.mkdir(parents=True, exist_ok=True)
                with f.open("xb") as stream:
                    stream.write(buf)
        verify(line, inputs, data, fetch)
        return (
            ((data if key.startswith(("m7/", "0211/")) else inputs) / key)
            .stat()
            .st_size
        )

    lines = (HERE / "wide.sha256").read_text().splitlines()
    if not views:
        lines = [l for l in lines if not l.split("  ")[1].startswith("0211/")]
    with ThreadPoolExecutor(4) as pool:
        size = sum(pool.map(get, lines))
    print(f"Verified {len(lines)} inputs ({size:,} bytes)", flush=True)


def compare(actual, expected):
    for method in ("front", "checked", "selected"):
        for field in (
            "sites",
            "kept",
            "close",
            "far",
            "close_mm2",
            "far_mm2",
            "largest_close_mm2",
        ):
            a, b = actual[method][field], expected[method][field]
            if not np.isclose(a, b, rtol=0, atol=1e-5):
                raise ValueError(
                    f"{method} {field} differs from the reference run ({a} vs {b})"
                )


def demo(inputs, out, fetch=False, views=False):
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory. Found {out}")
    data = inputs / "native"
    prepare(inputs, data, fetch, views)
    seed = read(inputs / MESH)[53:56, COLS].copy()
    track(seed, data, out / "track")
    run(inputs, data, out / "track", out / "report", render=views)
    actual = json.loads((out / "report/scores.json").read_text())
    expected = json.loads((HERE / "metrics/wide.json").read_text())
    compare(actual, expected)
    print("Ribbon scores agree with the reference run.")
    print("Inspect", out / ("report/index.html" if views else "report/scores.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, default=Path("inputs"))
    ap.add_argument("--out", type=Path, default=Path("run/demo"))
    ap.add_argument(
        "--fetch",
        action="store_true",
        help="fetch missing public files after checking source terms",
    )
    ap.add_argument(
        "--views",
        action="store_true",
        help="also use native CT to render the Ribbon gallery (~1.17 GB total)",
    )
    demo(**vars(ap.parse_args()))
