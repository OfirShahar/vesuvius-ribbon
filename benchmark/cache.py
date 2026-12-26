"""Verify matched experiment files. Optionally download only listed Zarr keys."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import urllib.request
from .inputs import HERE, BASE, url

URLS = {
    "0343": "PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/0",
    "0306B": "PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr/0",
    "0211": "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0",
    "m7": "PHerc0211/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",
}


def verify(line, inputs, data, fetch):
    digest, key = line.split("  ")
    if ".." in Path(key).parts or Path(key).is_absolute():
        raise ValueError(key)
    tag, suffix = key.split("/", 1)
    path = (data if tag in URLS else inputs) / key
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed input {path}")
        return
    if not fetch or (tag not in URLS and "/m7.zarr/0/" not in key):
        raise FileNotFoundError(path)
    address = f"{BASE}/{URLS[tag]}/{suffix}" if tag in URLS else url(key)
    with urllib.request.urlopen(address, timeout=60) as response:
        buf = response.read(8000000)
    if sha256(buf).hexdigest() != digest:
        raise ValueError(f"Upstream mismatch {address}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(buf)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--fetch", action="store_true")
    group = ap.add_mutually_exclusive_group()
    group.add_argument(
        "--wide", action="store_true", help="verify the continuous PHerc0211 experiment"
    )
    group.add_argument(
        "--boundary", action="store_true", help="verify the lateral PHerc0306B trial"
    )
    a = ap.parse_args()
    lines = (
        (
            HERE
            / (
                "wide.sha256"
                if a.wide
                else "boundary.sha256"
                if a.boundary
                else "cache.sha256"
            )
        )
        .read_text()
        .splitlines()
    )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda line: verify(line, a.inputs, a.data, a.fetch), lines))
    print(len(lines), "files verified")
