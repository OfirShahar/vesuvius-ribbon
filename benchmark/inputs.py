"""Check a local reproduction tree or fetch the listed M7 chunks on request."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import urllib.request
import time

HERE = Path(__file__).resolve().parent
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
SCANS = {
    "PHerc0800": "20250521135224",
    "PHerc1203": "20250820131727",
    "PHerc0175A": "20250521115057",
    "PHerc0343": "20250521140437",
    "PHerc0306B": "20250521133212",
}


def url(key):
    obj, suffix = key.split("/m7.zarr/0/")
    scan = SCANS[obj]
    tail = f"{scan}-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/{suffix}"
    return f"{BASE}/{obj}/representations/predictions/surfaces/{tail}"


def check(root, line, fetch):
    digest, key = line.split("  ")
    if ".." in Path(key).parts or Path(key).is_absolute():
        raise ValueError("Unexpected manifest path")
    path = root / key
    if path.is_file():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"changed file {key}")
        return
    if not fetch or "/m7.zarr/0/" not in key:
        raise FileNotFoundError(path)
    for i in range(4):
        try:
            with urllib.request.urlopen(url(key), timeout=60) as response:
                data = response.read()
            break
        except OSError:
            if i == 3:
                raise
            time.sleep(2**i)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"upstream hash mismatch {key}")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        f.write(data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--fetch-m7", action="store_true", help="download up to 4.61 GB")
    args = ap.parse_args()
    for file in ("input.sha256", "slabs.sha256"):
        lines = (HERE / file).read_text().splitlines()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda line: check(args.root, line, args.fetch_m7), lines))
        print(file, len(lines), "verified")
