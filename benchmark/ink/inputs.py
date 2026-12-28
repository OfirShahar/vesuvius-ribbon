"""Verify the public inputs for the optional CT replay. Download only on request."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
HF = "https://huggingface.co"
VOLUME = {
    "0841": "20250821151531-9.366um-1.2m-113keV-masked.zarr",
    "1447": "20250521151220-8.640um-1.2m-116keV-masked.zarr",
}
REVISIONS = {
    "reader-v3": "aee1d64bced4eb35546348f3d276b9e2a0b99c46",
    "reader-v4": "56c942feb458384fc0c7848934f67f3c6d393aaf",
}
LABELS = (
    f"{HF}/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/"
    "resolve/7e4d918712a8d8642a6fdeee45b80217c1e98317"
)


def manifest():
    records = {}
    for row in (HERE / "inputs.tsv").read_text().splitlines():
        digest, size, key = row.split("\t")
        if key in records or Path(key).is_absolute() or ".." in Path(key).parts:
            raise ValueError(key)
        records[key] = (digest, int(size))
    return records


def url(key):
    kind, suffix = key.split("/", 1)
    if kind == "models":
        name = Path(suffix).stem
        return f"{HF}/domenicor046/{name}/resolve/{REVISIONS[name]}/{suffix}"
    if kind == "m7":
        obj, part = suffix.split("/", 1)
        scan = VOLUME[obj].split("-")[0]
        return (
            f"{BASE}/PHerc{obj}/representations/predictions/surfaces/"
            f"{scan}-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/{part}"
        )
    if kind == "1447":
        if suffix.startswith("ct/"):
            return f"{BASE}/PHerc1447/volumes/{VOLUME[kind]}/0/{suffix[3:]}"
        return f"{LABELS}/{suffix}"
    if kind == "0841":
        return f"{BASE}/PHerc0841/{suffix}"
    raise ValueError(key)


def verified(root, key, record, fetch=False):
    path = root / key
    digest, size = record
    if path.is_file():
        data = path.read_bytes()
    elif fetch:
        with urlopen(url(key), timeout=120) as response:
            data = response.read(size + 1)
    else:
        raise FileNotFoundError(path)
    if len(data) != size or sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected contents of {key}")
    if fetch and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fetch", action="store_true", help="up to 5.82 GB")
    args = parser.parse_args()
    records = manifest()
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(lambda k: verified(args.root, k, records[k], args.fetch), records)
        )
    print(f"Verified {len(records)} files")
