"""Hash cached level-zero M7 windows for input verification."""

import hashlib
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def fingerprint(folder, prefix, first, last):
    paths = sorted(
        p
        for k in range(first, last + 1)
        for p in (folder / str(k)).glob("*/*")
        if p.name.isdigit()
    )

    def line(path):
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        return f"{h}  {prefix}/{path.relative_to(folder)}\n"

    with ThreadPoolExecutor(4) as ex:
        for row in ex.map(line, paths):
            sys.stdout.write(row)


if __name__ == "__main__":
    fingerprint(Path(sys.argv[1]), "PHerc0343/m7.zarr/0", 49, 57)
    fingerprint(Path(sys.argv[2]), "PHerc0306B/m7.zarr/0", 42, 50)
