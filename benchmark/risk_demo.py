"""Export a three-row seed from the first complete test patch, for the CLI example."""
import argparse
from pathlib import Path
from .atlas import crop
from ribbon.surface import read, write


def seed(root, dest):
    obj = "PHerc1203"
    for directory in sorted((root / obj / "verified_patches").glob(obj + "-*")):
        grid = crop(read(directory))
        if grid is not None:
            write(dest, grid[:3], [0.05, 0.05])
            return directory.name
    raise FileNotFoundError("Prepare the transfer data first")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("dest", type=Path)
    print(seed(**vars(ap.parse_args())))
