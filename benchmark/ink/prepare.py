"""Regrow all candidates from three seed rows and verify the rendered slabs."""

import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates

from ribbon.front import advance
from benchmark.atlas import Mirror
from benchmark.controls import roll
from benchmark.score import distance
from . import windows
from .inputs import VOLUME, manifest, verified
from .labels import native, winding, TILES


@lru_cache(160)
def load(p):
    return np.frombuffer(p.read_bytes(), "u1").reshape(128, 128, 128)


def resample(grid):
    normals = np.cross(*np.gradient(grid, axis=(0, 1)))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True).clip(1.0e-8)
    uv = np.mgrid[2:258, 2:258].astype("f") / 20 * ((len(grid) - 1) / 13)

    def inter(g):
        return np.stack(
            [map_coordinates(b, uv, order=1) for b in np.moveaxis(g, -1, 0)], 0
        )

    p, n = inter(grid), inter(normals)
    n /= np.linalg.norm(n, axis=0, keepdims=True).clip(1.0e-8)
    return p, n


def render(root, files, obj, grids):
    folder = root / obj / (f"volumes/{VOLUME[obj]}/0" if obj == "0841" else "ct")
    points = np.vstack([g.reshape(-1, 3) for g in grids])
    lo = np.floor(points.min(0) - 10).astype(int) // 128
    hi = np.ceil(points.max(0) + 10).astype(int) // 128
    sh = hi - lo + 1
    assert min(sh) > 0 and max(sh) <= 10
    raw = np.zeros(sh * 128, "u1")
    missing = np.zeros(sh, bool)
    for k in np.ndindex(*sh):
        p = folder.joinpath(*map(str, lo + k))
        if p.relative_to(root).as_posix() in files:
            raw[tuple(slice(j * 128, (j + 1) * 128) for j in k)] = load(p)
        else:
            missing[k] = True
    out = []
    for g in grids:
        p, n = resample(g)
        xyz = (
            p[:, None]
            - np.arange(-8, 9, dtype="f")[None, :, None, None] * n[:, None]
            - np.array(lo * 128, "f")[:, None, None, None]
        )
        if missing.any():
            # Interpolation can use adjacent chunks even for points in an available chunk.
            for a, b, c in np.argwhere(missing):
                keep = (xyz[0] >= 128 * a - 1) & (xyz[0] < 128 * (a + 1))
                if not keep.any():
                    continue
                keep &= (xyz[1] >= 128 * b - 1) & (xyz[1] < 128 * (b + 1))
                if not keep.any():
                    continue
                keep &= (xyz[2] >= 128 * c - 1) & (xyz[2] < 128 * (c + 1))
                if keep.any():
                    return None
        out.append(map_coordinates(raw, xyz, order=1))
    return np.stack(out)


def candidates(root):
    for obj, names, read in [
        ("0841", sorted(TILES), native),
        ("1447", ["w058", "w060"], winding),
    ]:
        volume = Mirror(root / "m7" / obj)
        for name in names:
            grid, xy, points, labels = read(root / obj, name)
            ids = np.floor((xy - [4, 2]) / [8, 9]).astype(int)
            for k, n in zip(*np.unique(ids, axis=0, return_counts=True)):
                if n < 300:
                    continue
                i, j = k * [8, 9]
                ref = grid[i : i + 14, j : j + 14].copy()
                if (
                    ref.shape != (14, 14, 3)
                    or not np.isfinite(ref).all()
                    or (ref <= 0).any()
                ):
                    continue
                uv = xy - [i, j]
                use = ((uv >= [4, 2]) & (uv < [12, 11])).all(axis=1)
                yield obj, name, volume, ref, uv[use], points[use], labels[use]


def grow(seed, volume, root, files):
    volume.reads.clear()
    a, _ = advance(seed, volume, 11)
    b = roll(seed, volume, 11)
    for key in volume.reads:
        path = volume.file(key)
        if path.relative_to(root).as_posix() not in files:
            raise ValueError(f"Unverified M7 chunk {path}")
    return [np.vstack((seed, q)) for q in (a, b)]


def geometry(gs):
    r, c = np.mgrid[4:12, 2:11]
    errors = [
        distance(g[r, c].reshape(-1, 3), gs[0], r.ravel(), c.ravel()) for g in gs[1:]
    ]
    return [[e.size, int((e <= 3).sum()), int((e > 10).sum())] for e in errors]


def prepare(root, out):
    files = manifest()
    for key, record in files.items():
        if not key.startswith("models/"):
            verified(root, key, record)
    out.mkdir(parents=True)
    (out / "layers").mkdir()
    (out / "queries").mkdir()
    rows = windows()
    centers = []
    for row, case in zip(rows, candidates(root), strict=True):
        ix = row["ix"]
        obj, name, volume, ref, uv, p, y = case
        centers.append((obj, ref[7, 6]))
        gs = np.stack([ref, *grow(ref[:3].copy(), volume, root, files)])
        layers = render(root, files, obj, gs)
        status = (
            "missingCT"
            if layers is None
            else "oneclass" if min(y.sum(), (~y).sum()) < 25 else "ok"
        )
        actual = (obj, name, len(y), int(y.sum()), geometry(gs), status)
        if actual != tuple(
            row[k] for k in ("obj", "mesh", "n", "ink", "geo", "status")
        ):
            raise ValueError(f"Candidate {ix} differs: {actual}")
        if status == "ok":
            path = out / "layers" / f"{ix}.npy"
            np.save(path, layers)
            if sha256(path.read_bytes()).hexdigest() != row["sha"]:
                raise ValueError(f"Slab mismatch {ix}")
            np.savez(out / "queries" / f"{ix}.npz", gs=gs, uv=uv, p=p, y=y)
        if ix % 50 == 0:
            print(f"Checked through {ix}", flush=True)
    for width in [512, 1024]:
        keys = [(obj, *np.floor(p / width).astype(int)) for obj, p in centers]
        ids = {key: i for i, key in enumerate(sorted(set(keys)))}
        if any(ids[key] != row[f"block{width}"] for key, row in zip(keys, rows)):
            raise ValueError("Spatial grouping mismatch")
    print("All candidates, slab hashes and spatial blocks match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.out)
