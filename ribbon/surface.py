"""Mesh IO, local geometry, and chunked nearest-voxel sampling."""

import json
import numpy as np
import tifffile
import zarr

SUB = 4


def open_volume(path):
    store = zarr.DirectoryStore(str(path))
    volume = zarr.open_array(zarr.LRUStoreCache(store, max_size=64 * 1024**2), mode="r")
    if volume.ndim != 3 or volume.dtype != np.uint8:
        raise ValueError("Expected a 3D uint8 array in ZYX order")
    return volume


def read(path):
    p = np.stack([tifffile.imread(path / f"{k}.tif") for k in "zyx"], -1).astype("f4")
    if p.ndim != 3:
        raise ValueError("expected 2D coordinate planes")
    p[(p < 0).any(-1)] = np.nan
    return p


def write(path, p, scale):
    ok = np.isfinite(p).all(-1)
    if not ok.any():
        raise ValueError("empty surface")
    path.mkdir(parents=True, exist_ok=False)
    for k, plane in zip("zyx", p.transpose(2, 0, 1)):
        tifffile.imwrite(path / f"{k}.tif", np.where(ok, plane, -1).astype("f4"))
    xyz = p[ok, ::-1]
    meta = dict(
        format="tifxyz",
        type="seg",
        uuid=path.stem,
        scale=scale,
        bbox=[xyz.min(0).tolist(), xyz.max(0).tolist()],
    )
    (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def frame(seed):
    a, b, c = seed
    forward = 0.75 * (c - b) + 0.25 * (b - a)
    across = np.gradient(c, axis=0)
    normal = np.cross(forward, across)
    length = np.linalg.norm(normal, axis=-1)
    mask = (length > 1) & np.isfinite(length)
    if not mask.any():
        raise ValueError("no usable seed columns")
    return mask, c[mask], forward[mask], normal[mask] / length[mask, None]


def gather(volume, positions):
    """Group queries so each touched chunk is decompressed once."""
    q = np.rint(positions.reshape(-1, 3)).astype(np.int32)
    chunks = np.array(volume.chunks)
    keep = np.flatnonzero(((q >= 0) & (q < volume.shape)).all(-1))
    dims = (np.array(volume.shape) + chunks - 1) // chunks
    keys = np.ravel_multi_index((q[keep] // chunks).T, dims)
    order = keys.argsort(kind="stable")
    out = np.zeros(len(q), np.uint8)
    for ids in np.split(keep[order], np.flatnonzero(np.diff(keys[order])) + 1):
        if len(ids):
            lo = q[ids[0]] // chunks * chunks
            block = volume[tuple(slice(int(i), int(i + s)) for i, s in zip(lo, chunks))]
            out[ids] = block[tuple((q[ids] - lo).T)]
    return out.reshape(positions.shape[:-1])
