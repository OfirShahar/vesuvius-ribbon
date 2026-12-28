"""Read the pinned labels in their native annotation grids."""

import json

import cv2
import numpy as np
from numcodecs import blosc

LABELS = "ink-labels/2.403um-volume-20260319124803/20260918"
TILES = {
    "20260220213127-w00": [(312, 624), (416, 624), (520, 520)],
    "20260220214732-auto_grown_20260220144552896": [(520, 312), (156, 416)],
    "20260221022814-auto_grown_20260220174252405": [(208, 468)],
}
SCANS = ("20260319124803-2.403um", "20250821151531-9.366um")


def mesh(root, s, scan):
    p = root / "segments" / s / "mesh" / f"{s[:14]}-on-{scan}.tifxyz"
    a = np.stack([cv2.imread(str(p / (c + ".tif")), -1) for c in "xyz"], -1).astype(
        float
    )
    a[np.all(a == -1, -1)] = np.nan
    return a, json.loads((p / "meta.json").read_text())["scale"][0]


def sample_label(path, yx):
    """Read selected pixels from a single indexed Zarr v3 shard."""
    meta = json.loads((path / "zarr.json").read_text())
    cfg = meta["codecs"][0]["configuration"]
    shape = np.array(meta["shape"])
    big = np.array(meta["chunk_grid"]["configuration"]["chunk_shape"])
    assert (shape <= big).all() and cfg["chunk_shape"] == [512, 512]
    assert meta["data_type"] == "uint8" and cfg["index_location"] == "end"
    assert cfg["codecs"][-1]["name"] == "blosc" and meta["fill_value"] == 0
    data = (path / "c/0/0").read_bytes()
    n = big // 512
    idx = np.frombuffer(
        data, "<u8", count=int(n.prod() * 2), offset=len(data) - 4 - int(n.prod() * 16)
    ).reshape(*n, 2)
    pix = np.clip(yx, 0, shape - 1)
    val = np.zeros(len(pix), bool)
    groups = np.ravel_multi_index((pix // 512).T, n)
    for g in np.unique(groups):
        i, j = np.unravel_index(g, n)
        offset, size = map(int, idx[i, j])
        if offset == 2**64 - 1 and size == offset:
            continue
        a = np.frombuffer(blosc.decompress(data[offset : offset + size]), "u1").reshape(
            512, 512
        )
        use = groups == g
        val[use] = a[tuple((pix[use] % 512).T)] > 0
    return val


def mapped(xyz, yx, shape):
    frac = (yx + 0.5) * (np.array(xyz.shape[:2]) / np.array(shape)) - 0.5
    row, col = np.floor(frac).astype(int).T
    if (
        row.min() < 0
        or col.min() < 0
        or row.max() + 1 >= len(xyz)
        or col.max() + 1 >= xyz.shape[1]
    ):
        raise ValueError("outside native mesh")
    u, v = (frac % 1).T[:, :, None]
    return (
        xyz[row, col] * (1 - u) * (1 - v)
        + xyz[row + 1, col] * u * (1 - v)
        + xyz[row, col + 1] * (1 - u) * v
        + xyz[row + 1, col + 1] * u * v
    )


def native(root, s):
    fine, scale = mesh(root, s, SCANS[0])
    native_xyz, _ = mesh(root, s, SCANS[1])
    yx = np.concatenate([np.indices((104, 104)).reshape(2, -1).T + p for p in TILES[s]])

    def xyz(dy, dx):
        return mapped(native_xyz, yx + [dy, dx], fine.shape[:2])

    center = xyz(0, 0)
    normal = np.cross(xyz(0, 1) - xyz(0, -1), xyz(1, 0) - xyz(-1, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)

    def label(k):
        return sample_label(
            root / "segments" / s / LABELS / (k + ".zarr") / "0",
            np.rint(yx / scale).astype(int),
        )

    use = label("supervision") & label("validation")
    use &= np.isfinite(fine[tuple(yx.T)]).all(1) & np.isfinite(center + normal).all(1)
    uv = (yx[use] + 0.5) * (
        np.array(native_xyz.shape[:2]) / np.array(fine.shape[:2])
    ) - 0.5
    return (
        native_xyz[..., ::-1].astype("f"),
        uv,
        center[use, ::-1],
        label("inklabels")[use],
    )


VOL = "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"


def winding(folder, w):
    root = folder / w
    meta = json.loads((root / "tifxyz/meta.json").read_text())
    if meta["volume"] != VOL or meta["scale"] != [0.25, 0.25]:
        raise ValueError("Unexpected source")
    xyz = np.stack(
        [cv2.imread(str(root / "tifxyz" / (c + ".tif")), -1) for c in "xyz"], -1
    ).astype(float)
    xyz[(xyz <= 0).any(-1)] = np.nan

    def read(k):
        a = cv2.imread(str(root / "labels" / (k + ".png")), 0)
        if a.shape != tuple(4 * np.array(xyz.shape[:2])):
            raise ValueError("Label canvas mismatch")
        return a[::4, ::4]

    normals = np.cross(np.gradient(xyz, axis=1), np.gradient(xyz, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    valid = (read("mask") > 0) & np.isfinite(normals + xyz).all(-1)
    grid = xyz[::5, ::5, ::-1].astype("f")
    return (
        grid,
        np.argwhere(valid) / 5.0,
        xyz[valid, ::-1],
        read("inklabels")[valid] > 127,
    )
