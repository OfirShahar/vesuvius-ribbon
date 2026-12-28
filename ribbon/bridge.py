"""Propose the interior of a 12-row gap between registered three-row mesh boundaries."""

import argparse
from functools import lru_cache
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.special import expit
from scipy.ndimage import gaussian_filter1d
from .front import advance, unit
from .pipeline import load_mesh
from .surface import gather, open_volume, write

MODEL = Path(__file__).parent / "models" / "bridge.npz"
DIGEST = "7fa59e25564a0ba81aa76b67be534d366e2a682e8bc9f234c6c452fae577b637"


class CheckedVolume:
    """Fail on an absent chunk instead of letting the Zarr fill value affect growth."""

    def __init__(self, root):
        self.root = root
        self.volume = open_volume(root)
        self.shape = self.volume.shape
        self.chunks = self.volume.chunks
        self.reads = set()

    def __getitem__(self, slices):
        key = tuple(int(s.start // c) for s, c in zip(slices, self.chunks))
        self.reads.add(key)
        return self.chunk(key)

    @lru_cache(28)
    def chunk(self, key):
        if not self.root.joinpath(*map(str, key)).is_file():
            raise FileNotFoundError(f"Missing M7 chunk at {key}")
        return self.volume[
            tuple(slice(i * c, (i + 1) * c) for i, c in zip(key, self.chunks))
        ]


def local(left, right, front, back, **_):
    t = np.arange(1, 13, dtype="f")[:, None, None] / 13
    center = (1 - t) * front + t * back
    full = np.concatenate([left[-1:], center, right[:1]])
    normal = unit(np.cross(full[2:] - full[:-2], np.gradient(center, axis=1)))
    return center, normal


def profile(v, center, normal):
    offsets = np.arange(-14, 15, dtype="f")
    points = center[..., None, :] + normal[..., None, :] * offsets[:, None]
    return gaussian_filter1d(
        (gather(v, points) > 127).astype("f"), 1.6, axis=-1, mode="constant"
    )


def neighborhood(v, base, normal, left, right):
    full = np.concatenate([left[-1:], base, right[:1]])
    f = unit(full[2:] - full[:-2])
    g = unit(np.cross(normal, f))
    u, w = np.mgrid[-8:9:4, -8:9:4].astype("f")
    points = (
        base[:, :, None, :]
        + u.ravel()[:, None] * f[:, :, None, :]
        + w.ravel()[:, None] * g[:, :, None, :]
    )
    depth = np.arange(-14, 15, dtype="f")
    pos = points[..., None, :] + normal[:, :, None, None, :] * depth[:, None]
    a = (gather(v, pos) > 127).astype("f")
    return gaussian_filter1d(a.mean(2), 1, axis=-1, mode="constant")


def featurize(left, right, front, back, chord, samples, dense, **_):
    base, normal = local(left, right, front, back)
    whole = np.concatenate([left, base, right])
    f = unit(whole[4:-2] - whole[2:-4])
    g = unit(np.cross(normal, f))

    def dot(x, y):
        return (x * y).sum(-1)

    channels = [
        *np.moveaxis(dense, -1, 0),
        *np.moveaxis(samples, -1, 0),
        np.broadcast_to(np.arange(1, 13)[:, None] / 13 - 0.5, base.shape[:2]),
    ]
    for delta in (front - base, back - base, chord - base):
        channels.extend(
            [dot(delta, normal) / 6, dot(delta, f) / 12, dot(delta, g) / 12]
        )
    for a in (base, front, back):
        grid = np.concatenate([left, a, right])
        dy = grid[4:-2] - grid[2:-4]
        dx = np.gradient(a, axis=1)
        channels.extend(
            [
                (np.linalg.norm(dy, axis=-1) - 40) / 6,
                (np.linalg.norm(dx, axis=-1) - 20) / 4,
                dot(unit(dy), unit(dx)) * 4,
            ]
        )
        for diff in (
            grid[4:-2] + grid[2:-4] - 2 * a,
            np.gradient(dx, axis=1),
            np.gradient(dy, axis=1),
        ):
            channels.append(dot(diff, normal) / 4)
        channels.extend([dot(dy, normal) / 8, dot(dx, normal) / 4])
    return base, normal, np.stack(channels).clip(-3, 3).astype("f")


@lru_cache(1)
def weights(file):
    with np.load(file) as f:
        return dict(f)


def forward(x, w):
    h, b = x.shape[-2:]
    for layer in [0, 2, 5, 7]:
        m = w[f"{layer}.weight"]
        if m.shape[-1] == 3:
            x = np.lib.stride_tricks.sliding_window_view(
                np.pad(x, ((0, 0), (1, 1), (1, 1))), (3, 3), axis=(1, 2)
            )
            x = x.transpose(0, 3, 4, 1, 2)
        x = m.reshape(len(m), -1) @ x.reshape(-1, h * b)
        x = x.reshape(-1, h, b) + w[f"{layer}.bias"][:, None, None]
        if layer < 7:
            x = x * expit(x)
    return x[0]


def correct(file, **case):
    base, n, x = featurize(**case)
    return base + n * forward(x, weights(file)).clip(-12, 12)[..., None]


def features(left, right, v):
    if (
        left.ndim != 3
        or left.shape[::2] != (3, 3)
        or not 13 <= left.shape[1] <= 166
        or right.shape != left.shape
    ):
        raise ValueError(
            "Expected two three-row, meshes of equal width (13 to 166 columns) in increasing row order"
        )
    if not np.isfinite([left, right]).all():
        raise ValueError("Missing anchor vertices")
    for grid in (left, right):
        if np.any(grid < 0) or np.any(grid >= v.shape):
            raise ValueError("Anchors outside volume")
    front = advance(left.copy(), v, 12)[0]
    back = advance(right[::-1].copy(), v, 12)[0][::-1]
    if not np.isfinite([front, back]).all():
        raise ValueError("Incomplete growth")
    t = np.arange(1, 13, dtype="f")[:, None, None] / 13
    chord = (1 - t) * left[-1] + t * right[0]
    base, normal = local(left, right, front, back)
    if not np.isfinite(normal).all() or np.any(np.linalg.norm(normal, axis=2) < 0.9):
        raise ValueError("Degenerate surface frame")
    if np.any(base < 27) or np.any(base >= np.array(v.shape) - 27):
        raise ValueError("Profile too close to scan boundary")
    return dict(
        left=left,
        right=right,
        front=front,
        back=back,
        chord=chord,
        samples=profile(v, base, normal),
        dense=neighborhood(v, base, normal, left, right),
    )


def repair(left, right, v):
    if sha256(MODEL.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Model checksum mismatch")
    pred = correct(MODEL, **features(left, right, v))
    if not np.isfinite(pred).all() or np.any(pred < 0) or np.any(pred >= v.shape):
        raise ValueError("Invalid output")
    pred[:, [0, 1, -2, -1]] = np.nan
    return np.concatenate([left, pred, right])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "array", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    v = CheckedVolume(args.array)
    pred = repair(load_mesh(args.before), load_mesh(args.after), v)
    write(args.out, pred, [0.05, 0.05])
    print(
        f"Wrote {12 * (pred.shape[1] - 4)} proposed vertices and both anchors. "
        "Inspect against CT before merging."
    )


if __name__ == "__main__":
    main()
