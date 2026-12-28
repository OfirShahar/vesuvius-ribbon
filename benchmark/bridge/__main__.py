"""Rebuild training features or rerun the paired transfer comparison on prepared ATLAS crops."""

from pathlib import Path
from functools import lru_cache
import argparse
from hashlib import sha256
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from numcodecs import blosc
from ribbon.bridge import CheckedVolume, MODEL, DIGEST, features, featurize, correct
from ribbon.surface import gather, read, write
from ribbon.front import unit
from .controls import solve, OFF
from .cases import cut, cohort, OBJECTS, target
from .score import measure
from .stats import report


class BinaryChunk:
    """Only for callers using the M7 >127 predicate."""

    def __init__(self, a):
        self.shape = a.shape
        self.bits = np.packbits(a > 127, axis=None, bitorder="little")

    def __getitem__(self, indices):
        pos = np.ravel_multi_index(indices, self.shape)
        return (((self.bits[pos // 8] >> (pos % 8).astype("u1")) & 1) * 255).astype(
            "u1"
        )


class Cache(CheckedVolume):
    @lru_cache(640)
    def chunk(self, key):
        return BinaryChunk(CheckedVolume.chunk.__wrapped__(self, key))


def controls(x, v):
    z = x.copy()
    chord = z["chord"]
    z.pop("dense")
    n = unit(np.cross(z["right"][0] - z["left"][-1], np.gradient(chord, axis=1)))
    hits = gather(v, chord[:, :, None] + n[:, :, None] * OFF[:, None]) > 127
    field = gaussian_filter1d(hits.astype("f"), 1.6, axis=-1, mode="constant")
    a = solve(**z, normal=n, field=field)
    a["regularized"] = a.pop("bridge")
    return a


def main(split, root, out, model):
    blosc.set_nthreads(1)
    if model == MODEL and sha256(model.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Weights changed")
    out.mkdir(parents=True)
    frozen = {"weights": sha256(model.read_bytes()).hexdigest()}
    for obj in OBJECTS[split]:
        ids = cohort()[obj]["used"]
        source = root / obj
        volume = Cache(source / "m7.zarr/0")
        rows = []
        X, Y = [], []
        for key in ids:
            ref = cut(read(source / "verified_patches" / key))
            if ref is None:
                raise ValueError(key)
            a, b = ref[:3].copy(), ref[-3:].copy()
            x = features(a, b, volume)
            if split == "dev":
                center, normal, f = featurize(**x)
                X.append(f)
                Y.append(target(center, normal, ref))
                continue
            if key == ids[0]:
                for name, grid in [("before", a), ("after", b)]:
                    write(out / obj / (name + ".tifxyz"), grid, [0.05, 0.05])
            row = controls(x, volume)
            row["bridge"] = correct(model, **x)
            rows.append(row)
        if split == "dev":
            np.savez(out / (obj + "-train.npz"), x=X, y=Y)
        else:
            p = out / (obj + ".npz")
            np.savez(p, ids=ids, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
            frozen[obj] = sha256(p.read_bytes()).hexdigest()
        print(obj, len(ids), "patches", len(volume.reads), "chunks", flush=True)
        Cache.chunk.cache_clear()
    if split == "dev":
        return
    (out / "frozen.json").write_text(json.dumps(frozen, indent=2))
    for obj in OBJECTS[split]:
        p = out / (obj + ".npz")
        if sha256(p.read_bytes()).hexdigest() != frozen[obj]:
            raise ValueError(p)
        data = dict(np.load(p))
        ids = data.pop("ids")
        ref = np.stack(
            [cut(read(root / obj / "verified_patches" / key)) for key in ids]
        )
        results = {k: measure(ref, a)[0] for k, a in data.items()}
        np.savez(out / (obj + "-metrics.npz"), ids=ids, centers=ref[:, 9, 6], **results)
    report(split, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split", choices=["dev", "test"])
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", type=Path, default=MODEL)
    main(**vars(ap.parse_args()))
