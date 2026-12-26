"""Freeze features from proposed geometry before measuring errors against any target."""
import argparse
from pathlib import Path
import json
import numpy as np
from .atlas import Mirror, crop, predict
from .atlas_inputs import BANDS, TRANSFER
from .score import distance
from ribbon.risk import features
from ribbon.surface import read


def extract(root, out, transfer=False):
    out.mkdir(exist_ok=False, parents=True)
    R, C = np.mgrid[3:11, 2:11]
    for obj in TRANSFER if transfer else BANDS:
        vol = Mirror(root / obj / "m7.zarr/0")
        records = []
        reads = set()
        excluded = {}
        for path in sorted((root / obj / "verified_patches").glob(obj + "-*")):
            grid = crop(read(path))
            if grid is None:
                if not transfer:
                    raise ValueError(path)
                excluded[path.name] = "incomplete"
                continue
            vol.reads.clear()
            seed = grid[:3].copy()
            front, roll, keep, support = predict(seed, vol)
            proposals = [np.concatenate([seed, p]) for p in [front, roll]]
            arrays = [features(p, vol) for p in proposals]
            reads.update(vol.reads)
            if transfer and any(not vol.file(k).is_file() for k in vol.reads):
                excluded[path.name] = "missing"
                continue
            names = arrays[0][0]
            geo = features(proposals[0])[0]
            assert names[: len(geo)] == geo
            x = np.stack([a[:, 2:11] for _, a in arrays])
            e = np.stack(
                [
                    distance(
                        p[R, C].reshape(-1, 3), grid, R.ravel(), C.ravel()
                    ).reshape(R.shape)
                    for p in proposals
                ]
            )
            records.append((path.name, x, e, keep[:, 2:11], support[:, 2:11]))
        (out / (obj + "-reads.json")).write_text(
            json.dumps(dict(reads=sorted(reads), excluded=excluded))
        )
        vol.reads = reads
        missing = [k for k in vol.reads if not vol.file(k).is_file()]
        print(
            obj,
            len(records),
            "read",
            len(vol.reads),
            "missing",
            len(missing),
            flush=True,
        )
        if missing and not transfer:
            raise FileNotFoundError(missing)
        ids, x, e, keep, support = map(np.array, zip(*records))
        np.savez_compressed(
            out / (obj + ".npz"),
            ids=ids,
            x=x,
            e=e,
            keep=keep,
            support=support,
            names=names,
            n_geo=len(geo),
        )
        vol.block.cache_clear()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--transfer", action="store_true")
    extract(**vars(ap.parse_args()))
