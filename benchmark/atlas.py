"""Paired extension test on centered 20-voxel ATLAS-15k subgrids."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic
from functools import lru_cache
import numpy as np
from .controls import roll
from .score import distance
from .selection import expected_counts
from ribbon.front import advance
from ribbon.screen import keep
from ribbon.surface import frame, open_volume, read


class Mirror:
    def __init__(self, path):
        self.path = path
        self.vol = open_volume(path)
        self.shape = self.vol.shape
        self.chunks = self.vol.chunks
        self.reads = set()

    def __getitem__(self, slices):
        key = tuple(int(s.start // c) for s, c in zip(slices, self.chunks))
        self.reads.add(key)
        return self.block(key)

    @lru_cache(maxsize=40)
    def block(self, key):
        return self.vol[
            tuple(slice(i * c, (i + 1) * c) for i, c in zip(key, self.chunks))
        ]

    def file(self, key):
        return self.path.joinpath(*map(str, key))


def crop(m):
    if min(m.shape[:2]) < 13:
        return None
    r, c = [(n - 13) // 2 for n in m.shape[:2]]
    a = m[r : r + 13, c : c + 13]
    return a if np.isfinite(a).all() else None


def predict(seed, v):
    raw, strength = advance(seed, v, 8)
    checked = keep(raw, strength)
    mask, edge, _, normal = frame(seed)
    if not mask.all():
        raise ValueError("degenerate seed")
    reverse = advance(raw[-1:-4:-1], v, 6)[0][-1]
    checked &= np.abs(((reverse - edge) * normal).sum(1)) <= 4
    return raw, roll(seed, v, 8), checked, np.minimum.accumulate(strength, axis=0)


def evaluate(m, v):
    raw, control, checked, priority = predict(m[:3].copy(), v)
    r, c = np.mgrid[3:11, 2:11]

    def error(p):
        return distance(p[:, 2:11].reshape(-1, 3), m, r.ravel(), c.ravel()).reshape(
            r.shape
        )

    def counts(e):
        return [e.size, int((e <= 3).sum()), int((e > 10).sum())]

    e, f = error(raw), error(control)
    accept = checked[:, 2:11]
    expected = sum(
        expected_counts(row, p, int(sel.sum()))
        for row, p, sel in zip(e, priority[:, 2:11], accept)
    )
    return dict(
        front=counts(e),
        roll=counts(f),
        front_end=counts(e[-1]),
        roll_end=counts(f[-1]),
        checked=counts(e[accept]),
        support=expected.tolist(),
    )


def summarize(results):
    if not results:
        return {}
    d = {key: np.sum([r[key] for r in results], axis=0).tolist() for key in results[0]}
    for suffix in ["", "_end"]:
        diff = np.array(
            [r["front" + suffix][1] - r["roll" + suffix][1] for r in results]
        )
        d["win_tie_loss" + suffix] = [
            int((diff > 0).sum()),
            int((diff == 0).sum()),
            int((diff < 0).sum()),
        ]
    return d


def run(root, out):
    out.mkdir(exist_ok=False, parents=True)
    result = {}
    for obj in ["PHerc0175A", "PHerc0306B"]:
        start = monotonic()
        parent = root / obj
        volume = Mirror(parent / "m7.zarr/0")
        records = {}
        present = {}
        for i, folder in enumerate(
            sorted((parent / "verified_patches").glob(obj + "-*"))
        ):
            m = crop(read(folder))
            if m is None:
                records[folder.name] = dict(status="incomplete")
                continue
            volume.reads.clear()
            stats = evaluate(m, volume)
            for k in volume.reads:
                if k not in present:
                    f = volume.file(k)
                    present[k] = f.is_file() and f.stat().st_size > 0
            missing = [k for k in volume.reads if not present[k]]
            records[folder.name] = dict(
                status="missing" if missing else "complete",
                grid=hashlib.sha256(m.astype("<f4").tobytes()).hexdigest(),
                reads=sorted(volume.reads),
                missing=sorted(missing),
                stats=stats,
            )
            if i % 25 == 0:
                print(obj, i, round(monotonic() - start, 2), flush=True)
        if not records:
            raise FileNotFoundError(parent)
        (out / (obj + ".json")).write_text(
            json.dumps(records, indent=2, allow_nan=False) + "\n"
        )
        counts = {
            s: sum(r["status"] == s for r in records.values())
            for s in ("complete", "incomplete", "missing")
        }
        result[obj] = dict(
            patches=counts,
            scores=summarize(
                [r["stats"] for r in records.values() if r["status"] == "complete"]
            ),
        )
        print(obj, result[obj], round(monotonic() - start, 2), flush=True)
        volume.block.cache_clear()
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
