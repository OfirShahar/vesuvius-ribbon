"""Measures on the lateral boundary. No metric below can verify physical sheet identity."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import minimum_filter, label
from scipy.spatial import cKDTree
from .boundary import EDGE, START, STOP, STATIONS, ROWS, inputs
from .community import NAMES
from .transects import hits, lines
from .score import distance
from ribbon.surface import read

PITCH = 0.00864


def norm(x):
    return np.linalg.norm(x, axis=-1)


def dot(x, y):
    return np.sum(x * y, axis=-1)


def triangle_distance(q, tri):
    """Exact distance to triangles. Treat degenerate triangles as edges."""
    a, b, c = tri.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n2 = dot(n, n)
    inside = n2 > 1e-12
    edge = np.full(len(n), np.inf)
    for x, y in [(a, b), (b, c), (c, a)]:
        u = y - x
        v = q - x
        inside &= dot(np.cross(u, v), n) >= 0
        t = np.clip(dot(u, v) / np.maximum(dot(u, u), 1e-20), 0, 1)
        edge = np.minimum(edge, norm(v - t[:, None] * u))
    return np.where(
        inside, np.abs(dot(q - a, n)) / np.sqrt(np.maximum(n2, 1e-12)), edge
    )


def beyond(mesh, grid, threshold=10.0):
    """Reject vertices near any existing mesh triangle or vertex, including edges."""
    a, b, c, d = mesh[:-1, :-1], mesh[1:, :-1], mesh[1:, 1:], mesh[:-1, 1:]
    tri = np.stack([[a, b, c], [a, c, d]]).transpose(0, 2, 3, 1, 4).reshape(-1, 3, 3)
    tri = tri[np.isfinite(tri).all((1, 2))].astype(float)
    center = tri.mean(1)
    radius = norm(tri - center[:, None]).max()
    tree = cKDTree(center)
    verts = cKDTree(mesh[np.isfinite(mesh).all(-1)])
    far = np.isfinite(grid).all(-1)
    for i, j in zip(*np.where(far)):
        p = grid[i, j].astype(float)
        if verts.query(p)[0] <= threshold:
            far[i, j] = False
            continue
        ids = tree.query_ball_point(p, radius + threshold)
        if ids and np.any(triangle_distance(p, tri[ids]) <= threshold):
            far[i, j] = False
    return far


def areas(grid, mask):
    a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]
    n = np.cross(b - a, c - a)
    m = np.cross(c - a, d - a)
    sizes = (norm(n) + norm(m)).astype(float) * (PITCH**2 / 2)
    valid = mask[:-1, :-1] & mask[1:, :-1] & mask[1:, 1:] & mask[:-1, 1:]
    plausible = valid & (dot(n, m) > 0)
    for edge in (b - a, c - b, d - c, a - d):
        plausible &= (norm(edge) >= 12) & (norm(edge) <= 30)
    labels, k = label(plausible)
    components = np.bincount(labels[plausible], weights=sizes[plausible], minlength=2)
    return dict(
        quads=int(valid.sum()),
        area=float(sizes[valid].sum()),
        plausible_area=float(sizes[plausible].sum()),
        components=int(k),
        largest=float(components.max()),
        plausible_quads=int(plausible.sum()),
    )


def compare(mesh, seed, grid, marks):
    # Full resolution for CT intersections, common 20-voxel lattice for area and reference.
    step = (len(grid) - 1) // (len(seed) - 1)
    g = grid[::step, ::step]
    np.testing.assert_allclose(g[:, :3], seed, atol=1e-5)
    p = g[:, 3:]
    row, col = np.mgrid[START:STOP, EDGE + 1 : EDGE + 13]
    eligible = np.ones(row.shape, bool)
    eligible[[0, -1]] = False
    available = np.isfinite(mesh).all(-1)
    published = available[row, col]
    strict = minimum_filter(available, 5, mode="constant")[row, col] & eligible
    produced = np.isfinite(p).all(-1)
    i, j = np.nonzero(strict & produced)
    err = np.full(row.shape, np.inf)
    err[i, j] = distance(p[i, j], mesh, row[i, j], col[i, j])
    out = dict(
        sites=int(eligible.sum()),
        covered=int((eligible & produced).sum()),
        overlap=int((published & eligible).sum()),
        evaluable=int(strict.sum()),
        scored=int(len(i)),
        hits=int((err <= 3).sum()),
        severe=int(((err > 10) & strict & produced).sum()),
    )
    last = np.max(np.where(available, np.arange(mesh.shape[1]), -1), axis=1)
    outside = eligible & (col > last[row])
    far = outside & beyond(mesh, p)
    out["outside_sites"] = int(outside.sum())
    out["outside_available"] = int((outside & produced).sum())
    out["far_sites"] = int(far.sum())
    for name, mask in [("full", eligible), ("outside", outside), ("far", far)]:
        out[name] = areas(p, mask & produced)
    e = []
    out["xy"] = {}
    excess = 0
    outside_errors = []
    for r in ROWS:
        segs = lines(seed, r, grid)
        offsets = [hits(segs, x) for x in STATIONS]
        out["xy"][r] = offsets
        ref = lines(seed, r, mesh[START:STOP, EDGE - 2 : EDGE + 13])
        for x, y, t in zip(STATIONS, offsets, marks["offsets"][str(r)]):
            if t is not None:
                if len(y) > 1:
                    excess += 1
                e.append(abs(y[0] - t) if len(y) == 1 else np.inf)
                if not hits(ref, x):
                    outside_errors.append(e[-1])
    ext = np.array(outside_errors)
    out["visual_no_local_reference"] = dict(
        marked=len(ext),
        unique=int(np.isfinite(ext).sum()),
        hits=int((ext <= 3).sum()),
        within10=int((ext <= 10).sum()),
        severe=int(((ext > 10) & np.isfinite(ext)).sum()),
    )
    e = np.array(e)
    out["visual"] = dict(
        marked=len(e),
        unique=int(np.isfinite(e).sum()),
        multi=excess,
        hits=int((e <= 3).sum()),
        within10=int((e <= 10).sum()),
        severe=int(((e > 10) & np.isfinite(e)).sum()),
    )
    return out


def read_marks(path):
    if str(path) == "-":
        return dict(
            stations=list(STATIONS),
            offsets={str(r): [None] * len(STATIONS) for r in ROWS},
        )
    marks = json.loads(path.read_text())
    if marks["stations"] != list(STATIONS):
        raise ValueError("station mismatch")
    for r in ROWS:
        offsets = marks["offsets"][str(r)]
        if len(offsets) != len(STATIONS) or any(
            y is not None and (not np.isfinite(y) or abs(y) > 70) for y in offsets
        ):
            raise ValueError("invalid estimate")
    return marks


def run(a):
    seed = inputs(a.inputs)
    mesh = read(a.inputs / NAMES["0306B"])
    a.out.mkdir(exist_ok=False, parents=True)
    marks = read_marks(a.marks)
    grids = {
        "Ribbon": read(a.local / "front.tifxyz").transpose(1, 0, 2),
        "Checked": read(a.local / "checked.tifxyz").transpose(1, 0, 2),
    }
    if a.recto:
        if (a.recto / "missing.json").exists():
            raise ValueError("Incomplete solver cache")
        grids["Recto"] = np.load(a.recto / "recto.npy")
    for path, store in [
        (a.local, a.inputs / "PHerc0306B/m7.zarr/0"),
        (a.recto, a.data / "0306B"),
    ]:
        if path:
            for k in json.loads((path / "reads.json").read_text()):
                f = store.joinpath(*map(str, k))
                if not f.exists() or not f.stat().st_size:
                    raise FileNotFoundError(f)
    result = {name: compare(mesh, seed, g, marks) for name, g in grids.items()}
    (a.out / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    if a.render:
        from .edge_view import render

        render(mesh, seed, grids, marks, a.data / "0306B", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "data", "local", "marks", "out"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--recto", type=Path)
    ap.add_argument("--render", action="store_true")
    run(ap.parse_args())
