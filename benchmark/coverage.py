"""Secondary geometric checks, evaluated after the primary comparison."""
import numpy as np


def footprint(grid, mask, pitch):
    """Reference area of quads whose four corners satisfy mask, square mm."""
    a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]

    def area(u, v):
        return 0.5 * np.linalg.norm(np.cross(u - a, v - a), axis=-1)

    keep = mask[:-1, :-1] & mask[1:, :-1] & mask[1:, 1:] & mask[:-1, 1:]
    areas = area(b, c) + area(c, d)
    return float(areas[keep].sum(dtype=float) * (pitch / 1000) ** 2)


def sensitivity(ref, ok, e, f, sel, o):
    pitch = 9.362 if o == "0211" else 8.64
    return np.array(
        [
            footprint(ref, mask, pitch)
            for mask in (
                ok,
                ok & (e <= 3),
                ok & (f <= 3),
                ok & sel,
                ok & sel & (e <= 3),
            )
        ]
        + [np.sum(ok & (err <= 5)) for err in (e, f)]
    )
