"""Two-ended min-sum surface paths along columns, coordinated across a registered strip."""

import numpy as np

OFF = np.arange(-40, 41, dtype="f")
from ribbon.bridge import local


def path(cost, lam, OFF=OFF):
    """Condition each column on offset zero at both ends, including both seam steps."""
    h, w, n = cost.shape
    transition = lam * (OFF[:, None] - OFF[None, :]) ** 2
    initial = lam * OFF**2
    fwd = np.empty_like(cost)
    fwd[0] = cost[0] + initial
    for i in range(1, h):
        fwd[i] = cost[i] + (fwd[i - 1, :, None, :] + transition).min(2)
    suffix = np.empty_like(cost)
    suffix[-1] = initial
    pos = np.empty((h, w), dtype="i")
    pos[-1] = (fwd[-1] + initial).argmin(1)
    for i in range(h - 2, -1, -1):
        suffix[i] = (
            suffix[i + 1, :, None, :] + cost[i + 1, :, None, :] + transition
        ).min(2)
        pos[i] = (fwd[i] + transition[pos[i + 1]]).argmin(1)
    marginal = fwd + suffix
    marginal -= marginal.min(2, keepdims=True)
    return pos, marginal


def cross(marginal, lam, OFF=OFF):
    """Left and right messages from the cost of forcing each path through a candidate."""
    h, w, n = marginal.shape
    smooth = lam * (OFF[:, None] - OFF[None, :]) ** 2
    messages = np.zeros_like(marginal)
    for direction in (1, -1):
        q = np.zeros_like(marginal[:, 0])
        for j in range(w)[::direction]:
            messages[:, j] += q
            q = (marginal[:, j, None, :] + 0.75 * q[:, None, :] + smooth).min(2)
            q -= q.min(1, keepdims=True)
            np.minimum(q, 1.5, out=q)
    return messages


def solve(left, right, front, back, chord, normal, field, samples):
    n = len(front)
    t = np.arange(1, n + 1, dtype="f")[:, None, None] / (n + 1)
    a, b = left[-1], right[0]
    v, w = a - left[-2], right[1] - b
    cubic = (
        a
        + (b - a) * t * t * (3 - 2 * t)
        + (n + 1) * t * (1 - t) * ((1 - t) * v - t * w)
    )

    # Score only evidence acquired between the two visible banks.
    def lift(index):
        return chord + normal * OFF[index][..., None]

    cases = dict(
        front=front,
        back=back,
        half=np.concatenate([front[:6], back[6:]]),
        blend=(1 - t) * front + t * back,
        linear=chord,
        cubic=cubic,
        snap=lift((field - 0.004 * OFF**2).argmax(2)),
    )
    center, axis = local(left, right, front, back)
    offsets = np.arange(-14, 15, dtype="f")

    def position(idx, score):
        # Refine the selected discrete peak with a bounded parabola.
        r, c = np.indices(idx.shape)
        lo = score[r, c, (idx - 1).clip(0)]
        hi = score[r, c, (idx + 1).clip(max=len(offsets) - 1)]
        val = score[r, c, idx]
        sub = (0.5 * (lo - hi) / (lo + hi - 2 * val).clip(1.0e-5)).clip(-0.5, 0.5)
        return center + axis * (offsets[idx] + sub)[..., None]

    cost = 0.011 * offsets**2 - samples
    idx, msg = path(cost, 0.022, offsets)
    cases["local_snap"] = position(cost.argmin(2), cost)
    cases["path"] = position(idx, cost)
    coupled = cost + 0.40 * cross(msg, 0.018, offsets)
    idx, _ = path(coupled, 0.022, offsets)
    cases["bridge"] = position(idx, coupled)
    return cases
