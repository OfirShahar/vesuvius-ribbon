"""Reference-free controls. Each receives only three seed rows and the M7 array."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from ribbon.front import advance
from ribbon.surface import frame, gather, write, SUB

RADIUS = 80


def section(seed, volume, rows):
    mask, edge, step, normal = frame(seed)
    base = edge + np.arange(1, rows * SUB + 1, dtype="f4")[:, None, None] * step / SUB
    depth = np.arange(-RADIUS, RADIUS + 1, dtype="f4")
    positions = base[:, :, None, :] + depth[:, None] * normal[:, None, :]
    return mask, base, normal, gather(volume, positions) > 127


def transition(prev, stiffness, limit):
    # Bounded quadratic min-convolution over integer normal offsets.
    best = prev.copy()
    delta = np.zeros(prev.shape, np.int8)
    for d in range(1, limit + 1):
        for s, t, sign in [
            (slice(d, None), slice(-d), 1),
            (slice(-d), slice(d, None), -1),
        ]:
            cost = prev[..., s] + stiffness * d**2
            win = cost < best[..., t]
            delta[..., t][win] = sign * d
            np.minimum(cost, best[..., t], out=best[..., t])
    return best, delta


def path(cost):
    prev = np.full_like(cost[0], np.inf)
    prev[:, RADIUS] = 0
    back = []
    forward = []
    for unary in cost:
        prev, step = transition(prev, 0.065, 6)
        prev += unary
        back.append(step)
        forward.append(prev)
    idx = prev.argmin(1)
    col = np.arange(len(idx))
    offsets = []
    for step in reversed(back):
        offsets.append(idx - RADIUS)
        idx = idx + step[col, idx]
    return np.stack(offsets[::-1]), np.stack(forward)


def solve(hits, mask):
    depth = np.arange(-RADIUS, RADIUS + 1)
    # Smoothed binary occupancy rewards the middle of thin runs.
    evidence = gaussian_filter1d(hits.astype("f4"), 1.5, axis=-1, mode="constant")
    cost = 1 - evidence
    greedy = np.zeros(hits.shape[:2], np.int32)
    for t, h in enumerate(hits):
        distance = abs(depth - greedy[t - 1, :, None])
        maxima = (evidence[t] >= np.roll(evidence[t], 1, axis=1)) & (
            evidence[t] >= np.roll(evidence[t], -1, axis=1)
        )
        valid = h & maxima & (distance <= 6)
        greedy[t] = np.where(
            valid.any(1),
            np.where(valid, distance, 999).argmin(1) - RADIUS,
            greedy[t - 1],
        )
    single, fwd = path(cost)
    # Min-marginals on the seed-connected path, then two transverse passes.
    suffix = np.zeros_like(cost[0])
    for t in range(len(cost) - 1, -1, -1):
        fwd[t] += suffix
        suffix, _ = transition(suffix + cost[t], 0.065, 6)
    marginal = np.minimum(fwd - fwd.min(-1, keepdims=True), 3)
    message = np.zeros_like(cost)
    cols = np.flatnonzero(mask)
    for direction in (1, -1):
        state = np.zeros_like(cost[:, 0])
        last = -100
        for j in range(len(cols))[::direction]:
            if abs(cols[j] - last) != 1:
                state.fill(0)
            message[:, j] += state
            state, _ = transition(0.65 * state + marginal[:, j], 0.035, 9)
            state = np.minimum(state - state.min(-1, keepdims=True), 2)
            last = cols[j]
    joint, _ = path(cost + 0.35 * message)
    return dict(linear=np.zeros_like(single), greedy=greedy, single=single, joint=joint)


def march(hits, mask, base, normal):
    """Advect along estimated local velocity, reconcile neighbors in scanner space."""
    depth = np.arange(-RADIUS, RADIUS + 1, dtype="f4")
    evidence = gaussian_filter1d(hits.astype("f4"), 1.6, axis=-1, mode="constant")
    x = np.zeros(len(normal), "f4")
    velocity = x.copy()
    cols = np.flatnonzero(mask)
    left = np.r_[False, np.diff(cols) == 1]
    right = np.r_[np.diff(cols) == 1, False]
    interior = left & right
    offsets = []
    for t, field in enumerate(evidence):
        prior = x + velocity
        # Project the local chord midpoint onto the current sampling ray.
        guide = prior
        for iteration in range(3):
            points = base[t] + normal * guide[:, None]
            chord = (np.roll(points, 1, axis=0) + np.roll(points, -1, axis=0)) * 0.5
            lateral = ((chord - points) * normal).sum(1).clip(-8, 8)
            target = prior + np.where(interior, 0.5 * (guide - prior + lateral), 0)
            delta = depth - target[:, None]
            score = field - 0.015 * delta**2
            idx = score.argmax(1)
            choice = depth[idx]
            guide = np.where(field[np.arange(len(x)), idx] > 0.2, choice, target)
        velocity = 0.65 * velocity + 0.35 * (guide - x)
        velocity = np.clip(velocity, -4, 4)
        x = np.clip(guide, -RADIUS, RADIUS)
        offsets.append(x)
    return np.stack(offsets)


def project(mask, base, normal, offsets):
    out = np.full((len(base) // SUB, len(mask), 3), np.nan, "f4")
    out[:, mask] = (base + offsets[..., None] * normal)[SUB - 1 :: SUB]
    return out


def roll(seed, volume, rows):
    """Refresh the tangent frame every two mesh rows, normalizing local stretch."""
    out = []
    work = seed.copy()
    for start in range(0, rows, 2):
        mask, edge, step, normal = frame(work)
        size = min(2, rows - start)
        step = step * (20 / np.linalg.norm(step, axis=-1, keepdims=True).clip(10, 40))
        base = (
            edge + np.arange(1, size * SUB + 1, dtype="f4")[:, None, None] * step / SUB
        )
        depth = np.arange(-RADIUS, RADIUS + 1, dtype="f4")
        hits = (
            gather(volume, base[:, :, None, :] + depth[:, None] * normal[:, None, :])
            > 127
        )
        offsets = march(hits, mask, base, normal)
        block = project(mask, base, normal, offsets)
        out.extend(block)
        work = np.concatenate([work, block])[-3:]
    return np.stack(out)


def controls(seed, vol, folder, sign):
    mask, base, normal, hits = section(seed, vol, 8)
    paths = solve(hits, mask)
    paths["march"] = march(hits, mask, base, normal)
    predictions = {
        name: project(mask, base, normal, offsets) for name, offsets in paths.items()
    }
    predictions["roll"] = roll(seed, vol, 8)
    predictions["independent"] = advance(seed, vol, 8, lateral=False)[0]
    for name, strip in predictions.items():
        write(
            folder / (name + ".tifxyz"),
            np.concatenate([seed, strip])[::sign],
            [0.05, 0.05],
        )
    np.savez_compressed(folder / "paths.npz", mask=mask, hits=hits, **paths)
