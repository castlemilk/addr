"""Fit straight eaves between fixed anchors. A chain may gain or lose vertices."""

from dataclasses import dataclass

import numpy as np
from shapely import Polygon

from .eave_pivots import features, magnitude, spans
from .level_contours import cross

STEPS = np.array(
    [-1.92, -1.44, -0.96, -0.66, -0.42, -0.24, 0.0, 0.24, 0.42, 0.66, 0.96, 1.44, 1.92]
)
GRID = np.stack(np.meshgrid(STEPS, STEPS), -1).reshape(-1, 2)


@dataclass
class Proposal:
    kind: str
    poly: Polygon
    x: dict


def scores(frame, lines, g, net):
    return np.clip(net.predict(features(frame, np.asarray(lines), g)), 0, 1)


def pivots(v, t, n, d, g, frame, net):
    """Let each end find its own offset while keeping the two flanks connected."""
    eligible = (d * g >= 1.6) & (np.roll(d, 1) * g > 0.75) & (np.roll(d, -1) * g > 0.75)
    prev = np.roll(t, 1, axis=0)
    nxt = np.roll(t, -1, axis=0)
    dot_a = np.sum(prev * n, 1)
    dot_b = np.sum(nxt * n, 1)
    ids = np.where(eligible & (abs(dot_a) > 0.68) & (abs(dot_b) > 0.68))[0]
    if not len(ids):
        return
    # Endpoints move on each return. Offset is in metres perpendicular to the old side.
    start = v[ids, None, :] + (prev[ids] / dot_a[ids, None])[:, None] * GRID[None, :, 0, None] / g
    end = (
        v[(ids + 1) % len(v), None, :]
        + (nxt[ids] / dot_b[ids, None])[:, None] * GRID[None, :, 1, None] / g
    )
    lines = np.stack((start, end), axis=2)
    span = d[ids, None] * g
    valid = (abs(GRID[:, 0] - GRID[:, 1]) <= np.minimum(0.30 * span, 2.1)) & (
        np.max(abs(GRID), 1) > 0.12
    )
    valid &= d[ids - 1, None] * g + GRID[:, 0] / dot_a[ids, None] > 0.48
    valid &= d[(ids + 1) % len(v), None] * g - GRID[:, 1] / dot_b[ids, None] > 0.48
    distance = abs(GRID).mean(1)
    rating = np.full(valid.shape, -np.inf)
    if valid.any():
        rating[valid] = scores(frame, lines[valid], g, net)
    rating -= 0.025 * distance + 0.022 * abs(GRID[:, 0] - GRID[:, 1])
    for j, i in enumerate(ids):
        used = []
        for z in np.argsort(-rating[j]):
            if not valid[j, z]:
                break
            if any(np.max(abs(GRID[z] - GRID[k])) < 0.38 for k in used):
                continue
            yield "pivot", (i - 1) % len(v), 2, lines[j, z]
            used.append(z)
            if len(used) == 3:
                break


def adjacent(v, t, d, frame, net, g, drafts):
    """Compare bearings found by the whole eave to those of both returns.
    Slide along the proposed eave, not along a fixed and possibly incorrect return.
    """
    if not drafts:
        return
    base = np.array([i for _, i, _, _ in drafts])
    cand = np.stack([pts for _, _, _, pts in drafts])
    i = base % len(v)
    j = (base + 3) % len(v)
    length = magnitude(cand[:, 1] - cand[:, 0])
    tangent = (cand[:, 1] - cand[:, 0]) / length.clip(0.01)[:, None]
    # Locate each endpoint on its incoming return, keeping the centre span straight.
    steps = np.array([-1.18, -0.8, -0.52, -0.26, 0.0, 0.26, 0.52, 0.8, 1.18])
    end = []
    for pos, anchor in [(0, i), (1, j)]:
        shifted = cand[:, pos, None] + tangent[:, None] * steps[None, :, None] / g
        fixed = np.broadcast_to(v[anchor, None, :], shifted.shape)
        cut = np.stack((fixed, shifted) if not pos else (shifted, fixed), axis=2)
        observed = scores(frame, cut.reshape(-1, 2, 2), g, net).reshape(len(i), -1)
        unit = cut[:, :, 1] - cut[:, :, 0]
        norm = magnitude(unit)
        angle = abs(np.sum(tangent[:, None] * unit, axis=-1)) / norm.clip(0.01)
        observed -= 0.45 * angle + 0.065 * abs(steps)[None, :]
        observed[(norm * g < 1.0) | (angle > 0.38)] = -2
        end.append(shifted[np.arange(len(i)), observed.argmax(1)])
    for ix in range(len(i)):
        x = np.stack([e[ix] for e in end])
        if np.max(magnitude(x - cand[ix])) * g > 0.12 and (x[1] - x[0]) @ tangent[ix] * g > 1.0:
            yield "joint", int(i[ix]), 2, x


def step(v, t, n, d, g, frame, net):
    """One corner of a long edge may be missing an entire rectangular return."""
    ids = np.where((d * g > 4.0) & (np.abs((t * np.roll(t, -1, 0)).sum(1)) < 0.24))[0]
    if not len(ids):
        return
    split = np.array([0.22, 0.36, 0.5, 0.64, 0.78])
    dist = np.array([-1.92, -1.32, -0.90, -0.54, 0.54, 0.90, 1.32, 1.92])
    i, u, z = np.stack(np.meshgrid(ids, split, dist, indexing="ij"), -1).reshape(-1, 3).T
    i = i.astype(int)
    a = v[i]
    b = v[(i + 1) % len(v)]
    mid = a + (b - a) * u[:, None]
    move = z[:, None] * n[i] / g
    candidates = np.stack([a, mid, mid + move, b + move], axis=1)
    segments = np.stack((candidates[:, :-1], candidates[:, 1:]), axis=2)
    rating = scores(frame, segments.reshape(-1, 2, 2), g, net).reshape(len(i), 3)
    merit = (rating * np.array([0.34, 0.22, 0.44])).sum(1)
    for k in ids:
        choices = np.flatnonzero(i == k)
        for j in choices[np.argsort(-merit[choices])[:2]]:
            yield "step", int(k), 1, candidates[j, 1:]


def paths(v, t, d, g):
    """Rebuild diagonals, bevels and small steps using the flanking runs."""
    m = len(v)
    phase = np.arctan2(t[:, 1], t[:, 0]) * 4
    angle = np.arctan2(d @ np.sin(phase), d @ np.cos(phase)) / 4
    main = np.array([np.cos(angle), np.sin(angle)])
    for i in range(m):
        u = t[i - 1]
        for count in range(min(7, m - 2)):
            k = (i + count + 1) % m
            a, b = v[i], v[k]
            delta = b - a
            length = np.hypot(*delta)
            if not 0.75 < length * g < 20:
                continue
            w = t[k]
            if count:
                chain = v[(np.arange(1, count + 1) + i) % m] - a
                normal = np.array([delta[1], -delta[0]]) / length
                if np.max(abs(chain @ normal)) * g < 0.11:
                    continue
                if np.max(abs(chain @ normal)) * g < 2.45:
                    yield "straight", i, count, []
            det = cross(u, w)
            if abs(det) > 0.78:
                s = cross(delta, w) / det
                r = cross(u, delta) / det
                if min(s, r) * g > 0.18 and min(s, r) * g < 3.3:
                    yield "meet", i, count, [a + s * u]
            # Where one or both adjacent directions are unreliable, consider the
            # orthogonal projection onto the independently measured building axes.
            for axis in (u, main):
                z = axis @ delta
                other = delta - axis * z
                if min(abs(z), np.hypot(*other)) * g < 0.34:
                    continue
                for point in (a + axis * z, b - axis * z):
                    if count == 0 and min(np.hypot(*(point - a)), np.hypot(*(point - b))) * g > 3.5:
                        continue
                    av = point - a
                    bv = b - point
                    if av @ u < -0.45 * np.hypot(*av) or bv @ w < -0.45 * np.hypot(*bv):
                        continue
                    yield "return", i, count, [point]


def stats(v, values, axis, lo, hi, g):
    delta = np.diff(v, axis=0)
    length = magnitude(delta)
    t = delta / length[:, None]
    q = np.vstack([lo, t, hi])
    # Cost of a shallow bend and of an unsupported turn mid-eave.
    cosine = (q[:-1] * q[1:]).sum(1)
    bend = abs(cosine) * np.sqrt(np.maximum(0, 1 - cosine * cosine))
    h = t @ axis
    off = abs(h) * np.sqrt(np.maximum(0, 1 - h * h))
    return np.array(
        [
            length.sum() * g,
            np.min(length) * g,
            np.max(length) * g,
            values @ length / length.sum(),
            values.min(),
            values.max(),
            min(values[0], values[-1]),
            max(values[0], values[-1]),
            off @ length / length.sum(),
            off.max(),
            bend.sum(),
            bend.max(),
            np.sum(cosine > 0.968),
            np.sum(abs(cosine) < 0.17),
            np.sum(np.diff(np.sign(cosine)) != 0),
            len(t),
        ]
    )


def generate(p, frame, g, net):
    v, t, n, d = spans(p)
    m = len(v)
    if not p.is_valid or m < 4 or m > 70 or min(d) < 1e-6:
        return []
    h, w = frame.shape[:2]
    pool = list(pivots(v, t, n, d, g, frame, net))
    pool.extend(list(adjacent(v, t, d, frame, net, g, pool)))
    pool.extend(step(v, t, n, d, g, frame, net))
    pool.extend(paths(v, t, d, g))
    originals = np.stack((v, np.roll(v, -1, axis=0)), axis=1)
    lines = [originals]
    offsets = m
    proposals = []
    seen = set()
    for kind, i, count, pts in pool:
        seq = np.roll(v, -i, axis=0)
        old = seq[: count + 2]
        new = np.vstack([seq[0], *pts, seq[count + 1]])
        if len(new) == len(old) and np.max(magnitude(new - old)) * g < 0.16:
            continue
        if np.min(magnitude(np.diff(new, axis=0))) * g < 0.22:
            continue
        token = (i, count, np.rint(new.ravel() * 4).tobytes())
        if token in seen:
            continue
        seen.add(token)
        if np.any(new < 1) or np.any(new > [w - 2, h - 2]):
            continue

        # Local chain only. Compare each vertex to the actual finite opposite runs.
        def extent(a, b):
            u = np.diff(b, axis=0)
            r = a[:, None] - b[None, :-1]
            pos = np.clip((r * u).sum(-1) / (u * u).sum(-1).clip(1e-9), 0, 1)
            return magnitude(r - pos[:, :, None] * u).min(1).max() * g

        err = max(extent(old, new), extent(new, old))
        if err < 0.17 or err > 2.55:
            continue
        q = Polygon(np.vstack((new, seq[count + 2 :])), p.interiors)
        if not q.is_valid or q.is_empty or abs(q.area - p.area) > 0.24 * p.area:
            continue
        seg = np.stack((new[:-1], new[1:]), axis=1)
        lines.append(seg)
        proposals.append((kind, q, i, count, old, new, offsets, err))
        offsets += len(seg)
    if not proposals:
        return []
    c = scores(frame, np.concatenate(lines), g, net)
    axis = t[d.argmax()]
    fixed = c[:m]
    output = []
    for kind, q, i, count, old, new, start, err in proposals:
        ids = np.arange(i, i + count + 1) % m
        k = (i + count + 1) % m
        a = stats(old, fixed[ids], axis, t[i - 1], t[k], g)
        b = stats(new, c[start : start + len(new) - 1], axis, t[i - 1], t[k], g)
        delta = (q.area - p.area) * g * g
        contour = np.delete(fixed, ids)
        vals = dict(
            distance=err,
            change=delta,
            proportion=delta / (p.area * g * g),
            turn=abs(cross(t[i - 1], t[k])),
            pins=min(d[i - 1], d[k]) * g,
            pinSupport=min(fixed[i - 1], fixed[k]),
            remainder=contour.mean(),
            clear=np.mean(contour > 0.45),
            ring=m,
            agreement=abs((new[-1] - new[0]) @ axis) * g,
            delta=len(new) - len(old),
            isPivot=float(kind in ("pivot", "joint")),
            isMeet=float(kind == "meet"),
        )
        for label, arr in (("old", a), ("new", b), ("gain", b - a)):
            vals.update({label + str(j): float(val) for j, val in enumerate(arr)})
        output.append(Proposal(kind, q, {k: float(v) for k, v in vals.items()}))
    return output
