"""Compare a polygon with untouched RGB independently of overlap with any reference.

Coordinates are pixel centres. Positive y points down. All distances reported in metres.
An alignment suggestion is a review overlay only. Never move the scoring reference.
"""

from __future__ import annotations

import numpy as np
from shapely import Polygon
from shapely.geometry.polygon import orient

from .roof_oblique_eaves import samples

WINDOW = 2.5
STEP = 0.10
DISPLACEMENT = 0.45
PROBES = np.arange(-30, 31) * STEP


def outline(p, g):
    # Ignore redundant points on the same straight eave. Keep genuine returns.
    q = orient(p.simplify(0.075 / g), 1)
    xy = np.asarray(q.exterior.coords)
    span = np.diff(xy, axis=0)
    length = np.linalg.norm(span, axis=1)
    normal = span[:, ::-1] * [1, -1] / length[:, None].clip(0.001)
    return xy, normal, length * g


def scan(rgb, g, xy, normals, lengths, origin):
    """Measure colour discontinuity and continuity along each edge at many offsets."""
    rim = []
    edge = []
    fractions = []
    for i, length in enumerate(lengths):
        n = max(6, min(96, int(np.ceil(length / 0.24))))
        t = np.linspace(0.1, 0.9, n)
        rim.append(xy[i] + (xy[i + 1] - xy[i]) * t[:, None])
        edge.extend([i] * n)
        fractions.append(t)
    edge = np.asarray(edge)
    pos = np.vstack(rim) + origin / g
    n = normals[edge]
    step = max(0.10, g)
    # Sample perpendicular to each edge. A narrow bright gutter or a single
    # shadow should not dominate a vote from an entire wall.
    rays = pos[:, None, :] + (n / g)[:, None, :] * (np.arange(-34, 35) * STEP)[None, :, None]
    pixel = samples(rgb, rays).astype("f4")
    delta = min(2, max(1, round(step / STEP)))

    def band(k):
        return pixel[:, 4 + k : 65 + k]

    near = band(delta) - band(-delta)
    wide = band(2 * delta) - band(-2 * delta)
    scale = np.linalg.norm(near, axis=-1)
    score = (np.minimum(scale, 95) + np.minimum(np.linalg.norm(wide, axis=-1), 105) * 0.6) / 1.6
    score *= np.where(np.sum(near * wide, axis=-1) > 0, 1, 0.48)
    # Discount obvious foliage at the boundary without dropping the roof behind it.
    green = pixel[:, :, 1] - pixel[:, :, [0, 2]].max(axis=2)
    score *= np.where(green[:, 4:65] > 12, 0.45, 1)
    bound = np.array(rgb.shape[1::-1]) - 1
    valid = np.minimum(rays, bound - rays).min(axis=-1) >= 0
    score *= valid[:, 4 - 2 * delta : 65 - 2 * delta] & valid[:, 4 + 2 * delta : 65 + 2 * delta]
    # Average short runs independently to detect a side that disagrees along its length.
    cuts = np.cumsum([len(t) for t in fractions])[:-1]
    parts = np.split(score, cuts, axis=0)
    ans = []
    for points in parts:
        blocks = np.array_split(points, 4, axis=0)
        ans.append([np.mean(np.clip((block - 10) / 54, 0, 1), axis=0) for block in blocks])
    return np.asarray(ans)


def search(profiles, normals, lengths):
    # A common translation projects to a signed normal offset on *every* side.
    x = np.arange(-25, 26) * STEP
    shifts = np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2)
    dist = np.linalg.norm(shifts, axis=1)
    shifts = shifts[dist <= WINDOW + 0.001]
    dist = np.linalg.norm(shifts, axis=1)
    offsets = normals @ shifts.T
    k = offsets / STEP + 30
    left = k.astype(int)
    t = k - left
    weight = np.minimum(lengths, 8) * (lengths >= 1.35)
    weight = weight / weight.sum()

    def at(v):
        a = np.arange(len(lengths))[:, None]
        return v[a, left] * (1 - t) + v[a, left + 1] * t

    def evaluate(p):
        scores = at(p.mean(1))
        # Encourage more than a single very strong family of parallel stripes.
        return weight @ (scores + 0.34 * np.minimum(scores, 0.36)) - 0.021 * dist

    values = evaluate(profiles)
    i = values.argmax()
    spread = np.linalg.norm(shifts - shifts[i], axis=1)
    margin = values[i] - values[spread > 0.65].max()
    halves = [shifts[evaluate(profiles[:, i::2]).argmax()] for i in range(2)]
    return shifts[i], float(margin), float(np.linalg.norm(halves[0] - halves[1]))


def inspect(profiles, normals, lengths):
    avg = profiles.mean(1)
    local = abs(PROBES) <= 0.2 + 0.001
    here = avg[:, local].max(axis=1)
    near = avg[:, 30] * 0.6 + 0.4 * here
    # A close parallel edge may be a gutter. A ridge several metres inside
    # the roof cannot serve as a local replacement for the eave.
    score = np.where(abs(PROBES) <= 1.8, avg - 0.04 * abs(PROBES), -1)
    peak_index = score.argmax(axis=1)
    off = PROBES[peak_index]
    peak = avg[np.arange(len(lengths)), peak_index]
    blocks = profiles[np.arange(len(lengths)), :, peak_index]
    margin = peak - np.where(abs(PROBES - off[:, None]) > 0.35, score, -1).max(axis=1)
    # Evidence must persist in at least three of four sectors.
    runs = profiles[:, :, local].max(axis=2)
    strong = (near >= 0.255) & ((runs > 0.19).sum(axis=1) >= 3)
    weak = (near < 0.18) | ((runs > 0.13).sum(axis=1) < 2)
    other = (abs(off) >= DISPLACEMENT) & (peak >= 0.34) & (peak - near > 0.16)
    use = lengths >= 1.35
    supported = strong & use
    # Two opposing sides in each of two distinct directions constrain both coordinates.
    pair = (normals @ normals.T < -0.93) & supported[:, None] & supported[None, :]
    axes = normals[pair.any(axis=1)]
    opposed = bool(len(axes) and np.min(abs(axes @ axes.T)) < 0.60)
    weight = np.minimum(lengths, 8) * use
    weight /= weight.sum()
    return dict(
        support=float(near @ weight),
        fraction=float(lengths[strong].sum() / lengths.sum()),
        sides=int(supported.sum()),
        opposed=opposed,
        weak=int((weak & use).sum()),
        conflicts=int((other & use).sum()),
        profile=near,
        ok=strong,
        off=off,
        other=other,
        peak=peak,
        blocks=blocks,
        margin=margin,
    )


def diagnostics(p, rgb, g):
    xy, normals, lengths = outline(p, g)
    raw = scan(rgb, g, xy, normals, lengths, np.zeros(2))
    delta, margin, spread = search(raw, normals, lengths)
    a = inspect(raw, normals, lengths)
    b = inspect(scan(rgb, g, xy, normals, lengths, delta), normals, lengths)
    return xy, normals, lengths, a, b, delta, margin, spread


def _evidence(e):
    return dict(
        sides=e["sides"],
        coverage=round(e["fraction"], 3),
        support=round(e["support"], 3),
        opposing=e["opposed"],
    )


def single_edge(xy, normals, lengths, before, rgb, g):
    """Slide one edge between its two returns, preserving the other supporting lines."""
    if len(lengths) != 4 or min(lengths) < 3 or before["sides"] != 3:
        return None
    i = int(np.argmin(before["ok"]))
    off = before["off"][i]
    if (
        not before["other"][i]
        or abs(off) > 1.50
        or before["peak"][i] < 0.50
        or before["margin"][i] < 0.09
        or min(before["blocks"][i]) < 0.26
    ):
        return None
    trial = xy[:-1].copy()
    for k, other in ((i, i - 1), ((i + 1) % 4, (i + 2) % 4)):
        direction = trial[k] - trial[other]
        norm = direction @ normals[i]
        if abs(norm) < 0.95 * np.linalg.norm(direction):
            return None
        trial[k] += direction * off / (norm * g)
    polygon = Polygon(trial)
    if not polygon.is_valid or not 0.78 < polygon.area / Polygon(xy).area < 1.25:
        return None
    x, n, lens = outline(polygon, g)
    if len(lens) != 4 or (lens < 2.0).any():
        return None
    result = inspect(scan(rgb, g, x, n, lens, np.zeros(2)), n, lens)
    if result["sides"] != 4 or result["support"] < before["support"] + 0.045:
        return None
    return x, result, dict(index=i, normalM=round(float(off), 2))


def assess(rgb, polygon, g):
    """An independent, conservative optical check. Caller must bind the photo to the frame."""

    def unknown(reason):
        return dict(status="unavailable", reason=reason, proposal=None, edges=[])

    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
        or min(rgb.shape[:2]) < 12
    ):
        return unknown("missing RGB")
    if not isinstance(g, (int, float, np.number)) or not np.isfinite(g) or not 0.025 <= g <= 0.30:
        return unknown("missing or unsupported resolution")
    if (
        not isinstance(polygon, Polygon)
        or polygon.is_empty
        or not polygon.is_valid
        or polygon.interiors
        or len(polygon.exterior.coords) > 300
    ):
        return unknown("unsupported outline")
    bounds = np.array(rgb.shape[1::-1]) - 1
    pts = np.asarray(polygon.exterior.coords)

    def inside(points):
        return np.minimum(points, bounds - points).min() * g >= 0.55

    if not inside(pts):
        return unknown("clipped photo")
    if (outline(polygon, g)[2] >= 1.35).sum() < 4:
        return unknown("too few long sides")
    xy, normals, lengths, before, after, delta, margin, spread = diagnostics(polygon, rgb, g)
    dist = np.linalg.norm(delta)
    # Also flag a strong competing parallel run beside a nominally good eave.
    ambiguous = (before["peak"] - before["profile"] > 0.27) & (
        before["blocks"].min(axis=1) > 0.28
    )
    local = (~before["ok"] | ambiguous) & before["other"]
    improved = (after["profile"] - before["profile"] > 0.09) & after["ok"] & (lengths >= 1.35)
    # A bad edge alone cannot move an entire building. The relevant opposing
    # pair must improve together and a second pair must still fit the photo.
    has_pair = bool(((normals @ normals.T < -0.92) & improved[:, None] & improved[None, :]).any())
    gain = after["support"] - before["support"]
    candidate = pts + delta / g
    moving = dist >= DISPLACEMENT and gain >= 0.075
    apply = (
        moving
        and ((~before["ok"]) & (lengths >= 1.35)).sum() >= 2
        and dist < WINDOW - 0.05
        and inside(candidate)
        and has_pair
        and spread <= 0.95
        and margin > 0.018
        and after["opposed"]
        and after["fraction"] >= 0.80
        and after["fraction"] >= before["fraction"]
        and after["weak"] == 0
    )
    fix = None
    # A partially supported competing whole-roof fit is not enough to
    # decide which side to move. Keep it unresolved.
    edge = (
        single_edge(xy, normals, lengths, before, rgb, g)
        if len(pts) == 5 and not moving
        else None
    )
    if edge is not None and inside(edge[0]):
        candidate, after, fix = edge
        apply = True
        status = "edge_fit"
        reason = "one edge supported at both ends"
    elif apply:
        status = "offset"
        reason = "opposite edges agree"
    elif moving:
        status = "review"
        reason = (
            "competing positions" if spread > 0.95 or margin <= 0.018 else "inconsistent sides"
        )
    elif local.any():
        status = "edge"
        reason = "local edge mismatch"
    elif (
        before["opposed"]
        and before["fraction"] >= 0.9
        and before["weak"] == 0
        and before["ok"].all()
    ):
        status = "supported"
        reason = "image edges supported"
    else:
        status = "review"
        reason = "insufficient edge support"
    edges = []
    for i, length in enumerate(lengths):
        edges.append(
            dict(
                start=xy[i].round(2).tolist(),
                end=xy[i + 1].round(2).tolist(),
                length=round(float(length), 2),
                supported=bool(before["ok"][i]),
                mismatch=bool(local[i]),
                after=bool(after["ok"][i] if apply else before["ok"][i]),
            )
        )
    return dict(
        status=status,
        reason=reason,
        shift=delta.round(3).tolist() if status == "offset" else [0, 0],
        correction=fix,
        spread=round(spread, 3),
        margin=round(margin, 4),
        before=_evidence(before),
        after=_evidence(after if apply else before),
        proposal=candidate.round(4).tolist() if apply else None,
        edges=edges,
    )
