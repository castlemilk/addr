"""Local contour repair. No IDs, survey target, geographic coordinates or human edits."""

from dataclasses import dataclass

import numpy as np
from shapely import Polygon

from .roof_eave_routing import valid_photo
from .roof_level_support import mag, sample
from .roof_missing_wings import unit


@dataclass
class Edit:
    kind: str
    old: np.ndarray
    new: np.ndarray
    shape: Polygon
    added: float
    cut: float
    size: float
    gain: float


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def corner(a, u, b, v):
    d = cross(u, v)
    if abs(d) < 0.25:
        return None
    return a + u * (cross(b - a, v) / d)


def strengths(rgb, xy, u, v, g):
    # Uniform probes across the short run and through both end gutters.
    n = min(47, max(12, round(mag(xy[1] - xy[0]))))
    at = xy[0] + (xy[1] - xy[0]) * np.linspace(0.07, 0.93, n)[:, None]
    shift = np.arange(-round(3.4 / g), round(3.4 / g) + 1)
    vals = sample(rgb, at[None] + shift[:, None, None] * v)
    diff = vals[4:] - vals[:-4]
    jump = np.minimum(mag(diff), 0.45) + 2 * np.minimum(
        mag(diff - diff.mean(2, keepdims=True)), 0.08
    )
    return shift[2:-2], jump.mean(1)


def edits(p, rgb, g):
    if (
        not valid_photo(rgb, g)
        or not isinstance(p, Polygon)
        or p.is_empty
        or not p.is_valid
        or p.interiors
    ):
        return []
    xy = np.asarray(p.exterior.coords[:-1])
    if (
        len(xy) < 4
        or len(xy) > 40
        or np.min(xy) < 1
        or (xy >= np.array(rgb.shape[1::-1]) - 1).any()
    ):
        return []
    if not p.exterior.is_ccw:
        xy = xy[::-1]
    n = len(xy)
    xy2 = np.vstack([xy, xy, xy[:2]])
    dims = np.asarray(rgb.shape[1::-1])
    store = []
    seen = set()

    def add(i, count, new, kind, gain=0.0):
        raw = xy2[i : i + count + 1]
        if np.min(new) < 0.9 / g or np.any(new >= dims - 0.9 / g):
            return
        if (mag(np.diff(new, axis=0)) * g < 0.24).any():
            return
        points = np.vstack((new, xy2[i + count + 1 : i + n]))
        if len(points) < 4:
            return
        q = Polygon(points)
        if not q.is_valid or not q.exterior.is_ccw:
            return
        area = (q.area - p.area) * g * g
        if abs(area) < 0.55 or abs(area) > min(38.0, 0.40 * g * g * p.area):
            return
        delta = q.symmetric_difference(p)
        size = delta.area * g * g
        if size > 40.0 or abs(area) < 0.80 * size:
            return
        key = tuple(np.rint(np.array(delta.bounds) * 3))
        if key in seen:
            return
        seen.add(key)
        store.append(
            Edit(kind, raw, new, q, (area + size) * 0.5, (size - area) * 0.5, size, gain)
        )

    for i in range(n):
        # Continue two independent eaves across one or more short turns.
        for count in range(3, min(n - 1, 9)):
            run = xy2[i : i + count + 1]
            a, b = run[0], run[-1]
            u = unit(run[1] - a)
            v = unit(b - run[-2])
            if min(mag(run[1] - a), mag(b - run[-2])) * g < 0.75 or abs(u @ v) > 0.43:
                continue
            q = corner(a, u, b, v)
            if q is None or (q - a) @ u * g < 0.7 or (b - q) @ v * g < 0.7:
                continue
            if min((q - run[1]) @ u, (run[-2] - q) @ v) * g < -0.25:
                continue
            if mag(run[1:-1] - q).max() * g > 7.5:
                continue
            add(i, count, np.array([a, q, b]), "corner")

        # Move a return along both of its actual sides. Re-intersect it
        # with each side, so an angled or tapering bay keeps its geometry.
        a, b, c, d = xy2[i : i + 4]
        u = unit(c - b)
        width = mag(c - b) * g
        if not 1.12 <= width <= 14:
            continue
        left, right = unit(b - a), unit(d - c)
        if max(abs(u @ left), abs(u @ right)) > 0.43:
            continue
        v = np.array([u[1], -u[0]])
        shift, z = strengths(rgb, [b, c], u, v, g)
        base = np.max(z[abs(shift) * g <= 0.24])
        ix = np.flatnonzero(
            (z >= np.roll(z, 1))
            & (z >= np.roll(z, -1))
            & (abs(shift) * g >= 0.42)
            & (z > 0.085)
            & (z >= base * 0.75)
        )
        chosen = []
        for j in ix[np.argsort(-z[ix], kind="stable")]:
            s = shift[j]
            if any(abs(s - t) * g < 0.55 for t in chosen):
                continue
            x = corner(b + s * v, u, b, left)
            y = corner(c + s * v, u, c, right)
            if (
                x is None
                or y is None
                or min((x - a) @ left, (d - y) @ right, (y - x) @ u) * g < 0.24
            ):
                continue
            if not (0.62 < mag(y - x) * g / width < 1.6):
                continue
            # Endpoints of the moved line are the only changed vertices.
            add(i, 3, np.array([a, x, y, d]), "return", float(z[j] - base))
            chosen.append(s)
            if len(chosen) >= 3:
                break
    return store


def path_samples(path):
    # Ignore the long, common part of each flanking eave for endpoint support.
    step = np.diff(path, axis=0)
    lengths = mag(step)
    cumulative = np.cumsum(lengths)
    positions = (np.arange(32) + 0.5) / 32 * cumulative[-1]
    ix = np.searchsorted(cumulative, positions)
    u = unit(step)[ix]
    along = path[ix + 1] + u * (positions - cumulative[ix])[:, None]
    return along, u[:, ::-1] * [1, -1]


def probes(rgb, paths, g):
    centres, v = map(np.array, zip(*(path_samples(x) for x in paths), strict=True))
    # Negative offsets look towards the interior in the oriented image frame.
    offset = np.array([-0.8, -0.5, -0.32, -0.19, -0.08, 0.0, 0.08, 0.19, 0.32, 0.5, 0.8]) / g
    z = sample(rgb, centres[:, :, None, :] + offset[:, None] * v[:, :, None, :])
    inside = z[:, :, :5]
    outside = z[:, :, 6:][:, :, ::-1]
    diff = inside - outside
    jump = mag(diff)
    hue = mag(diff - diff.mean(3, keepdims=True))
    slope = mag(z[:, :, 2:] - z[:, :, :-2])
    peak = slope[:, :, 3:6].max(2)
    a = inside[:, :, :3].mean(2)
    b = outside[:, :, :3].mean(2)
    dark = z.mean(3)
    gap = np.minimum(a.mean(2), b.mean(2)) - dark[:, :, 3:8].min(2)

    def grass(c):
        return c[:, :, 1] - np.maximum(c[:, :, 0], c[:, :, 2]) > 0.02

    signals = [
        jump[:, :, 3],
        jump[:, :, :3].mean(2),
        hue.mean(2),
        peak,
        slope.max(2) - peak,
        gap,
        grass(a),
        grass(b),
        a.mean(2),
        b.mean(2),
        mag(inside[:, :, 0] - inside[:, :, 3]),
        mag(outside[:, :, 0] - outside[:, :, 3]),
    ]
    f = np.stack(signals, axis=2).astype("f4")
    features = np.column_stack(
        (
            f.mean(1),
            f.std(1),
            f[:, :8].mean(1),
            f[:, 8:24].mean(1),
            f[:, 24:].mean(1),
            (peak > 0.115).mean(1),
            (gap > 0.11).mean(1),
        )
    )
    return features


def encode(rgb, g, options):
    if not options:
        return np.empty((0, 0))
    lines = []
    for v in options:
        if v.kind == "return":
            lines.extend([v.old[1:3], v.new[1:3]])
        else:
            # Discard the unmodified limbs. Only compare the two new
            # half-edges with the run that would be removed.
            lines.extend([v.old[1:-1], np.array([v.old[1], v.new[1], v.old[-2]])])
    z = probes(rgb, lines, g)
    b, a = z[::2], z[1::2]
    return np.column_stack(
        [b, a, a - b, [v.kind == "return" for v in options], [v.cut > v.added for v in options]]
    ).astype("f4")


def tests(x, score):
    # Each half of the descriptor has 12 measurements aggregated over the
    # entire edge, its spread and the start, middle and end, plus 2 ratios.
    before, after = x[:, :62], x[:, 62:124]
    strength = after[:, 3] - before[:, 3]
    fraction = after[:, 60] - before[:, 60]
    weakest = after[:, [27, 39, 51]].min(1)
    move = x[:, -2] > 0.5
    shape = (strength > 0.25) & (fraction > 0.40) & (weakest > 0.30)
    agreement = np.where(
        move, shape & (strength > 0.40) & (fraction > 0.45) & (weakest > 0.50), shape
    )
    return agreement & (score > np.where(move, 0.50, 0.75)), agreement, strength


def choose(x, head):
    from scipy.special import expit

    from .roof_interior_valleys import logits

    score = expit(logits(x, head))
    accepted, evidence, strength = tests(x, score)
    i = int(score.argmax())
    simple = int(strength.argmax())
    picks = {}
    if evidence[simple]:
        picks["edges"] = simple
    if score[i] > 0.75:
        picks["rank"] = i
    if accepted[i]:
        picks["joint"] = i
    return picks, i, score


def contact(p, q, g, near):
    """Check *added area* against nearby buildings, before emitting the outline.

    A mapped side already shared by both outlines can continue. An independent
    parallel eave may stop just short. Do not accept a new point contact or
    consume any part of the other footprint.
    """
    if near is None or not np.isfinite(g) or g <= 0:
        return None, "no context"
    if any(
        not isinstance(r, Polygon) or r.is_empty or not r.is_valid or r.interiors for r in [p, q]
    ):
        return None, "geometry"
    if any(
        getattr(r, "geom_type", None) not in ("Polygon", "MultiPolygon")
        or r.is_empty
        or not r.is_valid
        for r in near
    ):
        return None, "bad map"
    patch = q.difference(p)
    if patch.is_empty:
        return q, "inward"
    peers = [b for b in near if patch.distance(b) * g < 0.25]
    if not peers:
        return q, "clear"
    from shapely import union_all

    mask = union_all(peers)
    overlap = patch.intersection(mask).area * g * g
    if overlap > 0.01:
        return None, "crossing"
    for peer in peers:
        # Resolve walls at one source pixel. Existing overlap is never
        # permission to grow into that building.
        strip = peer.boundary.buffer(max(0.10, g) / g)
        shared = p.boundary.intersection(strip).length * g
        end = patch.boundary.intersection(strip).length * g
        if shared < 1.0 or p.distance(peer) * g > 0.10:
            if end < 1.0 or patch.distance(peer) * g < 0.02:
                return None, "unverified contact"
    if overlap > 1e-9:
        # Only numerical slivers may be trimmed. Preserve all original
        # boundaries on the target and never transfer a shared polygon.
        fixed = q.difference(mask.difference(p))
        if (
            not isinstance(fixed, Polygon)
            or not fixed.is_valid
            or fixed.interiors
            or fixed.is_empty
        ):
            return None, "split"
        if (
            fixed.hausdorff_distance(q) * g > 0.10
            or fixed.difference(p).intersection(mask).area * g * g > 1e-8
        ):
            return None, "unstable trim"
        q = fixed
    return q, "nearby"


def recover(p, rgb, g, near, head, protected=False):
    if protected or near is None:
        return {}, dict(reason="protected" if protected else "no context", count=0), []
    proposals = edits(p, rgb, g)
    if not proposals:
        return {}, dict(reason="no shape", count=0), []
    features = encode(rgb, g, proposals)
    picks, i, rank = choose(features, head)
    accepted = {}
    trace = dict(
        reason="weak evidence",
        count=len(proposals),
        kind=proposals[i].kind,
        score=round(float(rank[i]), 7),
        runner=round(float(np.sort(rank)[-2]), 7) if len(rank) > 1 else None,
        support=np.round(features[i, [3, 65, 60, 122, 89, 101, 113]].astype(float), 5).tolist(),
        best=i,
    )
    for name, index in picks.items():
        q, status = contact(p, proposals[index].shape, g, near)
        if name == "joint":
            trace["reason"] = status
        if q is not None:
            accepted[name] = q
    return accepted, trace, proposals
