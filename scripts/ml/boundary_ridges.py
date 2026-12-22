"""Trace a crease across touching roof outlines from evidence on both sides of their shared edge."""

import json
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point

from . import boundary_crest_relief as relief
from . import ridge_adjoining_roof as previous

base = previous.base
OUT = Path("docs/mooroolbark-residential/vicmap-boundary-ridges")
unit = base.unit
normal = base.geom.normal


@dataclass
class Proposal:
    near: np.ndarray  # Remote end towards the shared edge, in metres.
    far: np.ndarray  # Shared edge towards the remote end, in metres.
    origin: int
    source_slot: int | None
    peer_slot: int | None
    source_end: int | None
    features: np.ndarray


def shared_edges(a, b):
    edges = []
    for p, q in zip(a.edges[:, 0], a.edges[:, 1], strict=True):
        u = unit(q - p)
        n = normal(u)
        length = np.linalg.norm(q - p)
        for x, y in b.edges:
            v = unit(y - x)
            if abs(v @ u) < 0.963:
                continue
            ends = np.sort((np.stack([x, y]) - p) @ u)
            lo = max(0, ends[0])
            hi = min(length, ends[1])
            if hi - lo < 0.9:
                continue
            mid = p + 0.5 * (lo + hi) * u
            dist = abs((mid - x) @ normal(v))
            if dist > 0.23:
                continue
            if b.roof.covers(Point(mid - 0.40 * n)):
                n = -n
            if not (
                a.roof.buffer(0.04).covers(Point(mid - 0.40 * n))
                and b.roof.buffer(0.04).covers(Point(mid + 0.40 * n))
            ):
                continue
            edges.append((p + lo * u, p + hi * u, n.copy()))
    return sorted(edges, key=lambda e: -np.linalg.norm(e[1] - e[0]))


def side_span(frame, at, u):
    reach = float(np.linalg.norm(np.asarray(frame.roof.bounds[2:]) - frame.roof.bounds[:2])) + 1
    ray = LineString([at - 0.38 * u, at + reach * u])
    cut = frame.roof.intersection(ray)
    pieces = []
    for part in getattr(cut, "geoms", (cut,)):
        if part.geom_type != "LineString" or part.is_empty:
            continue
        sta = (np.asarray(part.coords) - at) @ u
        lo, hi = sta.min(), sta.max()
        if lo <= 0.32 and hi >= 1.8:
            pieces.append((lo, hi))
    if not pieces:
        return None
    lo, hi = min(pieces)
    return np.array([at + max(0.0, lo) * u, at + hi * u])


def alignment(path, other):
    """Shared fraction, separation over the shared interval, angular agreement and endpoint gaps."""
    u = unit(path[1] - path[0])
    size = np.linalg.norm(path[1] - path[0])
    p = other if (other[1] - other[0]) @ u >= 0 else other[::-1]
    t = (p - path[0]) @ u
    lo, hi = max(0.0, t[0]), min(size, t[1])
    length = np.linalg.norm(p[1] - p[0])
    cos = abs(unit(p[1] - p[0]) @ u)
    if hi <= lo or cos < 0.85:
        return np.array([0, 5, cos, 10.0, 10.0, 0.0])
    sep = abs((path[0] + np.array([lo, hi])[:, None] * u - p[0]) @ normal(unit(p[1] - p[0])))
    return np.array(
        [
            (hi - lo) / max(0.01, min(size, length)),
            sep.max(),
            cos,
            np.linalg.norm(path[0] - p[0]),
            np.linalg.norm(path[1] - p[1]),
            (hi - lo) / max(0.01, size),
        ]
    )


def nearest(path, strokes):
    default = np.array([0, 5, 0, 10, 10, 0.0])
    best = None
    best_value = -10.0
    for slot, p in strokes.items():
        a = alignment(path, p)
        share, off, cos, _, _, fraction = a
        if cos < 0.955 or off > 1.35 or share < 0.30:
            continue
        value = 0.7 * share + fraction - 1.2 * off + 4 * (cos - 1) - 0.06 * min(4.0, a[3])
        if value > best_value:
            best = (slot, a)
            best_value = value
    return (None, default) if best is None else best


def observations(frame, path):
    """Distinguish sustained differences between two sloping faces from a narrow dark roof step."""
    start, end = path
    v = unit(end - start)
    n = normal(v)
    width = np.array([-2.4, -1.6, -1.0, -0.65, -0.35, -0.16, 0, 0.16, 0.35, 0.65, 1.0, 1.6, 2.4])
    pos = (
        start
        + np.linspace(0.10, 0.90, 19)[:, None, None] * (end - start)
        + width[None, :, None] * n
    )
    lum = np.log(0.08 + frame.at(frame.light, pos))
    colour = frame.colour(pos)
    valid = (frame.at(frame.mask, pos) > 0.48) & (frame.at(frame.crown, pos) < 0.5)
    out = []
    for k in (0, 2, 4, 5):
        left = lum[:, k]
        right = lum[:, -1 - k]
        use = valid[:, k] & valid[:, -1 - k]
        d = left[use] - right[use]
        center = lum[use, 6] - (left[use] + right[use]) * 0.5
        lab = (colour[:, k] - colour[:, -1 - k])[use]
        out.extend(
            [
                use.mean(),
                np.median(d) if len(d) else 0,
                np.median(abs(d)) if len(d) else 0,
                np.std(d) if len(d) else 0,
                np.median(center) if len(d) else 0,
                np.linalg.norm(np.median(lab, axis=0)) if len(d) else 0,
            ]
        )
    med = np.median(lum, axis=0)
    outer = np.linspace(med[1], med[-2], len(width) - 2)
    residual = med[1:-1] - outer
    out.extend(
        [
            np.max(residual),
            np.min(residual),
            width[1:-1][np.argmin(residual)],
            np.median(abs(np.diff(lum, axis=1))),
            np.median(np.std(lum[:, [1, 2, 3]], axis=1)),
            np.median(np.std(lum[:, [-2, -3, -4]], axis=1)),
            np.mean(np.max(lum[:, 3:10], axis=1) - lum[:, 6]),
            np.quantile(np.ptp(lum, axis=0), 0.55),
        ]
    )
    return np.asarray(out)


def stop_profile(frame, points, u):
    """Sample roof texture before and after a potential stop and along the two outgoing hip directions."""
    n = normal(u)
    offsets = np.array([-0.82, -0.40, 0, 0.40, 0.82])
    at = (
        points[:, None, None]
        + np.array([-0.90, -0.45, -0.16, 0.16, 0.45, 0.90])[None, :, None, None] * u
        + offsets[None, None, :, None] * n
    )
    lum = np.log(0.08 + frame.at(frame.light, at))
    on = frame.at(frame.mask, at)
    line = lum[:, :, 2] - (lum[:, :, 1] + lum[:, :, 3]) * 0.5
    diff = lum[:, :, 0] - lum[:, :, -1]
    a = lum[:, :3].mean((1, 2))
    b = lum[:, 3:].mean((1, 2))
    sides = []
    for sign in (-1, 1):
        d = unit(u + sign * 0.92 * n)
        across = normal(d)
        qs = points[:, None] + np.array([0.35, 0.65, 1.05, 1.55])[None, :, None] * d
        delta = frame.at(frame.light, qs + 0.25 * across) - frame.at(
            frame.light, qs - 0.25 * across
        )
        sides.append(abs(np.median(delta, axis=1)))
    return np.column_stack(
        [
            a - b,
            abs(a - b),
            line[:, :3].mean(1),
            line[:, 3:].mean(1),
            abs(diff[:, :3].mean(1)),
            abs(diff[:, 3:].mean(1)),
            on[:, :3].mean((1, 2)),
            on[:, 3:].mean((1, 2)),
            *sides,
            np.minimum(*sides),
            np.maximum(*sides),
        ]
    )


def internal_stops(frame, path, strokes):
    a, b = path
    u = unit(b - a)
    n = normal(u)
    length = np.linalg.norm(b - a)
    if length < 3.5:
        return []
    grid = np.arange(2.0, length - 0.6, 0.24)
    if not len(grid):
        return []
    feats = stop_profile(frame, a + grid[:, None] * u, u)
    evidence = (
        feats[:, 1]
        + 0.85 * np.maximum(0, feats[:, 4] - feats[:, 5])
        + 1.65 * feats[:, 10]
        + 0.40 * abs(feats[:, 2] - feats[:, 3])
    )
    options = []

    def put(t):
        if 1.8 < t < length - 0.55 and all(abs(x - t) > 0.53 for x in options):
            options.append(float(t))

    for q in strokes.values():
        v = q[1] - q[0]
        side = v @ n
        if abs(side) < 0.3 * np.linalg.norm(v):
            continue
        k = (a - q[0]) @ n / side
        if -0.12 < k < 1.12:
            put((q[0] + k * v - a) @ u)
    # A transverse wall or a hip fan can be entirely internal to the stored polygon.
    for j in np.argsort(-evidence, kind="stable"):
        if len(options) >= 4 or evidence[j] < 0.11:
            break
        put(grid[j])
    s = previous.wall_section(frame, b, u)
    if s[1] < 0.33:
        put(length - 0.5 * s[3])
    return [a + t * u for t in options[:6]]


def proposals(image, shell, g, lines, item, baseline=()):
    outline = previous.footprint(item["eave"])
    if (
        outline is None
        or shell.distance(outline) * g > 0.15
        or shell.intersection(outline).area * g * g > 0.8
    ):
        return []
    near = base.core.parent.Frame(image, shell, g)
    far = base.core.parent.Frame(image, outline, g)
    src = base.paths(lines, g)
    peer = base.paths(item.get("independentRidges", []), g)
    edges = shared_edges(near, far)
    packed = {}
    photometry = {}

    def add(s, t, kind):
        if min(np.linalg.norm(s[1] - s[0]), np.linalg.norm(t[1] - t[0])) < 1.75:
            return
        key = tuple(np.rint(np.r_[s.ravel(), t.ravel()] / 0.09).astype(int))
        if key in packed:
            return
        si, support = nearest(s, src)
        pi, other = nearest(t, peer)
        side = None if si is None else int(np.linalg.norm(src[si] - s[-1], axis=1).argmin())
        u = unit(t[1] - t[0])
        v = unit(s[1] - s[0])
        # Evidence of both faces over the full source and destination, along with
        # whether each independent detector places a finite ridge on that axis.
        optics = []
        for frame, p in ((near, s), (far, t)):
            k = (id(frame), *np.rint(p.ravel() / 0.07).astype(int))
            if k not in photometry:
                direction = unit(p[1] - p[0])
                # Both the remote source end and the remote destination end need their own stop evidence.
                remote, ray = (p[0], -direction) if frame is near else (p[1], direction)
                photometry[k] = np.r_[
                    observations(frame, p),
                    previous.cap_alignment(frame, p),
                    stop_profile(frame, remote[None], ray)[0],
                ]
            optics.append(photometry[k])
        a, b = optics
        walls = np.stack(
            [
                previous.wall_section(f, p, u)
                for f, p in ((near, s[0]), (near, s[1]), (far, t[0]), (far, t[1]))
            ]
        )
        x = np.r_[
            kind,
            np.linalg.norm(s[1] - s[0]),
            np.linalg.norm(t[1] - t[0]),
            u @ v,
            np.linalg.norm(t[0] - s[1]),
            near.roof.area,
            far.roof.area,
            len(near.edges),
            len(far.edges),
            support,
            other,
            lines[si].get("score", 0.5) if si is not None else 0,
            item["independentRidges"][pi].get("score", 0.5) if pi is not None else 0,
            walls.ravel(),
            walls[1] - walls[2],
            a,
            b,
            np.abs(a[:24] - b[:24]),
        ]
        packed[key] = Proposal(s, t, kind, si, pi, side, x)

    for line in baseline:
        slot = line.get("incomingSlot")
        if slot not in src:
            continue
        s = src[slot] if line["incomingEnd"] == 1 else src[slot][::-1]
        t = np.asarray(line["points"]) * g
        add(s, t, 0)
    for low, high, n in edges[:5]:
        edge = high - low
        length = np.linalg.norm(edge)
        v = unit(edge)
        mid = (low + high) * 0.5
        oriented = []
        for arm, paths_ in enumerate((src, peer), 1):
            for p in paths_.values():
                u = unit(p[1] - p[0])
                u = u if u @ n > 0 else -u
                if u @ n < 0.40:
                    continue
                cross = p[0] + ((mid - p[0]) @ n) / (u @ n) * u
                sta = (cross - low) @ v
                if not 0.18 < sta < length - 0.18:
                    continue
                if np.linalg.norm(p - cross, axis=1).min() > min(
                    6.0, 0.72 * np.linalg.norm(p[1] - p[0]) + 1.0
                ):
                    continue
                oriented.append((cross, u, arm, p))
        axes = [(c, u, k) for c, u, k, _ in oriented]
        for c, u, k, p in oriented:
            if k != 1:
                continue
            for d, w, h, q in oriented:
                if h != 2 or abs((d - c) @ v) > 1.5 or u @ w < 0.965:
                    continue
                a = p[np.argmin(p @ u)]
                z = q[np.argmax(q @ w)]
                direction = unit(z - a)
                cross = a + ((mid - a) @ n) / max(0.30, direction @ n) * direction
                axes.append((cross, direction, 3))
        # Geometry proposes a central gable crest even when neither detector
        # reached the shared wall. Optical evidence determines whether to draw it.
        axes.extend(
            (mid + offset * v, n, 4) for offset in (-0.48, 0.0, 0.48) if abs(offset) < length * 0.23
        )
        for f in (near, far):
            for edge0, axis0 in zip(f.edges, f.axes, strict=True):
                m = edge0.mean(0)
                mv = m - mid
                if (
                    abs(mv @ n) < 2.0
                    or abs(mv @ v) > min(2.2, length * 0.24)
                    or abs(axis0 @ n) > 0.36
                ):
                    continue
                direction = unit(mv)
                direction = direction if direction @ n > 0 else -direction
                axes.append((mid, direction, 5))
        used = set()
        for c, u, kind in axes:
            stamp = tuple(np.rint(np.r_[c / 0.12, u / 0.025]).astype(int))
            if stamp in used:
                continue
            used.add(stamp)
            s = side_span(near, c, -u)
            t = side_span(far, c, u)
            if s is None or t is None:
                continue
            s = s[::-1]
            add(s, t, kind)
            candidates = [(s, t)]
            for arm, (path, strokes) in enumerate(((s, src), (t, peer))):
                slot, ev = nearest(path, strokes)
                if slot is None or ev[1] > 0.78 or ev[2] < 0.986:
                    continue
                p = strokes[slot]
                p = p if (p[1] - p[0]) @ u > 0 else p[::-1]
                remote_id = 0 if arm == 0 else 1
                remote = p[remote_id]
                du = (remote - c) @ u
                distal = np.linalg.norm(remote - path[remote_id])
                if abs(du) < 1.9 or not 0.40 < distal < min(
                    7.0, np.linalg.norm(path[1] - path[0]) * 0.7
                ):
                    continue
                owned = near if arm == 0 else far
                # Reconstruct the finite seam-to-junction portion only inside its roof.
                alt = np.stack([remote, path[1]]) if arm == 0 else np.stack([path[0], remote])
                if not owned.roof.buffer(0.09).covers(LineString(alt)):
                    continue
                candidates += [(alt, y) if arm == 0 else (x, alt) for x, y in candidates]
            for first, second in candidates[1:]:
                add(first, second, 6)
            for stop in internal_stops(far, t, peer):
                add(s, np.stack([t[0], stop]), 7)
            # Keep the source's supported remote end when a long envelope
            # contains multiple hipped bays in the same mapped roof.
            source_slot, ev = nearest(s, src)
            if source_slot is not None and ev[1] < 0.45:
                observed = src[source_slot]
                remote = observed[np.argmin(observed @ u)]
                if abs((remote - s[0]) @ u) > 0.55 and (s[1] - remote) @ u > 2.0:
                    near_part = np.stack([remote, s[1]])
                    if near.roof.buffer(0.12).covers(LineString(near_part)):
                        for stop in internal_stops(far, t, peer):
                            add(near_part, np.stack([t[0], stop]), 7)

    results = list(packed.values())
    if results:
        weights = surface_weights()
        side = []
        for frame, paths in ((near, [p.near for p in results]), (far, [p.far for p in results])):
            unique, indices = np.unique(np.stack(paths).reshape(-1, 4), axis=0, return_inverse=True)
            x = relief.describe(frame, unique.reshape(-1, 2, 2))
            side.append(relief.probability(weights, x)[indices])
        whole = copy(near)
        whole.mask = np.maximum(near.mask, far.mask)
        spans = np.stack([[p.near[0], p.far[1]] for p in results])
        unique, indices = np.unique(spans.reshape(-1, 4), axis=0, return_inverse=True)
        axes = unique.reshape(-1, 2, 2)
        crest = relief.probability(weights, relief.describe(whole, axes))
        # On a joined gable the crest usually divides two broad planes. Measure
        # the lateral run to both eaves along the entire roof, ignoring the parcel seam.
        start, end = axes[:, 0], axes[:, 1]
        delta = end - start
        perpendicular = (
            np.stack([-delta[:, 1], delta[:, 0]], axis=1)
            / np.maximum(0.01, np.linalg.norm(delta, axis=1))[:, None]
        )
        stations = start[:, None] + np.linspace(0.10, 0.90, 11)[None, :, None] * delta[:, None]
        distances = np.arange(0.3, 16.0, 0.3)
        shoulders = []
        for sign in [-1, 1]:
            xy = (
                stations[:, :, None]
                + sign * perpendicular[:, None, None] * distances[None, None, :, None]
            )
            hit = whole.at(whole.mask, xy) < 0.50
            length = np.where(hit.any(2), distances[hit.argmax(2)], distances[-1])
            shoulders.append(length)
        width = shoulders[0] + shoulders[1]
        balance = np.minimum(*shoulders) / np.maximum(*shoulders)
        shape = np.column_stack(
            [
                crest,
                np.median(width, axis=1),
                np.std(width, axis=1),
                balance.mean(1),
                np.quantile(balance, 0.20, axis=1),
                np.quantile(balance, 0.80, axis=1),
                np.median(np.abs(np.diff(balance)), axis=1),
            ]
        )
        for i, p in enumerate(results):
            p.features = np.r_[p.features, shape[indices[i]], side[0][i], side[1][i]]
    return results


@lru_cache(maxsize=1)
def surface_weights():
    path = OUT / "surface.npz"
    card = json.loads((OUT / "surface-training.json").read_bytes())
    if base.core.parent.whole.sha(path) != card["weights"]:
        raise ValueError("Surface weights changed")
    with np.load(path, allow_pickle=False) as weights:
        return dict(weights)


@lru_cache(maxsize=1)
def policy():
    card = json.loads((OUT / "model.json").read_bytes())
    heads = {}
    for name, sig in card["weights"].items():
        file = OUT / (name + ".npz")
        if base.core.parent.whole.sha(file) != sig:
            raise ValueError("Boundary ridge weights changed")
        with np.load(file, allow_pickle=False) as a:
            heads[name] = dict(a)
    return heads, card["cuts"]


def similar(a, b):
    agree = alignment(a.far, b.far)
    return (
        agree[0] > 0.53
        and agree[1] < 0.82
        and agree[2] > 0.975
        and np.linalg.norm(a.far[0] - b.far[0]) < 1.35
    )


def scores(candidates):
    if not candidates:
        return np.empty((0, 6))
    heads, _ = policy()
    x = np.stack([p.features for p in candidates])
    return np.column_stack(
        [*[base.core.prob(heads[k], x) for k in ("cross", "axis", "relief", "bearing")], x[:, -2:]]
    )


def confidence(ratings):
    weakest = np.min(ratings[:, -2:], axis=1)
    strongest = np.max(ratings[:, -2:], axis=1)
    both_faces = 0.55 * weakest + 0.45 * strongest
    combined = ratings[:, :4] @ np.array([0.39, 0.18, 0.08, 0.20]) + 0.15 * both_faces
    # If both source and neighbour look level, repeated independent strokes
    # along a dark strip are weak evidence for a physical crest.
    return combined * np.clip(0.16 + 2.4 * strongest, 0.16, 1.0)


def reconcile(forward, forward_scores, backward, backward_scores, source_paths):
    """Retain finite two-sided geometry while comparing the same crossing in reverse."""
    reflected = []
    for p in backward:
        near = p.far[::-1]
        far = p.near[::-1]
        slot = p.peer_slot
        end = (
            int(np.linalg.norm(source_paths[slot] - near[1], axis=1).argmin())
            if slot in source_paths
            else None
        )
        kind = {1: 2, 2: 1}.get(p.origin, p.origin)
        reflected.append(Proposal(near, far, kind, slot, p.source_slot, end, p.features))
    if not forward or not reflected:
        return forward + reflected, np.r_[forward_scores, backward_scores] * 0.93
    left = np.stack([np.concatenate([q.near, q.far]) for q in forward])
    right = np.stack([np.concatenate([q.near, q.far]) for q in reflected])
    difference = np.linalg.norm(left[:, None] - right[None, :], axis=3)
    wall = difference[:, :, 1:3].max(2)
    outer = difference[:, :, [0, 3]].max(2)
    agreement = np.exp(-0.8 * wall**2 - 0.16 * outer**2)

    def combine(primary, peer, weight):
        support = np.max(weight * peer[None, :], axis=1)
        higher = np.maximum(primary, support)
        lower = np.minimum(primary, support)
        return np.maximum(
            0.93 * primary, 0.64 * higher + 0.36 * lower + 0.055 * np.sqrt(higher * lower)
        )

    return forward + reflected, np.r_[
        combine(forward_scores, backward_scores, agreement),
        combine(backward_scores, forward_scores, agreement.T),
    ]


def select(candidates, confidence_scores, cuts):
    if not len(candidates):
        return []
    kept = []
    for j in np.argsort(-confidence_scores, kind="stable"):
        p = candidates[j]
        arm = int(p.source_slot is None or p.peer_slot is None)
        if confidence_scores[j] < cuts[arm] or any(similar(p, candidates[k]) for k in kept):
            continue
        kept.append(int(j))
    return kept


def find(image, shell, g, lines, adjacent, obstructions=()):
    """Return new source geometry, physical boundary links and the slot that owns each side."""
    original_paths = base.paths(lines, g)
    emitted = [dict(q) for q in lines]
    links = []
    inferred = {}
    used_ends = {}
    for item in adjacent:
        before = previous.find(image, shell, g, lines, [item], obstructions)
        pool = proposals(image, shell, g, lines, item, before)
        peer_shell = previous.footprint(item["eave"])
        if peer_shell is None:
            continue
        peer_lines = item.get("independentRidges", [])
        source_view = dict(
            id="source",
            eave=dict(
                ring=list(shell.exterior.coords), holes=[list(h.coords) for h in shell.interiors]
            ),
            independentRidges=lines,
        )
        back_before = previous.find(image, peer_shell, g, peer_lines, [source_view], obstructions)
        back = proposals(image, peer_shell, g, peer_lines, source_view, back_before)
        pool, rank = reconcile(
            pool, confidence(scores(pool)), back, confidence(scores(back)), original_paths
        )
        if not pool:
            continue
        _, cuts = policy()
        for j in select(pool, rank, cuts):
            p = pool[j]
            slot = p.source_slot
            end = p.source_end
            src = (p.near / g).round(6).tolist()
            far = (p.far / g).round(6).tolist()
            if slot is None:
                # Several mapped neighbours may share the same incoming crest. Draw
                # this locally inferred segment just once, in the source roof's frame.
                slot = next(
                    (
                        idx
                        for idx, axis in inferred.items()
                        if min(
                            np.max(np.linalg.norm(axis - p.near, axis=1)),
                            np.max(np.linalg.norm(axis[::-1] - p.near, axis=1)),
                        )
                        < 0.50
                    ),
                    None,
                )
                if slot is None:
                    slot = len(emitted)
                    inferred[slot] = p.near
                    emitted.append(
                        dict(
                            kind="ridge",
                            points=src,
                            source="boundary-crest",
                            score=round(float(min(1.0, rank[j])), 6),
                        )
                    )
                end = int(np.linalg.norm(inferred[slot] - p.near[1], axis=1).argmin())
            else:
                original = original_paths[slot]
                if (slot, end) in used_ends and np.linalg.norm(
                    used_ends[slot, end] - p.near[1]
                ) > 0.25:
                    continue
                # The link must meet the actual drawing. Preserve a supported
                # remote end and snap the interface end to its own roof edge.
                pts = list(emitted[slot]["points"])
                pts[end] = src[1]
                path = np.asarray([pts[1 - end], pts[end]]) * g
                mismatch = np.linalg.norm(path[0] - p.near[0]) > max(
                    0.60, 0.12 * np.linalg.norm(p.near[1] - p.near[0])
                )
                if (slot, 1 - end) not in used_ends and (
                    mismatch
                    or unit(path[1] - path[0]) @ unit(p.near[1] - p.near[0]) < 0.98
                    or not shell.buffer(0.12 / g).covers(LineString(pts))
                ):
                    pts = src if end == 1 else src[::-1]
                if not np.allclose(np.asarray(pts) * g, original):
                    emitted[slot] = dict(emitted[slot], points=pts)
            used_ends[slot, end] = p.near[1]
            evidence = (
                "previous-join",
                "source-crest",
                "neighbour-crest",
                "both-crests",
                "gable-centre",
                "opposing-eave",
                "detected-junction",
                "image-junction",
            )[p.origin]
            links.append(
                dict(
                    kind="ridge",
                    source="boundary-continuation",
                    component=item["id"],
                    incomingSlot=slot,
                    incomingEnd=end,
                    sourcePoints=src,
                    points=far,
                    matchedPeerSlot=p.peer_slot,
                    decision=evidence,
                    confidence=round(float(min(1.0, rank[j])), 6),
                )
            )
    return emitted, links
