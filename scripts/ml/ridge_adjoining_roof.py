"""Continue an observed ridge onto a touching roof section when its far-side crest and end wall agree."""

import json
from functools import lru_cache

import numpy as np
from shapely import make_valid
from shapely.geometry import LineString, Point, Polygon

from . import ridge_continuation as base


def footprint(eave):
    # Survey triangle unions can contain zero-area interior rings. Preserve real
    # roof holes and reject outlines that cannot describe a single component.
    p = Polygon(eave["ring"], [q for q in eave.get("holes", []) if Polygon(q).area > 1e-5])
    if not p.is_valid:
        shape = make_valid(p)
        parts = [v for v in getattr(shape, "geoms", (shape,)) if v.geom_type == "Polygon"]
        if len(parts) != 1:
            return None
        p = parts[0]
    return p if not p.is_empty and p.area > 0 else None


def outgoing(frame, anchor, u):
    reach = (
        max(1.0, np.linalg.norm(np.subtract(frame.roof.bounds[2:], frame.roof.bounds[:2]))) + 2.0
    )
    ray = LineString([anchor - 0.14 * u, anchor + reach * u])
    hit = frame.roof.intersection(ray)
    for part in sorted(
        (
            q
            for q in getattr(hit, "geoms", (hit,))
            if q.geom_type == "LineString" and not q.is_empty
        ),
        key=lambda q: q.distance(Point(anchor)),
    ):
        t = np.sort((np.asarray(part.coords) - anchor) @ u)
        if t[0] > 0.25 or t[-1] < 2.0 or t[-1] < max(0.0, t[0]) + 2.0:
            continue
        a = anchor + max(t[0], 0) * u
        z = anchor + t[-1] * u
        return np.stack([a, z])
    return None


def features(frame, axis, seed, incoming=None):
    a, b = axis
    u = base.unit(b - a)
    n = base.geom.normal(u)
    length = np.linalg.norm(b - a)
    mids = (frame.edges[:, 0] + frame.edges[:, 1]) * 0.5
    v = frame.edges[:, 1] - frame.edges[:, 0]
    t = ((b - frame.edges[:, 0]) * v).sum(1) / np.maximum(0.001, frame.lengths**2)
    near = frame.edges[:, 0] + t.clip(0, 1)[:, None] * v
    k = np.argmin(np.linalg.norm(near - b, axis=1))
    w = np.sort((frame.edges[k] - b) @ n)
    perp = abs(frame.axes[k] @ u)
    if perp > 0.67 or w[0] > -0.40 or w[1] < 0.40:
        return None
    optic = base.optical(frame, axis)
    whole = [optic]
    # Sample several parallel alternatives. A ridge that reappears should be
    # more convincing on its own bearing than immediately to either side.
    for shift in (-0.8, 0.8):
        side = base.optical(frame, axis + shift * n)
        whole.append(optic - side)
    src = base.optical(incoming if incoming is not None else frame, seed)
    return np.r_[
        length,
        w[1] - w[0],
        min(-w[0], w[1]) / max(-w[0], w[1]),
        perp,
        frame.roof.area,
        np.linalg.norm(seed[1] - seed[0]),
        len(mids),
        *whole,
        src[:9],
        optic[:9] - src[:9],
        cap_alignment(frame, axis),
    ]


@lru_cache(maxsize=1)
def trained():
    card = json.loads((base.OUT / "adjoining-selection.json").read_bytes())
    path = base.OUT / "adjoining.npz"
    if base.core.parent.whole.sha(path) != card["weights"]:
        raise ValueError("Continuation confidence changed")
    with np.load(path, allow_pickle=False) as w:
        return dict(w), card["cuts"]


def find(image, shell, g, lines, adjacent, obstructions=()):
    """Return owned far-side segments and the incoming slot; never cross a gap between buildings."""
    results = []
    incoming = base.core.parent.Frame(image, shell, g)
    for item in adjacent:
        poly = footprint(item["eave"])
        if (
            poly is None
            or shell.distance(poly) * g > 0.15
            or shell.intersection(poly).area * g * g > 0.8
        ):
            continue
        f = base.core.parent.Frame(image, poly, g)
        candidates = []
        for slot, p in base.paths(lines, g).items():
            if np.linalg.norm(p[1] - p[0]) < 3.0:
                continue
            for end in (0, 1):
                a = p[end]
                u = base.unit(a - p[1 - end])
                if (
                    shell.boundary.distance(Point(a / g)) * g > 0.48
                    or f.roof.boundary.distance(Point(a)) > 0.38
                ):
                    continue
                if not f.roof.buffer(0.03).covers(Point(a + 0.50 * u)):
                    continue
                axis = outgoing(f, a, u)
                if axis is None:
                    continue
                x = features(f, axis, np.stack([p[1 - end], a]))
                if x is None:
                    continue
                both = paired_features(f, incoming, axis, np.stack([p[1 - end], a]))
                candidates.append((slot, end, axis, x, both))
        if not candidates:
            continue
        w, cuts = trained()
        probs = base.core.prob(w, np.stack([q[3] for q in candidates]))
        paired, cuts_pair = paired_policy()
        joint_probs = base.core.prob(paired, np.stack([q[4] for q in candidates]))
        accepted = []
        for (slot, end, axis, x, _), prob, joint_prob in sorted(
            zip(candidates, probs, joint_probs, strict=True), key=lambda t: -t[2]
        ):
            mode = "automatic"
            peer = (
                independent_crest(axis, item.get("independentRidges", []), g)
                if visible_cap(x)
                else None
            )
            if peer is not None:
                mode = "independent-crests-on-both-sides"
            elif joint_prob >= cuts_pair[int(visible_cap(x))]:
                mode = "automatic-adjoining-roofs"
            elif prob < cuts[int(visible_cap(x))]:
                # A confirmed interruption identifies this interface only. The far
                # line still needs a visible cap in each third, a centred end wall
                # and a straight run inside the adjoining footprint.
                confirmed = any(
                    o.get("kind") == "chimney"
                    and o.get("confirmed") is True
                    and np.linalg.norm(np.asarray(o["point"]) * g - axis[0]) <= 0.65
                    for o in obstructions
                )
                if not (confirmed and visible_cap(x) and x[2] > 0.70 and x[3] < 0.30):
                    continue
                mode = "confirmed-chimney-and-visible-crest"
            if any(
                base.core.parent.whole.overlap(axis, other)[0] > 0.75
                and base.core.parent.whole.overlap(axis, other)[1] < 0.65
                for other in accepted
            ):
                continue
            accepted.append(axis)
            results.append(
                dict(
                    kind="ridge",
                    source="observed-far-side",
                    decision=mode,
                    component=item["id"],
                    matchedPeerSlot=peer,
                    incomingSlot=slot,
                    incomingEnd=end,
                    points=(axis / g).round(5).tolist(),
                    confidence=float(joint_prob if mode == "automatic-adjoining-roofs" else prob),
                )
            )
    return results


def cap_alignment(frame, axis):
    """Measure a narrow crest separately in near, middle and far strips, allowing gaps between visible tiles."""
    a, b = axis
    u = base.unit(b - a)
    n = base.geom.normal(u)
    displacements = np.arange(-0.9, 0.91, 0.09)
    stations = np.linspace(0.10, 0.91, 41)
    center = a + (b - a) * stations[:, None]
    sample = center[:, None] + displacements[None, :, None] * n
    light = np.log(0.06 + frame.at(frame.light, sample))
    # A narrow lighter tile cap, or a persistent face boundary localized relative to both flanks.
    bg = 0.5 * (np.roll(light, -3, axis=1) + np.roll(light, 3, axis=1))
    bright = light - bg
    gradient = 0.5 * abs(np.roll(light, -2, axis=1) - np.roll(light, 2, axis=1))
    v = bright + 0.50 * gradient
    valid = frame.at(frame.crown, center) < 0.5
    stats = []
    for ix in np.array_split(np.arange(len(center)), 3):
        keep = ix[valid[ix]]
        if len(keep) < 3:
            stats.extend([0, 1, 0, 0])
            continue
        prof = np.median(v[keep], axis=0)
        inside = np.where(abs(displacements) < 0.51)[0]
        j = inside[np.argmax(prof[inside])]
        mid = abs(displacements) < 0.27
        far = (abs(displacements) >= 0.42) & (abs(displacements) < 0.72)
        stats.extend(
            [
                prof[j],
                abs(displacements[j]),
                (v[keep][:, mid].max(1) > v[keep][:, far].max(1) + 0.015).mean(),
                np.median(v[keep][:, mid].max(1) - v[keep][:, far].max(1)),
            ]
        )
    return np.array(stats)


def visible_cap(x):
    thirds = x[-12:].reshape(3, 4)
    return bool(
        x[2] > 0.55
        and x[3] < 0.42
        and np.min(thirds[:, 0]) > 0.028
        and np.max(thirds[:, 1]) < 0.47
        and np.min(thirds[:, 2]) > 0.34
    )


def wall_section(frame, point, u):
    v = frame.edges[:, 1] - frame.edges[:, 0]
    t = ((point - frame.edges[:, 0]) * v).sum(1) / np.maximum(0.001, frame.lengths**2)
    distances = np.linalg.norm(frame.edges[:, 0] + t.clip(0, 1)[:, None] * v - point, axis=1)
    j = int(distances.argmin())
    w = np.sort((frame.edges[j] - point) @ base.geom.normal(u))
    return [
        distances[j],
        abs(frame.axes[j] @ u),
        min(-w[0], w[1]) / max(0.01, -w[0], w[1]),
        w[1] - w[0],
    ]


def paired_features(far, near, axis, seed):
    x = features(far, axis, seed, near)
    if x is None:
        return None
    u = base.unit(axis[1] - axis[0])
    walls = np.array(
        [
            wall_section(frame, point, u)
            for frame, point in ((near, seed[0]), (near, seed[1]), (far, axis[0]), (far, axis[1]))
        ]
    )

    def shoulders(frame, p):
        span = p[1] - p[0]
        normal = base.geom.normal(base.unit(span))
        center = p[0] + np.linspace(0.12, 0.88, 19)[:, None] * span
        a = frame.colour(center + 0.77 * normal)
        b = frame.colour(center - 0.77 * normal)
        return np.r_[np.median(a - b, axis=0), np.median(a, axis=0), np.median(b, axis=0)]

    a = shoulders(near, seed)
    b = shoulders(far, axis)
    return np.r_[x, walls.ravel(), walls[1] - walls[2], a, b, abs(a - b)]


@lru_cache(maxsize=1)
def paired_policy():
    card = json.loads((base.OUT / "adjacent-pairs.json").read_bytes())
    path = base.OUT / "adjacent-pairs.npz"
    if base.core.parent.whole.sha(path) != card["weights"]:
        raise ValueError("Paired roof weights changed")
    with np.load(path, allow_pickle=False) as w:
        return dict(w), card["cuts"]


def independent_crest(axis, other_lines, g):
    """Confirm the second crest using separate inference on the neighbouring roof's original pixels."""
    matches = []
    for j, line in enumerate(other_lines):
        if line.get("kind") != "ridge" or len(line.get("points", [])) != 2:
            continue
        p = np.asarray(line["points"], dtype=float) * g
        if not np.isfinite(p).all():
            continue
        if (p[1] - p[0]) @ (axis[1] - axis[0]) < 0:
            p = p[::-1]
        ends = np.linalg.norm(axis - p, axis=1)
        if ends.max() > 0.65:
            continue
        share, off, cos = base.core.parent.whole.overlap(axis, p)
        if share > 0.91 and off <= 0.45 and cos > 0.992:
            matches.append((ends.sum(), j))
    return min(matches)[1] if matches else None
