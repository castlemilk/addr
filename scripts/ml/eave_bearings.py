"""Infer roof directions in native aerial pixels. Camera motion is a latent variable.

Keep one shared angle estimate, but estimate camera offset without each questioned
edge. All structural proposals are in the input map frame, including both endpoints.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely import Polygon

from .eave_chains import scores
from .roof_corner_anchors import spans


def unit(a):
    return np.stack([np.cos(a), np.sin(a)], -1)


def residual(angle):
    return (angle + np.pi / 4) % (np.pi / 2) - np.pi / 4


def bearing(t, d):
    z = np.sum(d * np.exp(4j * np.arctan2(t[:, 1], t[:, 0])))
    return np.angle(z) / 4, abs(z) / sum(d)


def radiometry(frame, v, g, prior):
    """Vote in the interior and a narrow perimeter band. Tiles, ridges and eaves can all contribute."""
    x, y = np.maximum(v.min(0).astype(int) - int(2 / g), 0)
    w, h = np.minimum(np.ceil(v.max(0)).astype(int) + int(2 / g), frame.shape[1::-1])
    lum = np.ascontiguousarray(np.clip(frame[y:h, x:w, 0] * 1.8, 0, 255).astype("uint8"))
    if min(lum.shape) < 12:
        return prior, 0.0
    mask = np.zeros_like(lum)
    local = np.rint(v - [x, y]).astype("i")
    cv2.fillPoly(mask, [local], 1)
    cv2.polylines(mask, [local], True, 2, thickness=int(2.8 / g))
    detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(lum)[0]
    if detected is None:
        return prior, 0.0
    ab = detected.reshape(-1, 2, 2)
    i, j = np.rint(ab.mean(1)).astype(int).T
    weights = mask[j.clip(0, len(mask) - 1), i.clip(0, mask.shape[1] - 1)]
    delta = ab[:, 1] - ab[:, 0]
    lengths = np.linalg.norm(delta, axis=1) * g
    err = residual(np.arctan2(*delta.T[::-1]) - prior)
    votes = lengths**1.45 * weights * (lengths >= 0.85)
    if votes.sum() <= 0:
        return prior, 0.0
    grid = np.deg2rad(np.arange(-14, 14.1, 0.25))
    z = np.exp(-0.5 * ((err[:, None] - grid) / 0.045) ** 2).T @ votes
    ix = np.argmax(z)
    return prior + grid[ix], float(z[ix] / votes.sum())


def lines(v):
    return np.stack((v, np.roll(v, -1, 0)), 1)


# Distances in metres. A two-dimensional translation votes through each side's normal.
TRACK = np.arange(-14, 15) * 0.15
TRANSLATIONS = np.stack(np.meshgrid(TRACK[3:-3], TRACK[3:-3]), -1).reshape(-1, 2)


def align(rating, n, d):
    """Fit two axes jointly. Suppress short returns and estimate a separate leave-one-out consensus."""
    strength = np.maximum(0, rating - np.median(rating, axis=1, keepdims=True))
    strength = (strength + 0.5 * np.roll(strength, 1, 1) + 0.5 * np.roll(strength, -1, 1)) / 2
    votes = np.stack(
        [np.interp(TRANSLATIONS @ a, TRACK, z) for a, z in zip(n, strength, strict=True)]
    )
    w = np.sqrt(d.clip(0, 10)) * (d >= 1)
    votes *= w[:, None]
    total = votes.sum(0)[None, :] - np.vstack([np.zeros(len(TRANSLATIONS)), votes])
    penalty = 0.025 * np.linalg.norm(TRANSLATIONS, axis=1) ** 1.5
    utility = total / np.maximum(1, w.sum() - np.r_[0, w])[:, None] - penalty
    ix = utility.argmax(1)
    return TRANSLATIONS[ix], utility[np.arange(len(ix)), ix] - utility[:, len(TRANSLATIONS) // 2]


@dataclass
class Fit:
    angle: float
    photo: float
    coherence: float
    consensus: float
    shift: np.ndarray
    support: np.ndarray


def detect(p, frame, g, net):
    v, t, n, d = spans(p)
    axis, coh = bearing(t, d)
    seen, conf = radiometry(frame, v, g, axis)
    ab = lines(v)[:, None, :, :] + (n[:, None, None, :] * TRACK[None, :, None, None]) / g
    s = scores(frame, ab.reshape(-1, 2, 2), g, net).reshape(len(v), -1)
    shift, support = align(s, n, d * g)
    return Fit(axis, seen, coh, conf, shift, support)


def box(v, angle, g, trim):
    basis = unit(np.array([angle, angle + np.pi / 2]))
    # Robust positions along the run instead of using the extreme tips of leaves.
    xy = v @ basis.T
    lo, hi = xy.min(0), xy.max(0)
    if trim:
        new = []
        samples = (
            xy[:, None, :]
            + (np.roll(xy, -1, 0) - xy)[:, None, :] * np.linspace(0, 1, 11)[None, :, None]
        )
        d = np.linalg.norm(np.roll(v, -1, 0) - v, axis=1)
        for edge in [lo, hi]:
            z = (samples - edge) * g
            weights = np.exp(-0.5 * (z / 0.32) ** 2) * d[:, None, None]
            new.append(edge + (z * weights).sum((0, 1)) / weights.sum((0, 1)) / g)
        lo, hi = new
    return np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]]) @ basis


def families(p, frame, g, fit, net):
    v, t, n, d = spans(p)
    # Principal axes of the actual convex hull, avoiding instability on short staircases.
    hull = np.asarray(p.convex_hull.exterior.coords)
    delta = np.diff(hull, axis=0)
    phase = np.arctan2(delta[:, 1], delta[:, 0])
    size = np.ptp(v @ unit(phase).T, axis=0) * np.ptp(v @ unit(phase + np.pi / 2).T, axis=0)
    rect = phase[np.argmin(size)]
    if len(v) > 4 and p.area / size.min() > 0.57:
        for theta in [rect, fit.angle, fit.photo]:
            for trim in (False, True):
                yield "frame", -1, box(v, theta, g, trim)
    # Resolve a short obstruction with the adjacent runs. A projection from the far end
    # can recover a corner even if one of the returns has disappeared under the tree.
    idx = np.where(
        (d * g > 1.8)
        & (np.roll(d, 1) * g > 0.62)
        & (np.roll(d, -1) * g > 0.62)
        & (abs((t * np.roll(t, 1, 0)).sum(1)) < 0.46)
        & (abs((t * np.roll(t, -1, 0)).sum(1)) < 0.46)
    )[0]
    if not len(idx):
        return
    a = v[idx]
    b = v[(idx + 1) % len(v)]
    ta = t[idx - 1]
    tb = t[(idx + 1) % len(v)]
    angles = np.arctan2(*t[idx].T[::-1])
    changes = np.stack(
        [
            residual(z - angles)
            for z in (fit.angle, fit.photo, fit.photo + 0.5 * (fit.photo - fit.angle))
        ]
        + [np.zeros(len(idx))],
        1,
    )
    direct = unit(angles[:, None] + changes)
    normal = direct[:, :, ::-1] * [1, -1]
    ab = lines(v)[idx]
    centre = (a + b)[:, None, :] / 2
    u = (normal * ta[:, None]).sum(-1)
    w = (normal * tb[:, None]).sum(-1)

    def pose(step):
        ends = []
        for old, r, j in [(a, ta, u), (b, tb, w)]:
            m = ((centre - old[:, None]) * normal).sum(-1)[..., None] + step / g
            z = m / np.where(abs(j) > 0.55, j, 1)[:, :, None]
            ends.append(old[:, None, None] + r[:, None, None] * z[..., None])
        return np.stack(ends, axis=3)

    # When a line's bearing changes, either end, an interior point or neither may be stable.
    heights = ((ab[:, None] - centre[:, :, None]) * normal[:, :, None]).sum(-1) * g
    anchors = heights[:, :, [0]] + np.linspace(0, 1, 7) * (heights[:, :, [1]] - heights[:, :, [0]])
    hinges = pose(anchors)
    shift = fit.shift[idx + 1]
    # Intersect measured eaves with the two old returns after cancelling shared image motion.
    places = pose(TRACK)
    ev = scores(frame, places.reshape(-1, 2, 2), g, net).reshape(places.shape[:3])
    prefer = (normal * shift[:, None]).sum(-1)
    for j, i in enumerate(idx):
        nxt = (i + 1) % len(v)
        for h in range(changes.shape[1]):
            if abs(changes[j, h]) > 0.265 or min(abs(u[j, h]), abs(w[j, h])) <= 0.55:
                continue
            offsets = []
            if abs(heights[j, h, 0]) > 0.09:
                offsets.extend(("turn", pts) for pts in hinges[j, h])
            for off, kind in [(0.0, "direct"), (prefer[j, h], "relative")]:
                curve = ev[j, h] - 0.041 * abs(TRACK - off)
                pick = curve.argmax()
                if off == 0:
                    pts = places[j, h, pick]
                else:
                    delta = (TRACK[pick] - off) / g
                    pts = (
                        np.array([a[j], b[j]])
                        + np.stack([ta[j] / u[j, h], tb[j] / w[j, h]]) * delta
                    )
                offsets.append((kind, pts))
            for kind, z in offsets:
                first, second = z
                if (first - v[i - 1]) @ ta[j] * g < 0.46 or (v[(i + 2) % len(v)] - second) @ tb[
                    j
                ] * g < 0.46:
                    continue
                out = v.copy()
                out[[i, nxt]] = z
                yield kind, int(i), out


def attributes(v, fit, g):
    w = np.roll(v, -1, 0) - v
    length = np.linalg.norm(w, axis=1)
    phase = np.arctan2(w[:, 1], w[:, 0])
    bends = np.abs(np.sin(phase - np.roll(phase, 1)))
    angle, coh = bearing(w, length)
    return dict(
        rough=1 - coh,
        off=float(abs(residual(angle - fit.photo))),
        deviation=float(abs(residual(phase - fit.photo)) @ length / length.sum()),
        warp=float(abs(residual(phase - fit.angle)) @ length / length.sum()),
        skew=float((1 - bends**2).mean()),
        bends=float((bends < 0.65).sum()),
        shortest=float(length.min() * g),
        length=float(length.sum() * g),
        worst=float(np.max(abs(residual(phase - fit.angle)))),
    )


def describe(v, i, attr, origin, observed):
    local = i >= 0
    if local:
        ix = [i - 1, i, (i + 1) % len(v)]
        support = observed[ix]
        base = origin[ix]
    else:
        base, support = origin, observed
    gain = support[:, 0].mean() - base[:, 0].mean()
    return dict(
        scorePrior=base[:, 0].mean(),
        scoreAfter=support[:, 0].mean(),
        gain=gain,
        weak=support[:, 0].min() - base[:, 0].min(),
        fullGain=observed[:, 0].mean() - origin[:, 0].mean(),
        alignedGain=support[:, 1].mean() - base[:, 1].mean(),
        alignedWeak=support[:, 1].min() - base[:, 1].min(),
        returnGain=support[[0, -1], 0].min() - base[[0, -1], 0].min() if local else gain,
        midGain=support[1, 0] - base[1, 0] if local else gain,
        midAligned=support[1, 1] - base[1, 1] if local else gain,
        angleGain=attr["deviation"],
    )


def candidates(p, frame, g, net):
    """Propose only valid, bounded edits. Holes and neighbours are checked separately."""
    if p.is_empty or not p.is_valid or g <= 0:
        raise ValueError("Missing valid input geometry or scale")
    v, t, n, d = spans(p)
    fit = detect(p, frame, g, net)
    old = attributes(v, fit, g)
    seen = set()
    shapes = []
    for kind, i, z in families(p, frame, g, fit, net):
        if not np.isfinite(z).all() or np.min(z) < 0 or np.any(z >= frame.shape[1::-1]):
            continue
        key = np.rint(z * 10 * g).astype("i").tobytes()
        if key in seen:
            continue
        seen.add(key)
        if i >= 0:
            displacement = (
                np.linalg.norm(z[[i, (i + 1) % len(v)]] - v[[i, (i + 1) % len(v)]], axis=1) * g
            )
            if (
                displacement.max() < 0.14
                or displacement.max() > 2.65
                or np.linalg.norm(z[i] - z[(i + 1) % len(z)]) * g < 1.25
            ):
                continue
        poly = Polygon(z, p.interiors)
        if not poly.is_valid or not 0.68 < poly.area / p.area < 1.45:
            continue
        gap = p.hausdorff_distance(poly) * g
        if not 0.13 < gap < 3.85:
            continue
        shapes.append((kind, i, z, poly, gap))
    if not shapes:
        return fit, []
    # Score the original and changed lines once, both directly and in the estimated image frame.
    arrays = [lines(v)] + [lines(z) for _, _, z, _, _ in shapes]
    flat = np.concatenate(arrays)
    unique, indices = np.unique(np.round(flat.reshape(-1, 4), 5), axis=0, return_inverse=True)
    loc = unique.reshape(-1, 2, 2)
    x = (
        scores(frame, np.vstack([loc, loc + fit.shift[0] / g]), g, net)
        .reshape(2, -1)
        .T[indices.ravel()]
    )
    base, *changes = np.split(x, np.cumsum([len(a) for a in arrays[:-1]]))
    common = dict(
        votes=fit.consensus,
        axisError=abs(residual(fit.angle - fit.photo)),
        axisCoherence=fit.coherence,
        offset=np.linalg.norm(fit.shift[0]),
        confidence=fit.support[0],
        dispersion=np.linalg.norm(fit.shift[1:] - fit.shift[0], axis=1).mean(),
        area=p.area * g * g,
        vertices=len(v),
        **old,
    )
    out = []
    for (kind, i, z, q, gap), observed in zip(shapes, changes, strict=True):
        attr = attributes(z, fit, g)
        delta = {k + "Change": val - old[k] for k, val in attr.items()}
        x = dict(**common, **delta, **describe(v, i, attr, base, observed))
        x.update(
            distance=gap,
            areaChange=(q.area - p.area) * g * g,
            areaRatio=q.area / p.area,
            box=int(i < 0),
            turn=int(kind == "turn"),
            direction=int(kind == "direct"),
            excludedOffset=np.linalg.norm(fit.shift[i + 1] - fit.shift[0]),
            margin=fit.support[i + 1],
        )
        if i >= 0:
            j = (i + 1) % len(v)
            dis = (z[[i, j]] - v[[i, j]]) @ n[i] * g
            vec = z[j] - z[i]
            phase = np.arctan2(*vec[::-1])
            orig = np.arctan2(*t[i, ::-1])
            x.update(
                minShift=min(abs(dis)),
                meanShift=dis.mean(),
                different=abs(dis[1] - dis[0]),
                cross=int(dis.prod() < -0.001),
                side=d[i] * g,
                imageErr=abs(residual(phase - fit.photo)),
                imageGain=abs(residual(orig - fit.photo)) - abs(residual(phase - fit.photo)),
                mapErr=abs(residual(phase - fit.angle)),
                mapGain=abs(residual(orig - fit.angle)) - abs(residual(phase - fit.angle)),
            )
        else:
            x.update(
                minShift=0,
                meanShift=0,
                different=0,
                cross=0,
                side=0,
                imageErr=attr["deviation"],
                imageGain=-delta["deviationChange"],
                mapErr=attr["warp"],
                mapGain=-delta["warpChange"],
            )
        out.append((kind, q, {k: round(float(val), 7) for k, val in x.items()}))
    return fit, out
