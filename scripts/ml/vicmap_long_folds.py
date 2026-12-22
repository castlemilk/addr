"""Trace continuous optical creases across interruptions and resolve competing roof lines."""

import cv2
import numpy as np
from shapely import covers, linestrings
from shapely.geometry import LineString, Polygon

from . import roof_line_field as field
from . import valley_branches as branches
from . import vicmap_junction_folds as junctions

KINDS = field.KINDS
EMPTY = np.empty((0, 2, 2), float)


def join_fragments(raw, g):
    """Join approximately collinear finite runs, including the two flanks of one ridge cap."""
    if len(raw) < 2:
        return EMPTY
    vector = raw[:, 1] - raw[:, 0]
    length = np.linalg.norm(vector, axis=1)
    unit = vector / np.maximum(length[:, None], 1e-8)
    mids = raw.mean(1)
    i, j = np.triu_indices(len(raw), 1)
    parallel = np.abs(np.sum(unit[i] * unit[j], 1)) > np.cos(np.deg2rad(8))
    i, j = i[parallel], j[parallel]
    u = unit[i]
    normal = u[:, ::-1] * [-1, 1]
    offset = mids[j] - mids[i]
    side = abs(np.sum(offset * normal, 1)) * g
    along = abs(np.sum(offset * u, 1)) * g
    use = (side < 0.52) & (along <= 0.5 * (length[i] + length[j]) * g + 3.5)
    i, j = i[use], j[use]
    if not len(i):
        return EMPTY
    direction = (
        unit[i] * length[i, None]
        + np.sign(np.sum(unit[i] * unit[j], 1))[:, None] * unit[j] * length[j, None]
    )
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
    mid = (mids[i] * length[i, None] + mids[j] * length[j, None]) / (length[i] + length[j])[:, None]
    pieces = np.concatenate((raw[i], raw[j]), axis=1)
    limits = np.sum((pieces - mid[:, None]) * direction[:, None], 2)
    return (
        mid[:, None] + np.stack([limits.min(1), limits.max(1)], 1)[:, :, None] * direction[:, None]
    )


def snap_runs(lines, anchors, roof, g):
    """Place ends on visible junctions, a notch, or the actual eave along the fitted line."""
    result = []
    boundary = roof.boundary
    for p in lines:
        v = p[1] - p[0]
        length = np.linalg.norm(v)
        u = v / max(length, 1e-8)
        n = u[::-1] * [-1, 1]
        ends = []
        for k in (0, 1):
            sign = 1 if k else -1
            off = (anchors - p[k]) * g
            along = (off @ u) * sign
            lateral = abs(off @ n)
            which = np.flatnonzero(
                (lateral < 0.60)
                & (along >= -min(2.5, 0.33 * length * g))
                & (along < min(5.0, 1.6 + 0.50 * length * g))
            )
            err = 1.8 * lateral[which] + 0.16 * abs(along[which])
            opts = [p[k], *[anchors[i] for i in which[np.argsort(err)[:2]]]]
            ray = LineString(
                [
                    p[k] - sign * u * 0.65 / g,
                    p[k] + sign * u * min(5.5, 1.4 + 0.65 * length * g) / g,
                ]
            )
            hit = boundary.intersection(ray)
            pts = (
                [hit]
                if hit.geom_type == "Point"
                else [q for q in getattr(hit, "geoms", []) if q.geom_type == "Point"]
            )
            if pts:
                opts.append(
                    np.asarray(
                        min(
                            pts, key=lambda q: np.linalg.norm(np.asarray(q.coords[0]) - p[k])
                        ).coords[0]
                    )
                )
            ends.append(opts)
        result.extend((a, b) for a in ends[0] for b in ends[1])
    return np.asarray(result).reshape(-1, 2, 2)


class NativeCreases:
    def __init__(self, photo, roof, g, previous, prior, attachments):
        self.roof = roof
        self.g = g
        self.previous = previous
        origin = np.maximum(np.floor(roof.bounds[:2]).astype(int) - 4, 0)
        top = np.minimum(np.ceil(roof.bounds[2:]).astype(int) + 5, photo.size)
        self.origin = origin
        rgb = np.asarray(photo.crop((*origin, *top)).convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.channels = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255
        self.smooth = [
            cv2.GaussianBlur(self.channels[:, :, 0], (0, 0), max(0.65, m / g)) for m in (0.16, 0.41)
        ]
        simple, concave, rays, convex = branches._outline(roof, g)
        raw = branches._optical(gray, origin, roof, g)
        self.raw = raw
        skel = branches._skeleton(simple, origin, g)
        self.skeleton = skel
        joints = branches._junctions(raw, g)
        prior_xy = np.asarray([[q["points"][0], q["points"][-1]] for q in prior], float).reshape(
            -1, 2, 2
        )
        symbolic, _ = branches._hypotheses(raw, skel, joints, concave, rays, prior_xy, g)
        linked = branches._linked(gray, origin, roof, raw, joints, skel, g) if len(raw) else EMPTY
        joined = join_fragments(raw, g)
        stems = np.concatenate((raw, joined))
        stems, _ = branches._unique(stems, np.zeros(len(stems)), g)
        if len(stems):
            stems = stems[
                np.argsort(-np.linalg.norm(stems[:, 1] - stems[:, 0], axis=1), kind="stable")[:160]
            ]
        cj = previous.corners
        centres = junctions.support.nodes(prior_xy, roof, g)
        anchors = junctions.unique_nodes(
            np.vstack([cj.points, centres, joints, skel.reshape(-1, 2)]), g, 0.28, 150
        )
        more = snap_runs(stems, anchors, roof, g)
        self.interior = junctions.unique_nodes(
            np.vstack([joints, skel.reshape(-1, 2), centres]), g, 0.32, 170
        )
        # Full eave-to-eave alternatives for gable ridges when there is no end cap.
        merged = np.concatenate((symbolic, linked, stems, more))
        merged, _ = branches._unique(merged, np.zeros(len(merged)), g)
        allowed = roof.buffer(0.025 / g)
        for a in attachments:
            if a.get("ring"):
                poly = Polygon(a["ring"], a.get("holes", []))
                if poly.is_valid:
                    allowed = allowed.difference(poly.buffer(-0.06 / g))
        lengths = np.linalg.norm(merged[:, 1] - merged[:, 0], axis=1) * g
        keep = (lengths >= 1.1) & (lengths < 55)
        self.new = merged[keep & covers(allowed, linestrings(merged))]
        self.convex = cj.points[cj.convex]
        self.concave = cj.points[~cj.convex]

    def describe(self, ps):
        g = self.g
        delta = ps[:, 1] - ps[:, 0]
        length = np.linalg.norm(delta, axis=1)
        u = delta / np.maximum(length[:, None], 1e-8)
        n = u[:, ::-1] * [-1, 1]
        at = np.linspace(0.07, 0.93, 23)[None, :, None]
        stations = ps[:, :1] + delta[:, None] * at - self.origin
        cols = []
        for band in self.smooth:
            centre = field._sample(band, stations)
            for width in (0.31, 0.78, 1.30):
                shift = n[:, None] * width / g
                left = field._sample(band, stations + shift)
                right = field._sample(band, stations - shift)
                cross = left - right
                crest = centre - (left + right) / 2
                cols.extend(
                    [
                        abs(cross.mean(1)),
                        np.quantile(abs(cross), 0.3, axis=1),
                        np.mean(abs(cross), 1),
                        abs(np.sign(cross).mean(1)),
                        crest.mean(1),
                        np.mean(abs(crest), 1),
                        np.mean(abs(np.diff(centre, axis=1)), axis=1),
                    ]
                )
        for band in (self.channels[:, :, 1], self.channels[:, :, 2]):
            change = field._sample(band, stations + n[:, None] * 0.70 / g) - field._sample(
                band, stations - n[:, None] * 0.70 / g
            )
            cols.extend([abs(change.mean(1)), np.mean(abs(change), 1)])
        # Tolerate eave displacement; keep separate distances to reflex and convex corners.
        for nodes in (self.convex, self.concave, self.interior):
            d = (
                np.linalg.norm(ps[:, :, None] - nodes, axis=3).min(2) * g
                if len(nodes)
                else np.full((len(ps), 2), 18.0)
            )
            d = np.sort(np.minimum(18, d), axis=1)
            cols.extend([np.log1p(d[:, 0]), np.log1p(d[:, 1])])
        for pool in (self.raw, self.skeleton):
            if not len(pool):
                cols.extend([np.zeros(len(ps))] * 3)
                continue
            vec = pool[:, 1] - pool[:, 0]
            v = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)
            off = pool.mean(1)[None] - ps.mean(1)[:, None]
            gap = abs(np.sum(off * n[:, None], 2)) * g
            agree = abs(u @ v.T)
            proj = np.einsum("nd,nmjd->nmj", u, pool[None] - ps[:, :1, None, :])
            overlap = np.maximum(
                0, np.minimum(proj.max(2), length[:, None]) - np.maximum(proj.min(2), 0)
            )
            coverage = overlap / np.maximum(length[:, None], 1e-8)
            parallel = np.clip((agree - 0.965) / 0.035, 0, 1)
            near = parallel * np.exp(-0.5 * (gap / 0.37) ** 2)
            cols.extend(
                [
                    (coverage * near).max(1),
                    np.minimum(3, (coverage * near).sum(1)),
                    (coverage * parallel * np.exp(-0.5 * ((gap - 1.0) / 0.34) ** 2)).max(1),
                ]
            )
        return np.column_stack(cols).astype(np.float32)


def pack_paths(paths, g):
    paths = np.array(paths, float).reshape(-1, 2, 2)
    if not len(paths):
        return paths
    return branches._unique(paths, np.zeros(len(paths)), g)[0]


def decode(prior, paths, prob, quality, g, policy, route):
    """Resolve inherited and newly proposed folds together. One physical crest gets one line."""
    if not len(paths):
        return []
    if not prior and route in (
        "single continuous surface",
        "panel-covered surface",
        "low-slope",
        "insufficient imagery",
    ):
        return []
    old = len(prior)
    types = prob[:, 1:].copy()
    kinds = types.argmax(1)
    confidence = types[np.arange(len(paths)), kinds]
    merits = confidence * (0.50 + 0.50 * np.clip(quality, 0, 1))
    for i, line in enumerate(prior):
        orig = KINDS.index(line["kind"])
        best = kinds[i]
        if types[i, best] < max(0.50, types[i, orig] * 2.0):
            kinds[i] = orig
        merits[i] = (
            types[i, kinds[i]] * (0.50 + 0.50 * np.clip(quality[i], 0, 1)) + policy["priorBonus"]
        )
    keep = np.ones(len(paths), bool)
    keep[:old] = merits[:old] >= policy["retain"]
    keep[old:] = merits[old:] >= np.take(policy["minNew"], kinds[old:])
    order = np.flatnonzero(keep)
    order = order[np.argsort(-merits[order], kind="stable")]
    accepted = []
    drawn = []
    new = 0
    for i in order:
        if i >= old and new >= policy["limit"]:
            continue
        p = paths[i]
        if any(junctions.conflicts(p, paths[j], g) for j in accepted):
            continue
        accepted.append(i)
        new += int(i >= old)
        drawn.append(
            dict(
                kind=KINDS[kinds[i]],
                points=p.round(5).tolist(),
                source="inherited" if i < old else "native crease",
                score=round(float(merits[i]), 5),
            )
        )
    return drawn
