"""Check a prospective valley against its eave return, adjacent slopes and other dormer arm."""

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon

from . import missing_valleys as raw
from .direct_valley_inference import receivers, sample
from .roof_segment_model import fold_spans

field = raw.field
edge = raw.edge


def normals(lines):
    diff = lines[:, 1] - lines[:, 0]
    length = np.linalg.norm(diff, axis=1).clip(1e-5)
    u = diff / length[:, None]
    return u, np.stack([-u[:, 1], u[:, 0]], axis=1), length


def extra(roof, g, base, options, previous_options):
    """Mirror an independently detected wing, recover face walls and stop an overshoot at a fold."""
    original = np.array([q["points"] for q in base["lines"]], float).reshape(-1, 2, 2)
    ridges = np.array([q["points"] for q in base["lines"] if q["kind"] == "ridge"], float).reshape(
        -1, 2, 2
    )
    seeds = [q["points"] for q in base["lines"] if q["kind"] == "valley"] + [
        q["points"] for q in options if q["source"] == "centre"
    ][:32]
    seeds = np.array(seeds).reshape(-1, 2, 2)
    faces = [Polygon(q["ring"], q["holes"]) for q in base["roofFaces"]]
    new = [(p, "face wall") for _, _, p in fold_spans(faces, g)]
    for axis in ridges:
        for hinge, other in (axis, axis[::-1]):
            direction = other - hinge
            direction /= max(0.01, np.linalg.norm(direction))
            for source, target in np.concatenate([seeds, seeds[:, ::-1]]):
                if np.linalg.norm(hinge - source) * g > 0.75:
                    continue
                arm = target - source
                cosine = arm @ direction / max(0.001, np.linalg.norm(arm))
                if not 0.20 < abs(cosine) < 0.94:
                    continue
                reflected = hinge + 2 * (arm @ direction) * direction - arm
                new.append((np.array([hinge, reflected]), "opposite wing"))
    if len(original):
        for p in np.asarray(previous_options, float).reshape(-1, 2, 2):
            v = p[1] - p[0]
            other = original[:, 1] - original[:, 0]
            dv = edge.cross(v, other)
            safe = np.where(abs(dv) > 1e-6, dv, 1)
            t = edge.cross(original[:, 0] - p[0], other) / safe
            s = edge.cross(original[:, 0] - p[0], v) / safe
            ts = np.sort(t[(abs(dv) > 1e-6) & (t > 0.1) & (t < 0.9) & (s > 0.045) & (s < 0.955)])
            if len(ts):
                pts = p[0] + np.r_[0, ts, 1][:, None] * v
                new.extend(
                    (np.array([a, b]), "stop at fold")
                    for a, b in zip(pts[:-1], pts[1:], strict=True)
                )
    if not new:
        return []
    p = np.array([q[0] for q in new])
    legal = (
        (np.linalg.norm(p[:, 1] - p[:, 0], axis=1) * g >= 1.0)
        & ~raw.pairwise(p, original, g).any(1)
        & (edge.affinity(p, original, g)[0][:, 3] == 0)
    )
    all_keys = {
        tuple(sorted(map(tuple, np.rint(np.asarray(q["points"]) * g / 0.14).astype(int))))
        for q in options
    }
    within = roof.buffer(0.025 / g)
    out = []
    for i in np.flatnonzero(legal):
        k = tuple(sorted(map(tuple, np.rint(p[i] * g / 0.14).astype(int))))
        if k not in all_keys and within.covers(LineString(p[i])):
            all_keys.add(k)
            out.append(dict(points=p[i].tolist(), source=new[i][1]))
    return out


def shading(grey, points, offset, gm):
    u, n, _ = normals(points)
    sts = (
        points[:, :1]
        + (points[:, 1] - points[:, 0])[:, None] * np.linspace(0.13, 0.87, 9)[None, :, None]
    )
    a = sample(grey, sts + n[:, None] * offset / gm)
    b = sample(grey, sts - n[:, None] * offset / gm)
    return a - b, (a + b) / 2 - sample(grey, sts)


def scratch(photo, roof, g):
    blocks = list(field.windows(photo, roof, g))
    chips = np.stack([q[0] for q in blocks])
    origins = np.stack([q[1] for q in blocks])
    heads, grades = field.infer(chips, raw.NETWORK)
    whole, origin, step = edge.roof_chip(photo, roof, g)
    return chips, origins, blocks[0][2], heads, grades, whole, origin, step


def features(photo, roof, g, base, lines, context=None):
    p = np.asarray(lines, float).reshape(-1, 2, 2)
    if not len(p):
        return np.empty((0, 0), np.float32)
    if context is None:
        context = scratch(photo, roof, g)
    chips, origins, step, heads, grades, whole, origin, sz = context
    u, n, length = normals(p)
    x = [length * g, np.full(len(p), roof.area * g * g)]
    rim = edge.rim_segments(roof)
    ridges = np.array([q["points"] for q in base["lines"] if q["kind"] == "ridge"], float).reshape(
        -1, 2, 2
    )
    hips = np.array([q["points"] for q in base["lines"] if q["kind"] == "hip"], float).reshape(
        -1, 2, 2
    )
    valleys = np.array(
        [q["points"] for q in base["lines"] if q["kind"] == "valley"], float
    ).reshape(-1, 2, 2)
    for group in (rim, ridges, hips, valleys):
        if len(group):
            v, _, _ = normals(group)
            delta = p[:, :, None, :] - group[None, None, :, 0]
            along = np.clip(
                (delta * v).sum(3), 0, np.linalg.norm(group[:, 1] - group[:, 0], axis=1)
            )
            near = np.linalg.norm(delta - along[:, :, :, None] * v, axis=3) * g
            corner = (
                np.minimum(
                    np.linalg.norm(delta, axis=3),
                    np.linalg.norm(p[:, :, None, :] - group[None, None, :, 1], axis=3),
                )
                * g
            )
            closest = near.min(2)
            tips = corner.min(2)
            cosine = abs(u @ v.T)
            joint = np.exp(-((np.minimum(corner.min(1), 4) / 0.65) ** 2)) * np.exp(
                -(((cosine - 0.70) / 0.26) ** 2)
            )
            x.extend([closest.min(1), closest.max(1), tips.min(1), tips.max(1), joint.max(1)])
        else:
            x.extend([np.full(len(p), 15.0)] * 4 + [np.zeros(len(p))])
    turns = receivers(roof, g)
    if turns:
        pos = np.array([q[0] for q in turns])
        direction = np.array([q[1] for q in turns])
        gap = np.linalg.norm(p[:, :, None] - pos, axis=3) * g
        ang = np.stack([u @ direction.T, -u @ direction.T], 1)
        close = np.exp(-(np.minimum(gap, 5) ** 2) / (2 * 0.42**2))
        x.extend([np.max(close * ang.clip(0) ** pw, axis=(1, 2)) for pw in (2, 8, 24)])
        x.append(np.max(np.where(gap < 0.6, ang, 0), axis=(1, 2)))
    else:
        x.extend([np.zeros(len(p))] * 4)
    # Estimate the local light direction from ridge and hip contrast on this roof.
    # A concave join reverses that signed step. Shadows and solar modules often fail it.
    grey = cv2.cvtColor(whole[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    local = (p - origin) / sz
    crests = np.concatenate([ridges, hips])
    for offset in (0.42, 1.05, 1.70):
        observed, trough = shading(grey, local, offset, g * sz)
        direction = np.zeros(2)
        fit = 0.0
        if len(crests):
            _, normal, dist = normals(crests)
            dj, _ = shading(grey, (crests - origin) / sz, offset, g * sz)
            measured = np.median(dj, axis=1).clip(-0.40, 0.40)
            w = (dist * g).clip(0, 7) / (1 + np.std(dj, 1) * 9)
            mat = normal.T @ (w[:, None] * normal) + np.eye(2) * 2
            direction = np.linalg.solve(mat, normal.T @ (w * measured))
            fit = np.mean(abs(normal @ direction - measured))
        expected = -(n @ direction)
        sign = observed * np.sign(expected)[:, None]
        x.extend(
            [
                abs(expected),
                sign.mean(1),
                np.quantile(sign, 0.20, axis=1),
                np.mean(sign > 0, axis=1),
                np.full(len(p), fit),
                observed.std(1),
                abs(trough).mean(1),
                trough.mean(1),
            ]
        )
    best = np.linalg.norm(
        p.mean(1)[:, None] - (origins + (field.SIDE - 1) * step / 2), axis=2
    ).argmin(1)
    v = np.zeros((len(p), 35), np.float32)
    for j in np.unique(best):
        idx = best == j
        v[idx] = raw.visual_samples((p[idx] - origins[j]) / step, heads[j], grades[j], chips[j])
    check = raw.sections.probabilities(whole, local, g * sz, edge.VERIFIER)
    return np.column_stack([*x, v, check]).clip(-1000, 1000).astype(np.float32)
