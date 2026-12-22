"""Score at most one new branch per inward eave from its roof wings and native aerial seam."""

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient

from . import missing_valleys as raw
from .direct_valley_inference import sample
from .valley_branches import probabilities

edge = raw.edge
WEIGHTS = raw.CARD.with_name("missing-valley-returns-v37.npz")
ANGLES = np.deg2rad([0, -8, 8, -17, 17, -28, 28, -42, 42])
STEPS = np.array([1.65, 2.15, 2.75, 3.45, 4.3, 5.35, 6.7, 8.4, 10.5, 13.5])


def corners(poly, gm):
    simplified = orient(poly.simplify(0.16 / gm, preserve_topology=True), sign=1)
    for ring in (simplified.exterior, *simplified.interiors):
        p = np.array(ring.coords[:-1])
        s = np.roll(p, -1, axis=0) - p
        length = np.linalg.norm(s, axis=1)
        u = s / length[:, None].clip(0.001)
        prev = np.roll(u, 1, axis=0)
        turn = edge.cross(prev, u)
        for i in np.flatnonzero(
            (turn < -0.50) & (np.minimum(length, np.roll(length, 1)) * gm > 0.55)
        ):
            a = prev[i] - u[i]
            a /= max(0.001, np.linalg.norm(a))
            wings = sorted([length[i - 1] * gm, length[i] * gm])
            around = sorted([length[(i - 2) % len(p)] * gm, length[(i + 1) % len(p)] * gm])
            near = [turn[i - 1], turn[(i + 1) % len(p)]]
            yield (
                p[i],
                a,
                np.array(
                    [
                        *wings,
                        *around,
                        min(near),
                        max(near),
                        turn[i],
                        len(p),
                        poly.area * gm * gm,
                        poly.area / max(0.01, poly.convex_hull.area),
                        *sorted([abs(a @ u[i]), abs(a @ prev[i])]),
                    ]
                ),
            )


def distances_to_line(points, lines):
    if not len(lines):
        return np.full(len(points), 20.0)
    z = lines[:, 1] - lines[:, 0]
    v = points[:, None] - lines[None, :, 0]
    t = np.clip(np.einsum("ijk,jk->ij", v, z) / np.maximum(0.0001, (z**2).sum(1)), 0, 1)
    return np.linalg.norm(v - t[:, :, None] * z, axis=2).min(1)


def options(chip, poly, gm):
    entries = list(corners(poly, gm))
    if not entries:
        return [], np.empty((0, 0), np.float32)
    rim = edge.rim_segments(poly)
    opt, joints = edge.optical(chip, gm)
    grey = cv2.cvtColor(chip[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    simple, reflex, _, _ = edge.valley_branches._outline(poly, gm)
    arms = edge.valley_review_model.reflex_arms(
        edge.valley_branches._skeleton(simple, np.zeros(2), gm), reflex, gm
    )
    xs = []
    qs = []
    inside = poly.buffer(0.025 / gm)
    for group, (corner, axis, shape) in enumerate(entries):
        normal = np.array([-axis[1], axis[0]])
        rays = axis * np.cos(ANGLES[:, None]) + normal * np.sin(ANGLES[:, None])
        ends = list((corner + rays[:, None] * STEPS[None, :, None] / gm).reshape(-1, 2))
        near_arms = []
        for a, b in np.concatenate([arms, arms[:, ::-1]]):
            if np.linalg.norm(a - corner) * gm < 0.4:
                near_arms.append(b)
                ends.append(b)
        for p in joints:
            ray = p - corner
            ll = np.linalg.norm(ray)
            if 1.2 < ll * gm < 18 and ray @ axis / ll > 0.68:
                ends.append(p)
        for seg in opt:
            i = np.argmin(np.linalg.norm(seg - corner, axis=1))
            run = seg[1 - i] - seg[i]
            ll = np.linalg.norm(run)
            if ll > 0 and run @ axis / ll > 0.68 and np.linalg.norm(seg[i] - corner) * gm < 1.15:
                ends.extend((seg[1 - i], corner + run))
        p = np.array(ends)
        d = p - corner
        le = np.linalg.norm(d, axis=1)
        ok = (le * gm > 1.15) & (le * gm < 20)
        p = p[ok]
        d = d[ok]
        le = le[ok]
        if not len(p):
            continue
        uv = d / le[:, None]
        n = np.stack([-uv[:, 1], uv[:, 0]], 1)
        stations = corner + d[:, None] * np.linspace(0.06, 0.96, 11)[None, :, None]
        good = sample(chip[:, :, 3], stations).min(1) > 60
        good &= np.array([inside.covers(LineString([corner, z])) for z in p])
        seen = set()
        keep = []
        for j in np.flatnonzero(good):
            key = tuple(np.rint(p[j] * gm / 0.12))
            if key not in seen:
                seen.add(key)
                keep.append(j)
        if not keep:
            continue
        p, d, uv, n, le, stations = [z[keep] for z in (p, d, uv, n, le, stations)]
        line = np.stack([np.tile(corner, (len(p), 1)), p], 1)
        rayscore = edge.affinity(line, opt, gm)[0]
        support = edge.affinity(line, arms, gm)[0]
        x = [
            le * gm,
            uv @ axis,
            abs(uv @ normal),
            *(np.full(len(p), v) for v in shape),
            le * gm / max(1.0, shape[0]),
            le * gm / max(1.0, shape[1]),
            *rayscore.T,
            *support.T,
            distances_to_line(p, rim) * gm,
            distances_to_line(p, opt) * gm,
        ]
        for target in (np.array(joints).reshape(-1, 2), np.array(near_arms).reshape(-1, 2)):
            x.append(
                (np.linalg.norm(p[:, None] - target, axis=2).min(1) * gm).clip(0, 12)
                if len(target)
                else np.full(len(p), 12)
            )
        centre = sample(grey, stations)
        # The same tonal boundary should persist from the eave into the roof and change at the proposed upper stop.
        for band in (0.30, 0.64, 1.16):
            off = n[:, None] * band / gm
            left = sample(grey, stations + off)
            right = sample(grey, stations - off)
            diff = left - right
            peak = (left + right) / 2 - centre
            beyond = p[:, None] + uv[:, None] * np.arange(0.2, 1.5, 0.24)[None, :, None] / gm
            after = sample(grey, beyond + off) - sample(grey, beyond - off)
            x.extend(
                [
                    abs(diff.mean(1)),
                    np.mean(abs(diff), 1),
                    abs(diff[:, :4].mean(1)),
                    abs(diff[:, -4:].mean(1)),
                    diff.std(1),
                    peak.mean(1),
                    np.mean(abs(peak), 1),
                    np.quantile(abs(diff), 0.2, axis=1),
                    np.mean(abs(after), 1),
                    abs(diff.mean(1)) - abs(after.mean(1)),
                    left.std(1) + right.std(1),
                ]
            )
        xs.append(np.column_stack(x))
        qs.extend(dict(points=z.tolist(), anchor=group, source="eave return") for z in line)
    return qs, np.nan_to_num(np.vstack(xs)).astype(np.float32) if xs else np.empty(
        (0, 0), np.float32
    )


def probabilities_for(x, weights):
    if not len(x):
        return np.empty(0)

    def head(k):
        return probabilities(
            x, {n[len(k) + 1 :]: z for n, z in weights.items() if n.startswith(k + "_")}
        )

    return head("match") * (0.65 + 0.35 * head("full"))


def propose(photo, roof, g, base):
    chip, origin, step = edge.roof_chip(photo, roof, g)

    def local(r):
        return (np.array(r.coords) - origin) / step

    poly = Polygon(local(roof.exterior), [local(r) for r in roof.interiors])
    opts, x = options(chip, poly, g * step)
    with np.load(WEIGHTS, allow_pickle=False) as archive:
        s = probabilities_for(x, dict(archive))
    original = np.array([q["points"] for q in base["lines"]]).reshape(-1, 2, 2)
    valleys = np.array([q["points"] for q in base["lines"] if q["kind"] == "valley"]).reshape(-1, 2, 2)
    p = np.array([q["points"] for q in opts]).reshape(-1, 2, 2) * step + origin
    legal = ~raw.pairwise(p, original, g).any(1) & (edge.affinity(p, original, g)[0][:, 3] == 0)
    if len(valleys) and len(p):
        rays = p[:, 1] - p[:, 0]
        rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-6)
        for existing in (valleys, valleys[:, ::-1]):
            direction = existing[:, 1] - existing[:, 0]
            direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-6)
            nearby = np.linalg.norm(p[:, None, 0] - existing[None, :, 0], axis=2) * g < 0.48
            legal &= ~(nearby & (rays @ direction.T > np.cos(np.deg2rad(38)))).any(1)
    seen = set()
    rows = []
    for i in np.argsort(-s, kind="stable"):
        group = opts[i]["anchor"]
        if group in seen or not legal[i]:
            continue
        seen.add(group)
        rows.append(dict(points=p[i].tolist(), source="eave return", returnScore=float(s[i])))
    return rows
