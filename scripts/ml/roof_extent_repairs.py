"""Rescue whole footprints. Only input coordinates, photographs and scale enter prediction."""

import math

import cv2
import numpy as np
import torch
from shapely import Polygon

from . import roof_whole_eaves as net


def parts(q):
    if q.geom_type == "Polygon" and not q.is_empty:
        yield q
    elif hasattr(q, "geoms"):
        for s in q.geoms:
            yield from parts(s)


def mask(q, shape):
    out = np.zeros(shape[:2], np.uint8)

    def draw(r, value):
        cv2.fillPoly(out, [np.rint(np.asarray(r.coords) * 16).astype("i")], value, shift=4)

    draw(q.exterior, 1)
    for r in q.interiors:
        draw(r, 0)
    return out


def inputs(p, rgb):
    a = mask(p, rgb.shape)
    m = net.window(a)
    seed = cv2.warpAffine(a, m, (net.SIZE, net.SIZE), flags=cv2.INTER_NEAREST)
    return net.features(net.warp(rgb, m), seed), m


@torch.inference_mode()
def segment(model, batch):
    data = [inputs(*t) for t in batch]
    x = torch.from_numpy(np.stack([z[0] for z in data])).to(next(model.parameters()).device)
    # Rotation and reflection produce a per-pixel estimate of disagreement.
    views = []
    for k in range(4):
        pred = model(torch.rot90(x, k, (-2, -1)))
        views.append(torch.rot90(pred[:, 0].sigmoid(), -k, (-2, -1)))
    v = torch.stack(views, 0)
    fields = torch.stack([v.mean(0), v.std(0)], -1).cpu().numpy()
    return [
        net.restore(f, m, rgb.shape)
        for f, (_, m), (_, rgb) in zip(fields, data, batch, strict=True)
    ]


def silhouette(p, prob, g):
    binary = (prob > 0.5).astype("uint8")
    ctr = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    candidates = []
    for contour in sorted(ctr, key=cv2.contourArea, reverse=True)[:4]:
        curve = cv2.approxPolyDP(contour, max(1.3, 0.21 / g), True).reshape(-1, 2)
        if len(curve) < 3:
            continue
        geom = Polygon(curve)
        if not geom.is_valid:
            geom = geom.buffer(0)
        candidates.extend(parts(geom))
    if not candidates:
        return p
    best = max(candidates, key=lambda q: p.intersection(q).area)
    if best.intersection(p).area < 0.55 * p.area or best.area > 2.2 * p.area:
        return p
    return best


def length(a):
    return np.linalg.norm(a, axis=-1)


def runs(p, g):
    """Extend existing eaves across bites, without using an image bounding box."""
    a = np.asarray(p.exterior.coords)[:-1]
    d = np.roll(a, -1, axis=0) - a
    L = length(d)
    u = d / np.maximum(1e-9, L[:, None])
    for i in np.flatnonzero(L * g >= 1.4):
        for skip in range(2, min(8, len(a) - 1)):
            j = (i + skip) % len(a)
            if L[j] * g < 1.1 or abs(u[i] @ u[j]) > 0.27:
                continue
            b = a[(i + 1) % len(a)]
            t, s = np.linalg.solve(np.stack([u[i], u[j]], 1), a[j] - b)
            if min(t, s) * g < 0.22 or max(t, s) * g > 6:
                continue
            if t > 2.5 * L[i] or s > 2.5 * L[j]:
                continue
            pts = np.vstack([a[(i + np.arange(1, skip + 1)) % len(a)], b + t * u[i]])
            q = Polygon(pts)
            if q.is_valid and q.area > 0.32 / (g * g) and p.intersection(q).area < 0.001 * q.area:
                yield q


def project_edge(p, g, field):
    """Recover a clipped corner by continuing the side walls to the perpendicular eave."""
    a = np.asarray(p.exterior.coords)[:-1]
    d = np.roll(a, -1, axis=0) - a
    L = length(d)
    u = d / np.maximum(1e-9, L[:, None])
    prob = field[:, :, 0]
    for i in np.flatnonzero(L * g > 1):
        h = (i - 1) % len(a)
        j = (i + 1) % len(a)
        if min(L[h], L[j]) * g < 1.2 or abs(u[h] @ u[j]) < 0.965 or abs(u[h] @ u[i]) > 0.23:
            continue
        v = u[h] - u[j]
        v /= max(length(v), 1e-8)
        edge = a[i] + np.linspace(0.13, 0.87, 17)[:, None] * d[i]
        delta = np.arange(0.1, min(8, math.sqrt(p.area) * g * 0.58), 0.10)
        if len(delta) < 5:
            continue
        xy = (edge[None, :, :] + v * delta[:, None, None] / g).astype("f4")
        profile = cv2.remap(prob, xy, None, cv2.INTER_LINEAR).mean(1)
        end = np.flatnonzero(profile < 0.5)
        if not len(end) or end[0] < 4:
            continue
        vec = v * delta[end[0]] / g
        q = Polygon([a[i], a[j], a[j] + vec, a[i] + vec])
        if q.is_valid and p.intersection(q).area < q.area * 0.01:
            yield q


def propose(p, q, g, field):
    for sign, geom in [(1, q - p), (-1, p - q)]:
        for piece in parts(geom):
            if piece.area * g * g > 0.28:
                yield sign, piece, "mask"
    for geom in runs(p, g):
        yield 1, geom, "corner"
    for geom in project_edge(p, g, field):
        yield 1, geom, "eave"
    for geom in parts(p.convex_hull - p):
        if geom.area * g * g > 0.28:
            yield 1, geom, "chord"


def change(p, sign, blob):
    # Local union/difference must not create a detached island, a hole or a cut-through.
    q = p.union(blob) if sign > 0 else p.difference(blob)
    if q.geom_type != "Polygon" or not q.is_valid or q.is_empty:
        return None
    if len(q.interiors) != len(p.interiors) or q.area < 0.50 * p.area or q.area > 1.85 * p.area:
        return None
    return q


def describe(p, rgb, g, field):
    prob = field[:, :, 0]
    neural = silhouette(p, prob, g)
    a = mask(p, rgb.shape)
    contrast = cv2.GaussianBlur(rgb, (5, 5), 1).astype("f4")
    edge = np.maximum(
        length(cv2.Sobel(contrast, -1, 1, 0)), length(cv2.Sobel(contrast, -1, 0, 1))
    )
    diag = cv2.distanceTransform(a, cv2.DIST_L2, 3) + cv2.distanceTransform(1 - a, cv2.DIST_L2, 3)
    items = []
    for sign, blob, kind in propose(p, neural, g, field):
        if (
            blob.area * g * g < 0.3
            or blob.area > 0.65 * p.area
            or blob.length**2 > 350 * blob.area
        ):
            continue
        ring = change(p, sign, blob)
        if ring is None:
            continue
        vals = mask(blob, rgb.shape)
        inner = (vals > 0) & (a == (sign < 0))
        if inner.sum() < 8:
            continue
        dist = diag[inner] * g
        if np.max(dist) < 0.34:
            continue
        val = prob[inner] if sign > 0 else 1 - prob[inner]
        err = field[:, :, 1][inner]
        tip = dist > dist.max() * 0.55
        rim = (cv2.dilate(vals, np.ones((3, 3), "uint8")) > 0) & (vals == 0)
        retained = rim & (a == (sign > 0))
        outer = rim & (a == (sign < 0))
        if retained.sum() < 2 or outer.sum() < 2:
            continue
        inside = contrast[retained].mean(0)
        outside = contrast[outer].mean(0)
        tone = contrast[inner].mean(0)
        vec = [
            sign,
            kind == "mask",
            kind == "chord",
            kind == "corner",
            kind == "eave",
            blob.area / p.area,
            blob.area * g * g,
            blob.area / blob.length**2,
            (ring.length - p.length) * g,
            ring.length / p.length,
            p.area / p.convex_hull.area,
            ring.area / ring.convex_hull.area,
            retained.sum() / outer.sum(),
            dist.max(),
            dist.mean(),
            val.mean(),
            val[tip].mean(),
            (val > 0.75).mean(),
            (val < 0.25).mean(),
            err.mean(),
            err[tip].mean(),
            val.std(),
            edge[outer].mean(),
            edge[retained].mean(),
            edge[inner].mean(),
            length(tone - inside),
            length(tone - outside),
            np.std(contrast[inner], axis=0).mean(),
            length(inside - outside),
        ]
        items.append((sign, blob, kind, np.asarray(vec, dtype="f4")))
    return neural, items


def decide(p, items, ratings, threshold):
    """A second proposal cannot erase or duplicate a decision already taken."""
    result = p
    actions = []
    taken = []
    for i in np.argsort(-np.asarray(ratings)):
        value = float(ratings[i])
        if value < threshold:
            break
        sign, blob, kind, _ = items[i]
        if any(t.intersection(blob).area > 0.01 * blob.area for t in taken):
            continue
        updated = change(result, sign, blob)
        if updated is None:
            continue
        result = updated
        actions.append([kind, int(sign), round(value, 4)])
        taken.append(blob)
        if len(actions) >= 3:
            break
    return result, actions


def capture(frame):
    m = np.array(frame["transform"])
    w, h = frame["size"]
    return Polygon(np.array([[0.0, 0.0], [0, h], [w, h], [w, 0]]) @ m[:, :2].T + m[:, 2])


def same_grid(a, b):
    """Match original pixels exactly before combining observations from a shared tile."""
    dx, dy = (np.asarray(b["origin"]) - a["origin"]).astype(int)
    x, y = a["rgb"], b["rgb"]
    left, t = max(0, dx), max(0, dy)
    r, h = min(x.shape[1], dx + y.shape[1]), min(x.shape[0], dy + y.shape[0])
    return (
        r - left >= 32
        and h - t >= 32
        and np.array_equal(x[t:h, left:r], y[t - dy : h - dy, left - dx : r - dx])
    )
