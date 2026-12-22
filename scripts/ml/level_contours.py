"""Find a missing local roof part while preserving all nonincident lines."""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely import Polygon, box

from .roof_corner_anchors import evidence, spans


@dataclass
class Offer:
    kind: str
    shape: Polygon
    delta: Polygon
    extra: list


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def continuations(p, g):
    """Extend two visible rays through a clipped corner or a stepped bite. No arbitrary translations."""
    v, t, n, d = spans(p)
    count = len(d)
    for i in range(count):
        if d[i] * g < 1.45:
            continue
        a = v[(i + 1) % count]
        for j in range(1, min(count - 2, 7)):
            k = (i + j + 1) % count
            if d[k] * g < 1.35:
                continue
            b = v[k]
            det = cross(t[i], t[k])
            if det < 0.93:
                continue
            x = cross(b - a, t[k]) / det
            y = cross(t[i], b - a) / det
            if min(x, y) * g < 0.23 or max(x, y) * g > 21:
                continue
            c = a + t[i] * x
            runs = np.roll(v, -i - 1, axis=0)
            shape = Polygon(np.vstack((a, c, runs[j:])), p.interiors)
            if not shape.is_valid:
                continue
            chain = runs[: j + 1]
            zig = np.diff(chain, axis=0)
            angles = np.maximum(abs(zig @ t[i]), abs(zig @ t[k])) / np.linalg.norm(
                zig, axis=1
            ).clip(0.01)
            yield "corner", shape, [j, float(angles.min()), min(d[i] / x, d[k] / y), det]


def straight(p, g):
    """Bridge a bite between visible collinear eaves without moving any other corner."""
    v, t, n, d = spans(p)
    for i in range(len(v)):
        if d[i] * g < 1:
            continue
        runs = np.roll(v, -i - 1, axis=0)
        for j in range(2, min(len(v) - 2, 8)):
            k = (i + 1 + j) % len(v)
            if d[k] * g < 1 or t[i] @ t[k] < 0.975:
                continue
            gap = runs[j] - runs[0]
            if not 0.65 < (gap @ t[i]) * g < 14 or abs(gap @ n[i]) * g > 0.34:
                continue
            q = Polygon(np.vstack((runs[0], runs[j:])), p.interiors)
            if q.is_valid:
                yield "eave", q, [j, 1.0, min(d[i], d[k]) / np.linalg.norm(gap), 1.0]


def adjacent(p, g, cache):
    """Grow from the actual shared interval. Limit proposals to one roof across one eave."""
    a, t, n, d = spans(p)
    for key in (0, 1):
        for heat, conf in zip(cache[f"p{key}"], cache[f"s{key}"], strict=True):
            if conf < 0.27:
                continue
            outlines, _ = cv2.findContours(
                (heat > 128).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not outlines:
                continue
            cnt = max(outlines, key=cv2.contourArea)
            if cv2.contourArea(cnt) * g * g < 2.0:
                continue
            points = cnt[:, 0].astype(float)
            sample = points[:: max(len(points) // 180, 1)]
            for i, L in enumerate(d):
                if L * g < 1.7:
                    continue
                v = sample - a[i]
                y = v @ n[i]
                if y.max() * g < 0.85 or y.min() * g > 0.37:
                    continue
                x = v @ t[i]
                ok = (y * g > 0.4) & (x * g >= -0.3) & ((x - L) * g <= 0.3)
                if ok.sum() < 2:
                    continue
                # Fit a rectangle to only the area beyond this edge. A distant fragment must not propose a bridge.
                outside = points - a[i]
                b = outside @ n[i]
                c = outside @ t[i]
                use = (b * g > 0.28) & (c * g >= -0.25) & ((c - L) * g <= 0.25)
                if use.sum() < 2:
                    continue
                lo, hi = np.quantile(c[use], [0.025, 0.975])
                depth = np.quantile(b[use], 0.965)
                if lo * g < 0.40:
                    lo = 0.0
                if (L - hi) * g < 0.4:
                    hi = L
                if (hi - lo) * g < 1.45 or not 0.7 < depth * g < 8:
                    continue
                # Check for support on both ends at the contact and along the new span.
                knots = np.linspace(0.08, 0.92, 9)
                xy = (
                    a[i]
                    + (lo + (hi - lo) * knots[:, None, None]) * t[i]
                    + (depth * knots[None, :, None]) * n[i]
                )
                samples = cv2.remap(heat, xy.astype("f"), None, cv2.INTER_LINEAR) / 255.0
                if samples.mean() < 0.61 or samples[:, 0].mean() < 0.55:
                    continue
                lft = a[i] + lo * t[i]
                right = a[i] + hi * t[i]
                extra = Polygon(
                    [
                        lft - n[i] * 0.12,
                        right - n[i] * 0.12,
                        right + n[i] * depth,
                        lft + n[i] * depth,
                    ]
                )
                q = p.union(extra)
                if q.geom_type != "Polygon" or q.interiors:
                    continue
                q = q.simplify(0.17, preserve_topology=True)
                yield (
                    ("cover" if key else "roof"),
                    q,
                    [0, float(samples.mean()), float(samples[:, 0].mean()), float(conf)],
                )


def offers(p, g, cache, size):
    frame = box(0, 0, size[0] - 1, size[1] - 1)
    done = set()
    for gen in (continuations(p, g), straight(p, g), adjacent(Polygon(p.exterior), g, cache)):
        for kind, q, e in gen:
            if p.interiors and not q.interiors:
                q = Polygon(q.exterior, p.interiors)
                if not q.is_valid:
                    continue
            area = (q.area - p.area) * g * g
            if not 0.28 < area < min(100, p.area * g * g * 0.61) or not frame.covers(q):
                continue
            delta = q - p
            parts = sorted(getattr(delta, "geoms", [delta]), key=lambda q: -q.area)
            if (
                not parts
                or parts[0].geom_type != "Polygon"
                or (delta.area - parts[0].area) * g * g > 0.03
                or (p - q).area * g * g > 0.00001
            ):
                continue
            patch = parts[0]
            if patch.is_empty or patch.interiors:
                continue
            signature = tuple(np.round(np.array(patch.bounds) * g * 5).astype(int)) + (
                round(area * 5),
            )
            if signature in done:
                continue
            done.add(signature)
            yield Offer(kind, q, patch, e)


def raster(p, x, y, w, h):
    img = np.zeros((h, w), np.uint8)
    cv2.fillPoly(img, [np.rint(np.array(p.exterior.coords) - [x, y]).astype("i")], 1)
    return img


def stats(features, where):
    s = features[where]
    if not len(s):
        return [0.0] * features.shape[2]
    return s.mean(0).tolist()


class Scene:
    def __init__(self, im, caches):
        self.im = im
        self.cache = caches
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype("f") / 255
        self.grad = cv2.magnitude(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1))
        self.hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)[:, :, 1] / 255.0
        self.veg = (
            im[:, :, 1].astype(float) - 0.5 * (im[:, :, 0].astype(float) + im[:, :, 2])
        ) > 13

    def field(self, p):
        ev = evidence(self.im, p, self.cache)
        # Keep the upper structure, cover probability, competing building and trees distinct.
        return np.dstack(
            [ev.signals[:, :, 3:], self.grad, self.hsv, self.veg, self.im.mean(2) / 255]
        ).astype("f"), ev.match


def describe(p, offer, g, scene, field):
    q = offer.shape
    patch = offer.delta
    data, match = field
    left, t, r, b = patch.bounds
    pad = int(0.96 / g)
    x, y = max(int(left) - pad, 0), max(int(t) - pad, 0)
    im = data[y : int(b) + pad, x : int(r) + pad]
    h, w = im.shape[:2]
    u = raster(p, x, y, w, h).astype(bool)
    v = raster(q, x, y, w, h).astype(bool)
    a = v & ~u

    def dil(z, metres=0.32):
        d = max(1, round(metres / g)) * 2 + 1
        return cv2.dilate(z.astype("uint8"), np.ones((d, d), "uint8")).astype(bool)

    inside = dil(a, 0.68) & u
    outside = dil(a, 0.68) & ~v
    contact = dil(u) & a
    tip = dil(~v) & a
    lower = dil(u, 0.76) & a
    z = im[a]
    if not len(z):
        return None
    geom = [float(offer.kind == k) for k in ("corner", "cover", "roof")] + offer.extra
    per = patch.length * g
    ar = patch.area * g**2
    geom += [
        ar,
        per,
        ar / max(per**2, 0.01),
        patch.area / p.area,
        patch.area / patch.convex_hull.area,
        match,
        (p.length - q.length) * g,
        len(p.exterior.coords) - len(q.exterior.coords),
    ]
    m = stats(im, a)
    u1 = stats(im, inside)
    o = stats(im, outside)
    inner = stats(im, contact)
    outer = stats(im, tip)
    # A strip of garden or hard shadow at the join must be visible to the classifier.
    near = dil(u, 0.20) & a
    last = ~dil(u, 0.48) & a
    rate = stats(im, near)
    tail = stats(im, last)
    other = stats(im, lower)
    green = np.maximum(im[:, :, 3], im[:, :, 6])
    roof = np.maximum(im[:, :, 0], im[:, :, 2])

    def ratio(mask):
        return float(mask[a].mean())

    features = geom + m + u1 + o + inner + outer + rate + tail + other + z.std(0).tolist()
    features += (
        np.subtract(m, o).tolist() + np.subtract(m, u1).tolist() + np.subtract(tail, rate).tolist()
    )
    features += [
        ratio(roof > 0.52),
        ratio((roof > 0.45) | (green > 0.48)),
        ratio((im[:, :, 1] > 0.5) & (roof < 0.35)),
        ratio(green > 0.46),
        ratio((im[:, :, 7] < 0.24) & (green < 0.3)),
        ratio(im[:, :, 7] > 0.65),
    ]
    return features


def generate(scene, p, g):
    opts = list(offers(p, g, scene.cache, scene.im.shape[1::-1]))
    if not opts:
        return []
    field = scene.field(p)
    return [(opt, x) for opt in opts if (x := describe(p, opt, g, scene, field)) is not None]
