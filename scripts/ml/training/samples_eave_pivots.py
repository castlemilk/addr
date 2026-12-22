"""Synthetic boundary damage on separate roofs. All pixels remain original."""

import hashlib

import numpy as np
from shapely import Polygon
from shapely.affinity import translate

from ..roof_corner_anchors import spans


def damaged(p, g, seed):
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:12], 16))
    yield "intact", p
    v, t, n, d = spans(p)
    angle = rng.uniform(0, 2 * np.pi)
    yield (
        "shift",
        translate(p, *(np.array([np.sin(angle), np.cos(angle)]) * rng.uniform(0.46, 1.65) / g)),
    )
    for kind in ("tilt", "pair", "extra", "missing", "cut", "step"):
        for i in rng.permutation(len(v)):
            if d[i] * g < 2.1:
                continue
            u = np.roll(v, -i, 0)
            a, b = u[:2]
            if kind in ("tilt", "pair"):
                # Offset each corner along its return. Some eaves also slip sideways.
                x, y = rng.uniform(-1.46, 1.46, 2)
                if abs(x) + abs(y) < 0.65:
                    continue
                u[0] += x * t[i - 1] / g
                u[1] += y * t[(i + 1) % len(t)] / g
                if kind == "pair":
                    u[:2] += rng.uniform(-0.85, 0.85, (2, 1)) * t[i] / g
            elif kind == "extra":
                r = (
                    a
                    + (b - a) * rng.uniform(0.2, 0.8)
                    + n[i] * rng.choice([-1, 1]) * rng.uniform(0.5, 1.62) / g
                )
                u = np.vstack([a, r, u[1:]])
            elif kind == "missing":
                if len(v) < 5:
                    continue
                u = u[1:]
            elif kind == "step":
                if d[i] * g < 4.0:
                    continue
                z = n[i] * rng.choice([-1, 1]) * rng.uniform(0.5, 1.62) / g
                h = a + (b - a) * rng.uniform(0.23, 0.74)
                u = np.vstack([a, h, h + z, b + z, u[2:]])
            else:
                # Partially hidden corner with noisy vegetation breaks on the diagonal.
                if min(d[i], d[i - 1]) * g < 1.65 or abs(t[i] @ t[i - 1]) > 0.26:
                    continue
                left = a - t[i - 1] * min(d[i - 1] * 0.5, rng.uniform(0.9, 2.62) / g)
                right = a + t[i] * min(d[i] * 0.5, rng.uniform(0.9, 2.62) / g)
                mid = (
                    left
                    + (right - left) * rng.uniform(0.35, 0.68)
                    + n[i] * rng.uniform(-0.43, 0.29) / g
                )
                u = np.vstack([left, mid, right, u[1:]])
            q = Polygon(u, p.interiors)
            if (
                q.is_valid
                and 0.8 < q.area / p.area < 1.21
                and 0.39 < q.hausdorff_distance(p) * g < 2.4
            ):
                yield kind, q
                break
