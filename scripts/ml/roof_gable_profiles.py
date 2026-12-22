"""Measure cross sections along straight roof seams on the original aerial and registered heights."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import Polygon

from . import measured_valley_branches as terrain


class RoofProfile:
    def __init__(self, image, roof, g, surface=None):
        self.g = g
        lo = np.floor(np.array(roof.bounds[:2]) - 4 / g).astype(int)
        hi = np.ceil(np.array(roof.bounds[2:]) + 4 / g).astype(int)
        self.origin = lo
        self.photo = np.asarray(image.crop((*lo, *hi)).convert("L"), np.float32) / 255
        self.height = None
        if surface is not None:
            grid, origin, cell = surface[:3]
            corners = (np.array(roof.bounds).reshape(2, 2) - origin) * g / cell
            if (corners[0] >= -0.5).all() and (
                corners[1] <= np.array(grid.shape[::-1]) - 0.5
            ).all():
                patch = terrain.roof_patch(grid, roof, g, np.asarray(origin), cell)
                if patch is not None:
                    self.height, self.mask, self.ref = patch
                    self.cell = cell

    def stations(self, p):
        """Give each independently measured section one vote, regardless of upsampling."""
        a, b = np.asarray(p, float)
        length = np.linalg.norm(b - a) * self.g
        steps = max(2, int(np.ceil(length / 0.20)) + 1)
        along = (b - a) * self.g / max(length, 1e-8)
        return np.linspace(a, b, steps), np.tile(along, (steps, 1))

    def features(self, points, along):
        normal = np.column_stack((-along[:, 1], along[:, 0]))
        xy = points - self.origin

        def aperture(t, n):
            return terrain.sample(self.photo, xy + (along * t + normal * n) / self.g)

        centre = aperture(0, 0)
        optical = []
        for radius in (0.36, 0.7, 1.25):
            left, right = aperture(0, -radius), aperture(0, radius)
            ahead, behind = aperture(radius, 0), aperture(-radius, 0)
            contrast = left + right - 2 * centre
            optical.extend(
                [
                    np.minimum(left, right) - centre,
                    np.maximum(left, right) - centre,
                    contrast,
                    abs(left - right),
                    abs(ahead - behind),
                    abs(ahead + behind - 2 * centre),
                ]
            )
            cross = [
                aperture(t, radius) + aperture(t, -radius) - 2 * aperture(t, 0) for t in (-0.4, 0.4)
            ]
            optical.extend([np.minimum(*cross), np.maximum(*cross), abs(cross[0] - cross[1])])
        rgb = np.column_stack(optical).astype("f4")
        if self.height is None:
            return rgb, None, None
        xy = (points - self.ref) * self.g / self.cell

        def level(t, n):
            return terrain.sample(self.height, xy + (along * t + normal * n) / self.cell)

        centre = level(0, 0)
        section = []
        for radius in (0.55, 1.0, 1.55):
            left, right = (
                (level(0, -radius) - centre) / radius,
                (level(0, radius) - centre) / radius,
            )
            ahead, behind = level(radius, 0), level(-radius, 0)
            section.extend(
                [
                    np.minimum(left, right),
                    np.maximum(left, right),
                    left + right,
                    abs(left - right),
                    abs(ahead - behind) / (2 * radius),
                    abs(ahead + behind - 2 * centre) / radius,
                ]
            )
            if radius == 1.0:
                rise = np.minimum(left, right)
        return rgb, np.column_stack([rgb, *section]).astype("f4"), rise


def topology(graph, line, g):
    p = np.asarray(line["points"])
    joins = []
    for other in graph["lines"]:
        if other["id"] == line["id"] or not set(other.get("faces", [])) & set(
            line.get("faces", [])
        ):
            continue
        b = np.asarray(other["points"])
        distance = np.linalg.norm(p[:, None] - b, axis=2)
        i, j = np.unravel_index(distance.argmin(), distance.shape)
        if distance[i, j] * g > max(0.30, g):
            continue
        u, v = p[1 - i] - p[i], b[1 - j] - b[j]
        angle = np.degrees(
            np.arccos(np.clip(u @ v / max(1e-10, np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))
        )
        joins.append((int(i), float(angle), other))
    return joins


def certified_run(scores, rise, length, gate):
    """End the crease at a sustained loss of two-sided pitch; interpolate the zero crossing."""
    x = np.linspace(0, length, len(scores))
    spacing = x[1]
    p = gaussian_filter1d(scores, max(0.4, 0.20 / spacing), mode="nearest")
    # A one-metre cross-section catches a plane falling away beyond a small gable.
    # The learned score rejects a V caused by vegetation, an edge step or a flat painted stripe.
    evidence = (
        p - gate
        if rise is None
        else np.minimum(p - gate, gaussian_filter1d(rise, max(0.4, 0.17 / spacing), mode="nearest"))
    )
    candidates = list(terrain.runs(evidence >= 0))
    if not candidates:
        return None
    a, b = max(candidates, key=lambda ab: (ab[1] - ab[0], p[slice(*ab)].sum()))

    def limit(j, k):
        if k < 0 or k >= len(x):
            return float(x[j])
        return float(x[j] + (x[k] - x[j]) * evidence[j] / (evidence[j] - evidence[k]))

    return limit(a, a - 1), limit(b - 1, b)


def adjacent_seams(graph, g):
    """Only existing straight boundaries belonging to two closed roof faces can acquire a label."""
    from .roof_segment_model import fold_spans

    faces = graph["roofFaces"]
    known = [np.asarray(q["points"]) for q in graph["lines"]]
    for i, j, p in fold_spans([Polygon(f["ring"], f["holes"]) for f in faces], g):
        if np.linalg.norm(p[1] - p[0]) * g < 1.15:
            continue
        # Earlier roles already occupy this edge. Partial overlap is checked again at admission.
        if any(
            min(np.max(np.linalg.norm(p - q, axis=1)), np.max(np.linalg.norm(p - q[::-1], axis=1)))
            * g
            <= 0.12
            for q in known
        ):
            continue
        yield dict(
            id=f"gable-seam-{i}-{j}-{len(known)}",
            faces=[faces[i]["id"], faces[j]["id"]],
            kind="valley",
            points=p.tolist(),
        )
        known.append(p)
