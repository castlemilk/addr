"""Build a continuous, pitched roof from intersecting planar wings in local metres."""

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import polygonize

from .roof_segment_model import face_data, fold_spans


def controlling(values, wings):
    """Each wing falls away from its crest. Joined wings take the upper surface."""
    minima = np.stack([values[:, wing].min(1) for wing in wings], axis=1)
    owner = minima.argmax(1)
    selected = np.empty(len(owner), dtype=int)
    for k, wing in enumerate(wings):
        take = owner == k
        if take.any():
            selected[take] = np.asarray(wing)[values[take][:, wing].argmin(1)]
    return selected


def polygon_parts(geometry):
    if geometry.geom_type == "Polygon":
        if not geometry.is_empty:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from polygon_parts(part)


def partition(roof, planes, wings):
    """Node only equality lines on which the controlling roof plane can change."""
    border = shapely.set_precision(roof, 1e-6)
    center = np.asarray(border.centroid.coords[0])
    radius = np.linalg.norm(np.subtract(border.bounds[2:], border.bounds[:2])) + 1
    cuts = [border.boundary]
    ids = sorted(set().union(*wings))
    for ix, i in enumerate(ids):
        for j in ids[ix + 1 :]:
            delta = planes[i] - planes[j]
            norm = np.linalg.norm(delta[:2])
            if norm < 1e-7:
                continue
            normal = delta[:2] / norm
            offset = (center @ delta[:2] + delta[2]) / norm
            if abs(offset) >= radius:
                continue
            start = center - offset * normal
            tangent = np.array([-normal[1], normal[0]])
            others = planes - planes[i]
            den = others[:, :2] @ tangent
            mask = abs(den) > 1e-7
            hits = -(others[mask, :2] @ start + others[mask, 2]) / den[mask]
            ts = np.unique(np.r_[[-radius, radius], hits[(hits > -radius) & (hits < radius)]])
            mids = (ts[:-1] + ts[1:]) / 2
            samples = start + mids[:, None] * tangent
            # Plane order relative to i can change only at the triple intersections above.
            z = samples @ planes[:, :2].T + planes[:, 2]
            eps = min(1e-5, radius * 1e-8)
            sides = [
                controlling(z + side * eps * (planes[:, :2] @ normal), wings) for side in (-1, 1)
            ]
            if np.any(((sides[0] == i) & (sides[1] == j)) | ((sides[0] == j) & (sides[1] == i))):
                cuts.append(LineString((start - tangent * radius, start + tangent * radius)))
    cells = [
        p
        for p in polygonize(shapely.union_all(cuts, grid_size=1e-6))
        if border.covers(p.representative_point())
    ]
    if not cells:
        return []
    xy = np.array([p.representative_point().coords[0] for p in cells])
    ids = controlling(xy @ planes[:, :2].T + planes[:, 2], wings)
    parts = []
    for index in np.unique(ids):
        region = shapely.union_all(
            [p for p, k in zip(cells, ids, strict=True) if k == index], grid_size=1e-6
        )
        parts.extend((int(index), p) for p in polygon_parts(region) if p.area > 1e-9)
    return parts


def drawing(roof, planes, wings, origin, g):
    parts = partition(roof, planes, wings)
    if not parts:
        raise ValueError("Roof has no interior")
    faces = [p for _, p in parts]
    ids = [i for i, _ in parts]
    lines, seams, nodes = [], [], {}
    for i, j, p in fold_spans(faces, 1.0):
        a, b = p
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]])
        m = (a + b) / 2
        # Probe inside the incident face, including narrow returns near triple joins.
        if not faces[i].covers(Point(m + n * min(0.0001, np.linalg.norm(b - a) * 0.001))):
            n = -n
        first, second = planes[ids[i]], planes[ids[j]]
        grad = (first[:2] @ n, -second[:2] @ n)
        grade = abs(first[:2] @ u)
        if min(grad) > 0.035:
            kind = "valley"
        elif max(grad) < -0.035:
            kind = "hip" if grade > 0.10 else "ridge"
        else:
            kind = "pitch-change"
        points = (p / g + origin).round(6).tolist()
        attr = dict(
            id=f"join-{i + 1}-{j + 1}-{len(lines) + len(seams) + 1}",
            kind=kind,
            points=points,
            faces=[f"face-{i + 1}", f"face-{j + 1}"],
            score=1.0,
        )
        if kind == "pitch-change":
            seams.append(attr)
        else:
            lines.append(attr)
        for q, other in ((a, b), (b, a)):
            key = tuple(np.round(q, 5))
            nodes.setdefault(key, []).append((kind, (other - q) @ first[:2]))
    peaks = []
    for key, adj in nodes.items():
        if (
            any(k in ("ridge", "hip") for k, _ in adj)
            and max(v for _, v in adj) <= 0.025
            and (len(adj) > 1 or roof.boundary.distance(Point(key)) < 0.002)
        ):
            peaks.append(
                dict(
                    id=f"apex-{len(peaks) + 1}",
                    point=(np.array(key) / g + origin).round(6).tolist(),
                    score=1.0,
                )
            )
    records = []
    for n, (k, part) in enumerate(parts):
        data = face_data(part, n, 1.0)
        data["ring"] = (np.asarray(part.exterior.coords[:-1]) / g + origin).round(6).tolist()
        data["holes"] = [
            (np.asarray(r.coords[:-1]) / g + origin).round(6).tolist() for r in part.interiors
        ]
        data["slopeDeg"] = round(float(np.degrees(np.arctan(np.linalg.norm(planes[k, :2])))), 2)
        records.append(data)
    return dict(lines=lines, roofFaces=records, apexes=peaks, visibleSeams=seams)
