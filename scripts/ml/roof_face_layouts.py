"""Compare plausible wing layouts against the photographed creases and learned slope field."""

import cv2
import numpy as np
from shapely.affinity import affine_transform
from shapely.errors import GEOSException
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from . import fold_retrace, roof_structure
from . import roof_face_network as net
from .direct_valley_inference import sample


class ImageEdges:
    def __init__(self, photo, roof, g):
        self.g = g
        self.origin = np.floor(roof.bounds[:2]).astype(int) - int(np.ceil(2 / g))
        end = np.ceil(roof.bounds[2:]).astype(int) + int(np.ceil(2 / g))
        self.gray = np.asarray(photo.crop((*self.origin, *end)).convert("L"), dtype=float)
        self.gray = cv2.GaussianBlur(self.gray, (0, 0), max(0.5, 0.13 / g))

        pts, features = fold_retrace.extract(photo, roof, g, fine=True)
        self.seams = []
        if len(pts):
            params, _ = fold_retrace._checkpoint()
            prob = fold_retrace.probabilities(features, params)
            for i, p in enumerate(pts):
                kind = int(np.argmax(prob[i, 1:])) + 1
                cert = float(prob[i, kind])
                if cert >= 0.48 and np.linalg.norm(p[1] - p[0]) * g >= 1.8:
                    self.seams.append(
                        dict(kind=fold_retrace.KINDS[kind], points=p.tolist(), score=cert)
                    )
            self.seams.sort(
                key=lambda r: -r["score"] * np.sqrt(np.linalg.norm(np.subtract(*r["points"])))
            )
            self.seams = self.seams[:22]

    def matches(self, spans):
        if not self.seams:
            return np.zeros((len(spans), 3))
        q = np.asarray([s["points"] for s in self.seams])
        v = q[:, 1] - q[:, 0]
        size = np.linalg.norm(v, axis=1)
        v = v / size[:, None]
        ans = []
        for p in spans:
            n = net.unit(p[1] - p[0])
            length = np.linalg.norm(p[1] - p[0])
            dp = q - p.mean(0)
            pos = dp @ n
            overlap = np.maximum(
                0, np.minimum(pos.max(1), length / 2) - np.maximum(pos.min(1), -length / 2)
            )
            sep = abs(dp.mean(1) @ [-n[1], n[0]]) * self.g
            score = (
                abs(v @ n) ** 28
                * np.exp(-0.5 * (sep / 0.55) ** 2)
                * np.minimum(1, overlap / np.maximum(0.1, 0.65 * np.minimum(size, length)))
            )
            probability = score * np.asarray([r["score"] for r in self.seams])
            ans.append(
                [
                    max(
                        [s for s, r in zip(probability, self.seams, strict=True) if r["kind"] == k]
                        or [0]
                    )
                    for k in ("ridge", "hip", "valley")
                ]
            )
        return np.asarray(ans).reshape(-1, 3)

    def support(self, spans):
        if not len(spans):
            return np.empty(0)
        vec = spans[:, 1] - spans[:, 0]
        u = vec / np.maximum(1e-8, np.linalg.norm(vec, axis=1))[:, None]
        n = np.column_stack([-u[:, 1], u[:, 0]])
        xy = spans[:, :1] + np.linspace(0.09, 0.91, 13)[None, :, None] * vec[:, None]
        offsets = np.array([-1.05, -0.55, -0.25, 0, 0.25, 0.55, 1.05])
        val = sample(
            self.gray,
            xy[:, :, None] - self.origin + n[:, None, None] * offsets[None, None, :, None] / self.g,
        )
        central = abs(val[:, :, 2] - val[:, :, 4]) + 0.75 * abs(
            val[:, :, 2] + val[:, :, 4] - 2 * val[:, :, 3]
        )
        noise = 0.5 * (abs(val[:, :, 0] - val[:, :, 1]) + abs(val[:, :, 5] - val[:, :, 6]))
        return (central / (noise + 6)).clip(0, 4).mean(axis=1)


def wing_layouts(roof, g, photo):
    if roof.geom_type != "Polygon":
        return
    c = np.asarray(roof.centroid.coords[0])
    metric = affine_transform(roof, [g, 0, 0, g, -c[0] * g, -c[1] * g])
    outline = metric.simplify(0.42, preserve_topology=True)
    if len(outline.exterior.coords) > 68 or outline.area < 5:
        return
    for shape in ("hipped", "gabled"):
        try:
            parts = roof_structure.structural_prior(
                outline, 0, max(1, 0.16 * np.sqrt(outline.area)), shape
            )
        except (ArithmeticError, ValueError, RuntimeError, IndexError, GEOSException):
            continue
        seen = set()
        edges = []
        for xy in roof_structure.shared_edges(parts):
            p = np.asarray(xy)
            if np.linalg.norm(p[1] - p[0]) < 0.22:
                continue
            # Each degree-one eave endpoint is prolonged across the exact eave.
            for i in (0, 1):
                if outline.boundary.distance(Point(p[i])) < 0.04:
                    p[i] = p[i] + net.unit(p[i] - p[1 - i]) * 0.95
            original = p / g + c
            key = tuple(sorted(tuple(q.round(4)) for q in original))
            if key not in seen:
                edges.append(LineString(original))
                seen.add(key)
        if edges:
            yield shape, edges
        if shape != "hipped" or not edges:
            continue
        # For a three-sided end cap, test the photographed centre of its gable
        # against the two possible diagonal hips. Select each wing independently.
        mixed = list(edges)
        removed = set()
        replacements = []
        for v in parts:
            side = np.array(v["coords"])
            if len(side) != 3:
                continue
            inside = [i for i, q in enumerate(side) if outline.boundary.distance(Point(q)) > 0.30]
            if len(inside) != 1:
                continue
            i = inside[0]
            top = side[i] / g + c
            corners = np.delete(side, i, axis=0) / g + c
            mid = corners.mean(0)
            u = net.unit(mid - top)
            if np.linalg.norm(mid - top) * g < 0.8:
                continue
            boundary = np.asarray([np.asarray(e.coords) for e in edges])
            m = []
            for corner in corners:
                axis = net.unit(corner - top)
                distances = np.linalg.norm(boundary - top, axis=2)
                j = distances.argmin(1)
                far = boundary[np.arange(len(boundary)), 1 - j]
                dirs = far - top
                du = dirs / np.maximum(1e-7, np.linalg.norm(dirs, axis=1))[:, None]
                matches = np.flatnonzero((distances.min(1) * g < 0.09) & (du @ axis > 0.98))
                if len(matches):
                    m.append(int(matches[0]))
            if len(set(m)) != 2 or removed.intersection(m):
                continue
            evidence = photo.support(np.asarray([[top, mid], [top, corners[0]], [top, corners[1]]]))
            if evidence[0] < max(0.60, 0.83 * evidence[1:].mean()):
                continue
            removed.update(m)
            replacements.append(LineString([top, mid + u * 0.90 / g]))
        if removed:
            yield "mixed", [e for i, e in enumerate(mixed) if i not in removed] + replacements


def features(kind, faces, spans, field, roof, g, base, photo):
    points = np.asarray([r[2] for r in spans]).reshape(-1, 2, 2)
    xs = np.asarray([r[3] for r in spans]).reshape(-1, 16)
    mass = np.sqrt(roof.area) * g
    weights = np.maximum(0.05, xs[:, 9])

    def mean(v):
        return float(v @ weights / weights.sum()) if len(weights) else 0.0

    if len(points):
        graph = unary_union([LineString(p) for p in points])
        # Fraction of each earlier ridge/valley/hip supported by a shared boundary.
        buffered = graph.buffer(0.60 / g)
        supported = [
            LineString(r["points"]).intersection(buffered).length / LineString(r["points"]).length
            for r in base
        ]
    else:
        supported = [0] * len(base)
    per_kind = [
        float(np.mean([s for s, r in zip(supported, base, strict=True) if r["kind"] == k] or [0]))
        for k in ("ridge", "hip", "valley")
    ]
    native = []
    for obs in photo.seams:
        line = LineString(obs["points"])
        native.append(line.intersection(buffered).length / line.length if len(points) else 0.0)
    outside = np.linalg.norm(field.maps[:2, field.mask], axis=0)
    photos = photo.support(points)
    return np.asarray(
        [
            *(float(kind == k) for k in ("field", "weak", "hipped", "gabled")),
            min(35, len(faces)) / 12,
            np.sqrt(len(faces)) * mass / 50,
            weights.sum() / max(1, mass),
            len(base) / 10,
            np.mean(supported) if supported else 0,
            *per_kind,
            mean(xs[:, 3:6].max(1)),
            mean(xs[:, 6:9].max(1)),
            mean(xs[:, 10]),
            mean(photos),
            mean((photos > 0.85).astype(float)),
            mean(abs(xs[:, 0] + xs[:, 1])),
            mean(np.minimum(-xs[:, 0], -xs[:, 1]) > 0.05),
            np.median(outside) if len(outside) else 0,
            field.mask.mean(),
            np.log1p(mass),
            min(p.area for p in faces) / roof.area if faces else 0,
            np.mean(native) if native else 0.0,
            len(native) / 10,
            float(kind == "mixed"),
            float(kind == "optical"),
            sum(weights[(xs[:, 1] < -0.11) & (xs[:, 2] < 0.11) & (xs[:, 15] > 1.0)]) / max(1, mass),
            mean(xs[:, 12:15].max(1)),
        ]
    )


def rank(x, weights):
    if weights is None:
        return x[8] * 0.65 + x[14] * 0.18 + x[12] * 0.3 + x[13] * 0.4 + 0.045 * x[0] - 0.025 * x[6]
    v = np.clip((x - weights["mean"]) / weights["scale"], -5, 5)
    return float(v @ weights["coef"] + weights["intercept"])
