"""Learn the far end of a valley on an aerial using a search around each returning eave."""

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from shapely import contains_xy, distance, points
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points

from . import roof_wing_axes as wings
from . import roof_wing_guard as parent
from .direct_valley_inference import sample
from .valley_branches import probabilities

VERSION = "valley-endpoint-drawing-v34"
CARD = parent.CARD.with_name(VERSION + ".json")
WEIGHTS = CARD.with_suffix(".npz")


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


@dataclass
class Anchor:
    start: np.ndarray
    direction: np.ndarray
    sides: np.ndarray
    widths: np.ndarray
    arms: np.ndarray


class Endpoints:
    def __init__(self, image, roof, g):
        self.g = g
        self.roof = roof
        self.photo = None
        self.anchors = []
        self.image = image
        if roof.is_empty or not roof.is_valid or not 0.035 <= g <= 0.60 or roof.area * g * g < 12:
            return
        boundary = orient(roof.simplify(0.30 / g), sign=1)
        if boundary.geom_type != "Polygon":
            return
        rings = [np.asarray(r.coords[:-1]) * g for r in (boundary.exterior, *boundary.interiors)]
        rings = [r for r in rings if len(r) >= 3 and Polygon(r).area >= 1.5]
        if not rings:
            return
        self.edges = np.concatenate(rings)
        self.seg = np.concatenate([np.roll(r, -1, axis=0) - r for r in rings])
        lengths = np.linalg.norm(self.seg, axis=1)
        dirs = self.seg / np.maximum(lengths[:, None], 1e-7)
        offset = 0
        for ring in rings:
            n = len(ring)
            d, arm = dirs[offset : offset + n], lengths[offset : offset + n]
            back = np.roll(d, 1, axis=0)
            turns = cross(back, d)
            for j in np.flatnonzero((turns < -0.30) & (np.minimum(arm, np.roll(arm, 1)) > 0.45)):
                start = ring[j]
                ray = wings.unit(back[j] - d[j])
                centre = (start + ray * 0.42) / g
                if not contains_xy(roof, *centre):
                    continue
                sides = np.array([back[j], d[j]])
                widths = []
                for side in sides:
                    normal = np.array([-side[1], side[0]])
                    width = (self.edges - start) @ normal
                    along = (self.edges - start) @ side
                    end = along + self.seg @ side
                    remote = np.maximum(
                        0, np.maximum(np.minimum(along, end), -np.maximum(along, end))
                    )
                    valid = (
                        (dirs @ side < -0.94)
                        & (width > 1)
                        & (remote < 0.7 * width + 0.5)
                        & (lengths > 1.1)
                    )
                    widths.append(np.min(width[valid], initial=32.0))
                self.anchors.append(
                    Anchor(
                        start, ray, sides, np.array(widths), np.array([arm[(j - 1) % n], arm[j]])
                    )
                )
            offset += n

    def spans(self, anchor, rays):
        """First physical boundary beyond the corner, including courtyards and notches."""
        offset = self.edges - anchor.start
        det = cross(rays[:, None], self.seg)
        den = np.where(abs(det) > 1e-7, det, 1.0)
        t = cross(offset, self.seg) / den
        along = cross(offset, rays[:, None]) / den
        ok = (abs(det) > 1e-7) & (t > 0.12) & (along >= -1e-6) & (along <= 1.000001)
        return np.where(ok, t, np.inf).min(axis=1).clip(0, 55)

    def candidates(self, anchor):
        angles = np.radians(np.arange(-52, 53, 4))
        u = anchor.direction
        rays = np.cos(angles[:, None]) * u + np.sin(angles[:, None]) * np.array([-u[1], u[0]])
        reach = self.spans(anchor, rays)
        slope = np.maximum(0.18, abs(cross(rays[:, None], anchor.sides)))
        estimates = (anchor.widths / (2 * slope)).min(axis=1)
        radial = np.tile(np.arange(1.25, 18.1, 0.47), (len(rays), 1))
        lengths = np.column_stack([radial, estimates, np.maximum(1.25, reach - 0.02)])
        outer = (lengths <= reach[:, None] + 0.001) & (lengths <= 21) & (lengths >= 1.24)
        ids, j = np.nonzero(outer)
        end = anchor.start + lengths[ids, j, None] * rays[ids]
        inner = contains_xy(self.roof, end[:, 0] / self.g, end[:, 1] / self.g)
        end = end[inner]
        return np.stack([np.broadcast_to(anchor.start, end.shape), end], axis=1)

    def features(self, anchor, lines):
        if self.photo is None:
            self.photo = wings.Photo(self.image, self.roof, self.g)
        photo = self.photo
        field = photo.field
        g = self.g
        delta = lines[:, 1] - lines[:, 0]
        length = np.linalg.norm(delta, axis=1).clip(0.01)
        u = delta / length[:, None]
        normal = np.column_stack([-u[:, 1], u[:, 0]])
        stops = lines[:, 1]
        along = lines[:, :1] + np.linspace(0.08, 0.95, 11)[None, :, None] * delta[:, None]
        beyond = stops[:, None] + np.array([0.35, 0.75, 1.30])[None, :, None] * u[:, None]
        # Opposing eaves imply a plausible plane intersection for unequal wing widths.
        run = abs(cross(u[:, None], anchor.sides)) * length[:, None]
        face_fraction = np.sort(2 * run / anchor.widths, axis=1)
        bounds = distance(self.roof.boundary, points(stops / g)) * g
        sizes = np.sort(anchor.widths)
        x = [
            length,
            u @ anchor.direction,
            np.full(len(length), abs(cross(*anchor.sides))),
            np.full(len(length), sizes[0]),
            np.full(len(length), sizes[1]),
            *face_fraction.T,
            abs(face_fraction[:, 1] - 1),
            bounds,
            bounds / length,
            np.full(len(length), min(anchor.arms)),
            np.full(len(length), max(anchor.arms)),
            np.linalg.norm(stops - anchor.start, axis=1) / max(1, np.sqrt(self.roof.area) * g),
        ]

        # Measure the two flanks and whether that same seam persists after the proposed end.
        def intensity(q):
            return sample(photo.gray, q / g - photo.origin)

        for off in (0.28, 0.72):
            side = normal[:, None] * off
            step = intensity(along + side) - intensity(along - side)
            continued = intensity(beyond + side) - intensity(beyond - side)
            contrast = abs(np.mean(step, axis=1))
            x.extend(
                [
                    contrast,
                    np.mean(abs(step), axis=1),
                    np.minimum(abs(step[:, :5].mean(1)), abs(step[:, 6:].mean(1))),
                    abs(step[:, -3:].mean(1)) - abs(continued.mean(1)),
                    np.mean(np.sign(step) * np.sign(step.mean(1))[:, None], axis=1),
                ]
            )
        line = along / g
        after = beyond / g
        for k in (3, 4, 5, 6):
            v = field.at(k, line)
            end = field.at(k, stops / g)
            x.extend(
                [
                    v.mean(1),
                    end,
                    end - v[:, :4].mean(1),
                    v[:, -3:].mean(1) - field.at(k, after).mean(1),
                ]
            )
        level = field.at(2, line)
        x.extend(
            [
                level[:, -2:].mean(1) - level[:, :2].mean(1),
                np.mean(np.diff(level, axis=1) > 0, axis=1),
            ]
        )
        for off in (0.6, 1.35):
            offvec = off * normal[:, None] / g
            left, right = line + offvec, line - offvec
            left_rise = field.at(2, left) - level
            right_rise = field.at(2, right) - level
            # A trough rises on both flanks. Reflecting the roof swaps sides and preserves these features.
            ls = field.at(0, left) * normal[:, 0, None] + field.at(1, left) * normal[:, 1, None]
            rs = -(
                field.at(0, right) * normal[:, 0, None] + field.at(1, right) * normal[:, 1, None]
            )
            x.extend(
                [
                    np.minimum(left_rise, right_rise).mean(1),
                    np.maximum(left_rise, right_rise).mean(1),
                    np.mean((left_rise > 0) & (right_rise > 0), 1),
                    np.minimum(ls, rs).mean(1),
                    np.maximum(ls, rs).mean(1),
                    np.mean((ls > 0.05) & (rs > 0.05), 1),
                ]
            )
        return np.column_stack(x).astype(np.float32)


@lru_cache(maxsize=2)
def settings(raw, weight_hash, code_hash, prior):
    cfg = json.loads(raw)
    if cfg["code"] != code_hash or cfg["weights"] != weight_hash or cfg["parent"] != prior:
        raise ValueError("Endpoint model differs from its registration")
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return cfg, dict(f)


def registered():
    return settings(
        CARD.read_bytes(),
        parent.trial.digest(WEIGHTS),
        parent.trial.digest(__file__),
        parent.registered(),
    )


def ranked(bank, weights):
    result = []
    for idx, anchor in enumerate(bank.anchors):
        lines = bank.candidates(anchor)
        if not len(lines):
            continue
        x = bank.features(anchor, lines)
        scores = probabilities(x, weights)
        j = int(np.argmax(scores))
        # Subpixel destination from a compact group of high-scoring neighbouring endpoints.
        around = (np.linalg.norm(lines[:, 1] - lines[j, 1], axis=1) <= 0.57) & (
            scores >= scores[j] - 0.065
        )
        dest = np.average(
            lines[around, 1], axis=0, weights=np.exp(20 * (scores[around] - scores[j]))
        )
        p = np.stack([lines[j, 0], dest]) / bank.g
        if bank.roof.buffer(0.05 / bank.g).covers(LineString(p)):
            result.append(dict(anchor=idx, score=float(scores[j]), points=p.tolist()))
    return sorted(result, key=lambda r: -r["score"])


def apply(graph, roof, g, suggestions, rule):
    original = graph["lines"]
    accepted, removed, occupied = [], set(), []
    walls = [Polygon(f["ring"], f["holes"]).boundary for f in graph["roofFaces"]]
    for q in suggestions:
        if q["score"] < rule["minimum"] or len(accepted) >= rule["limit"]:
            break
        p = np.array(q["points"])
        # Join an observed fold or face boundary only within the tolerance of the learned endpoint.
        tip = Point(p[1])
        supports = [*walls, *[LineString(r["points"]) for r in original if r["kind"] != "valley"]]
        if supports:
            target = min(supports, key=tip.distance)
            if tip.distance(target) * g <= rule["snapM"]:
                end = np.array(nearest_points(tip, target)[1].coords[0])
                p[1] = end
        if not roof.buffer(0.05 / g).covers(LineString(p)) or np.linalg.norm(p[1] - p[0]) * g < 1.2:
            continue
        prior = [r for r in original if r["id"] not in removed]
        same_outlet = []
        for r in prior:
            if r["kind"] != "valley":
                continue
            old = np.array(r["points"])
            dd = np.linalg.norm(old - p[0], axis=1) * g
            k = int(dd.argmin())
            if dd[k] <= 0.78 and wings.unit(old[1 - k] - old[k]) @ wings.unit(p[1] - p[0]) > 0.60:
                same_outlet.append(r)
        if same_outlet:
            if len(same_outlet) != 1 or not rule["replaceOpen"] or same_outlet[0].get("faces"):
                continue
            if (
                min(
                    np.linalg.norm(np.array(same_outlet[0]["points"]) - p, axis=1).max(),
                    np.linalg.norm(np.array(same_outlet[0]["points"])[::-1] - p, axis=1).max(),
                )
                * g
                < 0.45
            ):
                continue
        avoid = [r["points"] for r in prior if r not in same_outlet] + occupied
        if parent.trial.parent.coincide(p, np.asarray(avoid), g):
            continue
        removed.update(r["id"] for r in same_outlet)
        occupied.append(p.tolist())
        accepted.append(
            dict(
                id=f"endpoint-field-{q['anchor']}",
                kind="valley",
                points=p.tolist(),
                score=round(q["score"], 6),
                source=VERSION,
                faces=[],
            )
        )
    if not accepted:
        return {**graph, "version": VERSION}
    rows = [r for r in original if r["id"] not in removed] + accepted
    region = parent.trial.face_graph(graph, roof, g, rows, [r["points"] for r in accepted])
    return {**graph, **region, "version": VERSION}


def predict(image, roof, g):
    from .valley_endpoint_release import predict as registered_prediction

    return registered_prediction(image, roof, g)
