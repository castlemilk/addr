"""Rank native crease candidates in the context of the surrounding roof and its existing folds."""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely.geometry import LineString, Point
from shapely.geometry.polygon import orient

from . import vicmap_fold_vectors as optical
from . import vicmap_junction_folds as graph

KINDS = graph.KINDS


def path(line):
    return np.asarray(line["points"], float)


def axes(segments):
    delta = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    return lengths, delta / np.maximum(lengths[:, None], 1.0e-8)


def segment_dist(points, lines):
    direction = lines[:, 1] - lines[:, 0]
    delta = points[..., None, :] - lines[:, 0]
    t = np.sum(delta * direction, axis=-1) / np.maximum(np.sum(direction**2, axis=1), 1.0e-8)
    return np.linalg.norm(delta - t.clip(0, 1)[..., None] * direction, axis=-1)


class Context:
    def __init__(self, image, roof, g, base):
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        self.light = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.g = g
        self.size = max(1.0, np.sqrt(roof.area) * g)
        self.outline = roof
        simple = orient(roof.simplify(0.30 / g, preserve_topology=True), sign=1)
        vertices = np.asarray(simple.exterior.coords)[:-1] * g
        self.edges = np.stack((vertices, np.roll(vertices, -1, axis=0)), axis=1)
        self.edge_lengths, self.edge_axes = axes(self.edges)
        self.interiors = np.array([path(q) for q in base]).reshape(-1, 2, 2) * g
        self.kinds = np.array([KINDS.index(q["kind"]) for q in base], int)

    def features(self, paths):
        chunks = [self._features(paths[i : i + 192]) for i in range(0, len(paths), 192)]
        return np.vstack(chunks).astype("float32") if chunks else np.empty((0, 0), "float32")

    def _features(self, pixels):
        p = pixels * self.g
        length, u = axes(p)
        normal = u[:, ::-1] * [-1, 1]
        stations = np.linspace(0.08, 0.92, 13)[None, :, None]
        pos = p[:, :1] + (p[:, 1:] - p[:, :1]) * stations
        main = optical.sample(self.light, pos / self.g)
        cols = [
            length / self.size,
            np.full(len(p), np.log1p(self.size)),
            np.full(len(p), len(self.edges)),
            np.full(len(p), len(self.interiors)),
        ]
        # A persistent face change along the span is stronger evidence than one tile seam or vent.
        for width in (0.24, 0.60, 1.15):
            offset = normal[:, None] * width
            left = optical.sample(self.light, (pos + offset) / self.g)
            right = optical.sample(self.light, (pos - offset) / self.g)
            jump = left - right
            cap = main - 0.5 * (left + right)
            for values in (jump, cap):
                thirds = np.stack([a.mean(1) for a in np.array_split(values, 3, axis=1)], axis=1)
                cols.extend(
                    (
                        abs(values.mean(1)),
                        np.abs(thirds).min(1),
                        np.abs(thirds).max(1),
                        abs(np.sign(thirds).mean(1)),
                        np.abs(values).mean(1),
                    )
                )
            cols.extend(
                (
                    cap.mean(1),
                    np.abs(np.diff(left, axis=1)).mean(1) + np.abs(np.diff(right, axis=1)).mean(1),
                )
            )
        # A ridge between opposing eaves stays on the boundary of two nearest eave regions.
        cross_samples = pos[:, [1, 6, 11]]
        d = segment_dist(cross_samples, self.edges)
        nearest = np.argsort(d, axis=2)[:, :, :2]
        near = np.take_along_axis(d, nearest, axis=2)
        angle = np.abs((self.edge_axes[nearest[:, :, 0]] * self.edge_axes[nearest[:, :, 1]]).sum(2))
        delta = (near[:, :, 1] - near[:, :, 0]) / np.maximum(0.5, near[:, :, 0])
        cols.extend(
            (
                near[:, 1, 0] / self.size,
                delta.mean(1),
                delta.max(1),
                angle.mean(1),
                np.mean((delta < 0.24) & (angle > 0.90), axis=1),
            )
        )
        eave = segment_dist(p, self.edges).min(axis=2)
        cols.extend(list(np.sort(eave, axis=1).T))
        for i in range(len(KINDS)):
            parts = self.interiors[self.kinds == i]
            if not len(parts):
                cols.extend([np.full(len(p), v) for v in (9.0, 9.0, 9.0, 9.0, 0.0, 0.0, 0.0)])
                continue
            sizes, dirs = axes(parts)
            alignment = abs(u @ dirs.T)
            end_distance = segment_dist(p, parts)
            # Exclude the candidate's own supporting line when counting incident cross-direction folds.
            end_distance = np.where(alignment[:, None] < 0.92, end_distance, 9.0)
            tips = np.linalg.norm(p[:, :, None, None] - parts[None, None], axis=-1).min(axis=3)
            tips = np.where(alignment[:, None] < 0.92, tips, 9.0)
            cols.extend(list(np.sort(np.minimum(9, end_distance.min(2)), axis=1).T))
            cols.extend(list(np.sort(np.minimum(9, tips.min(2)), axis=1).T))
            distances = np.abs(
                np.einsum("nqd,nd->nq", parts.mean(1)[None] - p.mean(1)[:, None], normal)
            )
            along = np.einsum("nqed,nd->nqe", parts[None] - p[:, None, :1], u)
            span = np.maximum(
                0, np.minimum(length[:, None], along.max(2)) - np.maximum(0, along.min(2))
            )
            support = np.clip((alignment - 0.92) / 0.08, 0, 1) * np.exp(
                -0.5 * (distances / 0.65) ** 2
            )
            frac = support * span / np.maximum(length[:, None], sizes[None]).clip(1.0e-7)
            cols.extend(
                (
                    frac.max(1),
                    (support * span / np.maximum(length[:, None], 1.0e-7)).max(1),
                    (support * span / np.maximum(sizes[None], 1.0e-7)).max(1),
                )
            )
        return np.column_stack(cols)


def same_axis(p, q, g):
    size, dirs = axes(np.asarray([p, q]) * g)
    if abs(dirs[0] @ dirs[1]) < np.cos(np.deg2rad(11)):
        return False
    u = dirs[0]
    station = (q - p[0]) @ u * g
    overlap = max(0.0, min(size[0], station.max()) - max(0.0, station.min()))
    offset = abs((q.mean(0) - p.mean(0)) @ (u[::-1] * [-1, 1])) * g
    return offset <= 0.86 and overlap >= 0.47 * min(size)


def keeps_junctions(old, new, others, g):
    """Protect every older T-junction or shared tip, including a branch ending inside the line."""
    a, b = LineString(old * g), LineString(new * g)
    for q in others:
        line = LineString(q * g)
        for tip in q:
            node = Point(tip * g)
            if a.distance(node) <= 0.24 and b.distance(node) > 0.34:
                return False
        for tip in old:
            node = Point(tip * g)
            if line.distance(node) <= 0.24 and b.distance(node) > 0.34:
                return False
    return True


@dataclass
class Choice:
    index: int
    kind: str
    probability: float
    rank: float


def shortlist(paths, proba, base_count, g, per_kind=26):
    if not len(paths):
        return []
    length, _ = axes(paths * g)
    options = []
    for k, name in enumerate(KINDS, 1):
        # Give each fold family an independent budget and collapse duplicates *before* that budget.
        score = proba[:, k] * (0.78 + 0.22 * np.minimum(length, 12) / 12)
        candidates = np.flatnonzero(
            (proba[:, k] >= 0.065) & (proba[:, k] >= 0.82 * proba[:, 1:].max(1))
        )
        accepted = []
        for i in candidates[np.argsort(-score[candidates], kind="stable")][:300]:
            q = paths[i]
            if accepted:
                prior = paths[accepted]
                d = np.minimum(
                    np.linalg.norm(prior - q, axis=2).max(1),
                    np.linalg.norm(prior - q[::-1], axis=2).max(1),
                )
                if d.min() * g < 0.53:
                    continue
            options.append(Choice(int(i), name, float(proba[i, k]), float(score[i])))
            accepted.append(i)
            if len(accepted) == per_kind:
                break
        # Review the semantics of each already-drawn segment even when parallel alternatives fill the budget.
        for i in range(base_count):
            if i not in accepted and np.argmax(proba[i, 1:]) == k - 1 and proba[i, k] >= 0.25:
                options.append(Choice(i, name, float(proba[i, k]), float(score[i])))
    return sorted(options, key=lambda q: (-q.rank, q.index))


def draw(base, paths, proba, choices, g, policy):
    lines = list(base)
    if not policy["limit"] or not len(paths):
        return lines, []
    coords = [path(q) for q in lines]
    edits = []
    touched = set()
    for choice in choices:
        if len(edits) >= policy["limit"]:
            break
        idx, kind, prob = choice.index, choice.kind, choice.probability
        if prob < min(policy["add"], policy["swap"]):
            continue
        p = paths[idx]
        if idx < len(base) and idx in touched:
            continue
        # A single compatible incumbent can be realigned or retyped. Preserve neighbouring arms.
        colliding = [
            i for i, q in enumerate(coords) if graph.conflicts(p, q, g) or same_axis(p, q, g)
        ]
        if len(colliding) > 1:
            continue
        if colliding:
            j = colliding[0]
            if (
                j >= len(base)
                or j in touched
                or prob < policy["swap"]
                or not same_axis(p, coords[j], g)
            ):
                continue
            incumbent = proba[j, 1 + KINDS.index(base[j]["kind"])]
            if prob - incumbent < policy["margin"]:
                continue
            before = np.linalg.norm(coords[j][1] - coords[j][0]) * g
            after = np.linalg.norm(p[1] - p[0]) * g
            if before - after > min(1.1, 0.18 * before) or not keeps_junctions(
                coords[j], p, [q for i, q in enumerate(coords) if i != j], g
            ):
                continue
            action = "replace"
        elif idx < len(base) or prob < policy["add"]:
            continue
        else:
            j = len(lines)
            action = "add"
        new = dict(
            kind=kind,
            points=p.round(5).tolist(),
            score=round(prob, 5),
            source="native fold reranker",
        )
        if action == "replace":
            if kind == lines[j]["kind"] and np.allclose(p, coords[j], atol=0.003):
                continue
            lines[j], coords[j] = new, p
        else:
            lines.append(new)
            coords.append(p)
        edits.append(
            dict(action=action, slot=j, before=base[j] if action == "replace" else None, after=new)
        )
        touched.add(j)
    return lines, edits
