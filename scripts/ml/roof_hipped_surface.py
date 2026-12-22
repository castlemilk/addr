"""Fit one connected equal-eave hipped surface to a rectilinear roof and its source pixels."""

from dataclasses import dataclass

import cv2
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize

from . import valley_branches
from .measured_valley_branches import sample
from .roof_gable_profiles import RoofProfile
from .roof_segment_model import face_data

KINDS = ("ridge", "hip", "valley")


@dataclass
class Layout:
    xy: np.ndarray
    edges: np.ndarray
    kinds: list
    owners: list
    rings: list
    rim: list
    holes: list
    arrival: np.ndarray

    def drawing(self, xy, g):
        faces = []
        for i, ids in enumerate(self.rings):
            # Each cell starts at its generating eave. Keep the original surveyed perimeter vertices.
            ring = [*self.rim[i], *xy[ids[2:]].tolist()]
            shape = Polygon(ring, self.holes[i])
            if not shape.is_valid or shape.area * g * g < 0.005:
                return None
            faces.append(face_data(shape, i, g))
        lines = [
            dict(
                id=f"pitch-{int(a)}-{int(b)}",
                kind=kind,
                points=xy[[a, b]].round(6).tolist(),
                faces=[faces[i]["id"] for i in owners],
                source="image-fitted pitched faces",
            )
            for (a, b), kind, owners in zip(self.edges, self.kinds, self.owners, strict=True)
        ]
        return dict(lines=lines, roofFaces=faces)


def hypothesis(roof, g):
    if roof.geom_type != "Polygon" or not roof.is_valid or not 18 <= roof.area * g * g <= 850:
        return None
    if any(Polygon(h).area * g * g > 0.03 for h in roof.interiors):
        return None
    raw = np.asarray(orient(roof, sign=1).exterior.coords[:-1])
    shell = Polygon(raw)
    simple = orient(shell.simplify(0.18 / g, preserve_topology=True), sign=1)
    rim = np.asarray(simple.exterior.coords[:-1])
    if not 4 <= len(rim) <= 20:
        return None
    v = np.roll(rim, -1, axis=0) - rim
    length = np.linalg.norm(v, axis=1)
    if min(length) * g < 0.45:
        return None
    u = v / length[:, None]
    theta = np.arctan2(u[:, 1], u[:, 0])
    if abs(np.sum(length * np.exp(4j * theta))) / length.sum() < 0.91:
        return None
    # Near-collinear digitising vertices are not roof steps.
    if max(abs((u * np.roll(u, 1, axis=0)).sum(1))) > 0.64:
        return None
    raw_index = [int(np.linalg.norm(raw - p, axis=1).argmin()) for p in rim]
    if any(np.linalg.norm(raw[j] - p) > 0.001 / g for j, p in zip(raw_index, rim, strict=True)):
        return None
    origin = rim[0]
    arcs = valley_branches._skeleton(simple, origin, g)
    if not len(arcs):
        return None
    nodes = [tuple(p) for p in rim.round(6)]
    index = {p: i for i, p in enumerate(nodes)}
    edges = set()
    for seg in arcs:
        ids = []
        for p in map(tuple, seg.round(6)):
            if p not in index:
                index[p] = len(nodes)
                nodes.append(p)
            ids.append(index[p])
        if ids[0] != ids[1]:
            edges.add(tuple(sorted(ids)))
    edges = sorted(edges)
    xy = np.array(nodes)
    if (
        not edges
        or np.min(np.linalg.norm(xy[np.array(edges)[:, 0]] - xy[np.array(edges)[:, 1]], axis=1)) * g
        < 0.025
    ):
        return None
    perimeter = [(i, (i + 1) % len(rim)) for i in range(len(rim))]
    cells = list(polygonize([LineString(xy[[a, b]]) for a, b in [*perimeter, *edges]]))
    if len(cells) != len(rim):
        return None
    owners = {edge: [] for edge in edges}
    rings = [None] * len(rim)
    eaves = [None] * len(rim)
    holes = [[] for _ in rim]
    for cell in cells:
        ids = [index[tuple(p)] for p in orient(cell, sign=1).exterior.coords[:-1]]
        anchors = [
            j
            for j, a in enumerate(ids)
            if a < len(rim) and (a + 1) % len(rim) == ids[(j + 1) % len(ids)]
        ]
        if len(anchors) != 1:
            return None
        j = anchors[0]
        ring = ids[j:] + ids[:j]
        a, b = ring[:2]
        if rings[a] is not None:
            return None
        rings[a] = ring
        start, end = raw_index[a], raw_index[b]
        eaves[a] = np.concatenate((raw, raw))[
            start : end + 1 if end > start else end + len(raw) + 1
        ].tolist()
        for p, q in zip(ring[1:], ring[2:] + [a], strict=True):
            edge = tuple(sorted((p, q)))
            if edge not in owners:
                return None
            owners[edge].append((a, p, q))
        for hole in roof.interiors:
            if cell.covers(Polygon(hole)):
                holes[a].append(list(hole.coords)[:-1])
    if sum(map(len, holes)) != len(roof.interiors) or any(len(a) != 2 for a in owners.values()):
        return None
    normals = u[:, ::-1] * [-1, 1]
    categories = []
    incidence = []
    arrival = np.zeros(len(nodes))
    for e in edges:
        (i, a, b), (j, _, _) = owners[e]
        vec = xy[b] - xy[a]
        normal = vec[::-1] * [-1, 1] / np.linalg.norm(vec)
        gradient = normals[i] - normals[j]
        if normal @ gradient > 0:
            role = "valley"
        else:
            role = "ridge" if normals[i] @ normals[j] < -0.94 else "hip"
        categories.append(role)
        incidence.append([i, j])
        for p in e:
            arrival[p] = (xy[p] - rim[i]) @ normals[i] * g
    return Layout(xy, np.array(edges), categories, incidence, rings, eaves, holes, arrival)


class Observation:
    def __init__(self, im, roof, g, surface):
        self.p = RoofProfile(im, roof, g, surface)
        self.g = g
        # Work in original pixel coordinates. Blurring supplies noise control at two physical widths.
        self.gray = gaussian_filter(self.p.photo, max(0.60, 0.095 / g))
        self.smooth = gaussian_filter(self.p.photo, max(0.95, 0.21 / g))

    def features(self, a, b):
        """Measure a seam across many stations. A single bright object has limited influence."""
        a, b = np.broadcast_arrays(a, b)
        delta = b - a
        length = np.linalg.norm(delta, axis=-1)
        unit = delta / np.maximum(length[..., None], 1e-8)
        normal = unit[..., ::-1] * [-1, 1]
        # A fixed station count keeps every model edge represented independently of its pixel length.
        t = np.linspace(0.12, 0.88, 15)[:, None]
        pos = a[..., None, :] + delta[..., None, :] * t
        n = normal[..., None, :]
        x = pos - self.p.origin
        near = max(0.17, 0.92 * self.g)

        def at(img, w):
            return sample(img, x + n * (w / self.g))

        left_light, right_light = at(self.gray, -near), at(self.gray, near)
        c = sample(self.gray, x)
        ll, rr = at(self.smooth, -0.55), at(self.smooth, 0.55)
        distant_l, distant_r = at(self.smooth, -1.05), at(self.smooth, 1.05)
        step = right_light - left_light
        stripe = left_light + right_light - 2 * c
        rim = abs(ll - distant_l) + abs(rr - distant_r)
        response = (np.abs(step) + 0.9 * np.abs(stripe) + 0.25 * np.abs(rr - ll)) / (
            0.038 + 0.55 * rim
        )
        consistent = np.sign(np.median(step, axis=-1, keepdims=True)) * step
        local = np.stack(
            (
                np.mean(np.minimum(response, 3), axis=-1),
                np.quantile(response, 0.25, axis=-1),
                np.mean(response > 0.42, axis=-1),
                np.mean(np.minimum(abs(stripe), 0.12), axis=-1),
                np.mean(np.clip(consistent, -0.15, 0.15), axis=-1),
                np.mean(np.minimum(abs(rr - ll), 0.25), axis=-1),
            ),
            axis=-1,
        )
        if self.p.height is None:
            return local, None
        yz = (pos - self.p.ref) * self.g / self.p.cell
        centre = sample(self.p.height, yz)
        left = sample(self.p.height, yz - n * 0.85 / self.p.cell) - centre
        right = sample(self.p.height, yz + n * 0.85 / self.p.cell) - centre
        curve = left + right
        topo = np.stack(
            (
                np.median(curve, axis=-1),
                np.mean(np.clip(curve, -0.8, 0.8), axis=-1),
                np.mean(curve > 0.15, axis=-1),
                np.mean(curve < -0.15, axis=-1),
                np.median(np.minimum(left, right), axis=-1),
                np.median(np.maximum(left, right), axis=-1),
            ),
            axis=-1,
        )
        return local, topo

    def slope_agreement(self, graph, layout):
        if self.p.height is None:
            return None
        smooth = gaussian_filter(self.p.height, 0.45 / self.p.cell)
        dy, dx = np.gradient(smooth, self.p.cell)
        votes = []
        for face, eave in zip(graph["roofFaces"], layout.rim, strict=True):
            ring = (np.array(face["ring"]) - self.p.ref) * self.g / self.p.cell
            mask = np.zeros(dx.shape, np.uint8)
            cv2.fillPoly(mask, [np.rint(ring * 16).astype(np.int32)], 1, shift=4)
            margin = max(1, round(0.6 / self.p.cell))
            interior = cv2.erode(mask, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)).astype(
                bool
            )
            u = np.subtract(eave[-1], eave[0])
            n = u[::-1] * [-1, 1] / np.linalg.norm(u)
            slope = np.hypot(dx[interior], dy[interior])
            cos = (dx[interior] * n[0] + dy[interior] * n[1]) / np.maximum(0.06, slope)
            votes.extend((cos > 0.70) & (slope > 0.16))
        return float(np.mean(votes)) if votes else 0.0

    def fit(self, layout):
        seed = layout.xy
        xy = seed.copy()
        directions = seed[layout.edges[:, 1]] - seed[layout.edges[:, 0]]
        lengths = np.linalg.norm(directions, axis=1) * self.g
        axes = directions * self.g / lengths[:, None]
        polarity = np.array([1 if k == "valley" else -1 for k in layout.kinds])
        # Optimise all incident creases together. Eave vertices stay fixed, including small returns.
        for step, radius in ((0.29, 3), (0.17, 2), (0.11, 2)):
            xx, yy = np.meshgrid(np.arange(-radius, radius + 1), np.arange(-radius, radius + 1))
            offsets = np.column_stack([xx.ravel(), yy.ravel()]) * step
            offsets = offsets[np.linalg.norm(offsets, axis=1) <= step * (radius + 0.05)]
            for i in sorted(range(len(layout.rings), len(seed)), key=lambda j: -layout.arrival[j]):
                ids = np.flatnonzero(np.any(layout.edges == i, axis=1))
                others = [b if a == i else a for a, b in layout.edges[ids]]
                q = xy[i] + offsets / self.g
                q = q[np.linalg.norm(q - seed[i], axis=1) * self.g <= 1.13]
                if not len(q):
                    continue
                a = q[:, None, :]
                b = xy[others][None, :, :]
                rgb, h = self.features(a, b)
                merit = 0.65 * rgb[..., 0] + 0.45 * np.minimum(rgb[..., 1], 2)
                if h is not None:
                    merit += 0.72 * np.clip(h[..., 1] * polarity[ids], -0.6, 0.6)
                v = b - a
                norm = np.linalg.norm(v, axis=2)
                cos = abs(np.sum(v * axes[ids], axis=2)) / np.maximum(norm, 1e-6)
                w = np.minimum(lengths[ids], 4).clip(0.5)
                merit -= 5 * (1 - cos) + 2.8 * np.maximum(
                    0.0, np.sqrt(np.maximum(0.0, 1 - cos**2)) - 0.075
                )
                loss = (
                    np.average(merit, axis=1, weights=w)
                    - 0.095 * np.linalg.norm(q - seed[i], axis=1) * self.g
                )
                # Keep very short connectors on their original side of every junction.
                ray = seed[others] - seed[i]
                loss[np.any(np.sum(v * ray, axis=2) <= 0, axis=1)] = -np.inf
                if np.isfinite(loss).any():
                    xy[i] = q[loss.argmax()]
        return xy


def candidate(im, roof, g, surface=None):
    layout = hypothesis(roof, g)
    if layout is None:
        return None
    obs = Observation(im, roof, g, surface)
    xy = obs.fit(layout)
    graph = layout.drawing(xy, g)
    if graph is None:
        return None
    fs = [Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]]
    union = shapely.union_all(fs)
    if (
        union.symmetric_difference(roof).area + sum(f.area for f in fs) - union.area
    ) * g * g > 0.006:
        return None
    e = layout.edges
    rgb, heights = obs.features(xy[e[:, 0]], xy[e[:, 1]])
    delta = xy[e[:, 1]] - xy[e[:, 0]]
    normal = delta[:, ::-1] * [-1, 1] / np.linalg.norm(delta, axis=1)[:, None]
    shifted = [
        obs.features(xy[e[:, 0]] + d * normal / g, xy[e[:, 1]] + d * normal / g)[0][:, 0]
        for d in (-0.95, 0.95)
    ]
    prominence = rgb[:, 0] - np.mean(shifted, axis=0)
    return (
        layout,
        xy,
        graph,
        np.column_stack([rgb, prominence]),
        heights,
        obs.slope_agreement(graph, layout),
    )
