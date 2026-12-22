"""Native cross-sections and surveyed fold-role evidence, in ground metres."""

import numpy as np
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon

from .measured_valley_branches import sample
from .roof_gable_profiles import RoofProfile
from .roof_segment_model import fold_spans

KINDS = ("ridge", "hip", "valley")


class Evidence:
    def __init__(self, image, roof, g, surface=None):
        self.profile = RoofProfile(image, roof, g, surface)
        self.g = g
        self.gray = gaussian_filter(self.profile.photo, max(0.57, 0.09 / g))
        self.roof = roof
        self.rim = np.asarray(roof.exterior.coords[:-1])

    def features(self, points):
        p = np.asarray(points, dtype=float).reshape(-1, 2, 2)
        d = p[:, 1] - p[:, 0]
        length = np.maximum(1e-6, np.linalg.norm(d, axis=1))
        u = d / length[:, None]
        n = (u[:, ::-1] * [-1, 1])[:, None, :]
        stations = p[:, :1] + np.linspace(0.10, 0.90, 11)[None, :, None] * d[:, None, :]
        xy = stations - self.profile.origin
        across = np.array([-1.2, -0.72, -0.36, -0.16, 0, 0.16, 0.36, 0.72, 1.2])
        strip = sample(
            self.gray, xy[:, :, None, :] + n[:, :, None, :] * across[None, None, :, None] / self.g
        )
        center = strip[:, :, 4]
        out = [np.log1p(length * self.g), np.mean(center, 1), np.std(center, 1)]
        for i in range(4):
            left, right = strip[:, :, i], strip[:, :, 8 - i]
            step = abs(right - left)
            stripe = center - (left + right) / 2
            out += [
                np.mean(step, 1),
                abs(np.mean(right - left, 1)),
                np.mean(stripe, 1),
                np.mean(abs(stripe), 1),
                np.mean(abs(np.diff(stripe, axis=1)), 1),
                np.mean((stripe > 0.014), 1),
                np.mean((stripe < -0.014), 1),
            ]
        # A stroke on a panel or a shifted parallel control often has a stronger
        # response one aperture to the side than it does down its centre.
        outer = abs(strip[:, :, 2] - strip[:, :, 0]) + abs(strip[:, :, 8] - strip[:, :, 6])
        out += [
            np.mean(outer, 1),
            np.mean(abs(strip[:, :, 5] - strip[:, :, 3]) / (0.035 + outer), 1),
        ]
        native = np.column_stack(out)
        if self.profile.height is None:
            return native, None
        profile = self.profile
        z = sample(
            profile.height,
            ((stations - profile.ref) * self.g)[:, :, None, :] / profile.cell
            + n[:, :, None, :]
            * np.array([-1.3, -0.75, -0.35, 0, 0.35, 0.75, 1.3])[None, None, :, None]
            / profile.cell,
        )
        h = []
        for i in range(3):
            left, right = z[:, :, i] - z[:, :, 3], z[:, :, 6 - i] - z[:, :, 3]
            h += [
                np.mean(left + right, 1),
                np.median(np.minimum(left, right), 1),
                np.median(np.maximum(left, right), 1),
                np.mean((left + right) > 0.12, 1),
                np.mean((left + right) < -0.12, 1),
            ]
        h.append(abs(z[:, -1, 3] - z[:, 0, 3]) / np.maximum(length * self.g * 0.8, 0.35))
        return native, np.column_stack([native, *h])

    def matrix(self, points):
        a, z = self.features(points)
        return a if z is None else z

    def eave_features(self, lines, inward):
        p = np.asarray(lines).reshape(-1, 2, 2)
        n = np.broadcast_to(inward, (len(p), 2))
        along = p[:, 0, None] + np.linspace(0.13, 0.87, 13)[None, :, None] * (
            p[:, 1, None] - p[:, 0, None]
        )
        positions = along - self.profile.origin
        steps = np.array([-0.68, -0.4, -0.21, -0.08, 0, 0.08, 0.21, 0.4, 0.68])
        samples = sample(
            self.gray,
            positions[:, :, None, :] + steps[None, None, :, None] * n[:, None, None, :] / self.g,
        )
        channels = []
        for i in range(4):
            delta = samples[:, :, 8 - i] - samples[:, :, i]
            channels.extend(
                [
                    delta.mean(1),
                    abs(delta.mean(1)),
                    (delta > 0.035).mean(1),
                    (delta < -0.035).mean(1),
                    np.minimum(abs(delta), 0.35).mean(1),
                ]
            )
        return np.column_stack(channels)


def spans(graph, g):
    faces = [Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]]
    native = {
        tuple(sorted(tuple(np.round(p, 3)) for p in q["points"])): q for q in graph["lines"]
    }
    visible = [np.asarray(q["points"]) for q in graph["lines"]]
    result = []
    for i, j, p in fold_spans(faces, g):
        kind = native.get(tuple(sorted(tuple(np.round(x, 3)) for x in p)))
        if kind is None and visible:
            from .roof_junction_completion import proximity

            if proximity(p[None], visible, g)[0] > 0.40:
                continue
        if np.linalg.norm(p[1] - p[0]) * g < 0.36:
            continue
        result.append((p, i, j, kind))
    return result


def edge_context(obs, graph, options):
    if not options:
        return []
    p = np.array([q[0] for q in options])
    ds = obs.rim[None, None, :, :] - p[:, :, None, :]
    d = np.linalg.norm(ds, axis=-1) * obs.g
    nearest = np.argmin(d, axis=-1)
    ci = d.min(-1)
    ring = obs.rim
    seg = np.roll(ring, -1, axis=0) - ring
    seg /= np.maximum(np.linalg.norm(seg, axis=1)[:, None], 1e-8)
    # Exterior rings in saved scenes can have either winding.
    area = np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - ring[:, 1] * np.roll(ring[:, 0], -1))
    v = np.roll(seg, 1, axis=0)
    turns = (v[:, 0] * seg[:, 1] - v[:, 1] * seg[:, 0]) * np.sign(area)
    near_turn = np.where(ci < 0.55, turns[nearest], 0.0)
    direc = p[:, 1] - p[:, 0]
    direc /= np.maximum(np.linalg.norm(direc, axis=1)[:, None], 1e-8)
    mid = p.mean(1)
    origins = ring[None, :, :] - mid[:, None, :]
    norm = seg[:, ::-1] * [-1, 1]
    perpendicular = abs(np.einsum("ijk,jk->ij", origins, norm)) * obs.g
    ahead = abs(direc @ seg.T)
    parts = []
    for idx, (_path, i, j, q) in enumerate(options):
        areas = sorted(graph["roofFaces"][k]["areaM2"] for k in (i, j))
        parts.append(
            [
                *np.eye(4)[0 if q is None else 1 + KINDS.index(q["kind"])],
                np.log1p(areas[0]),
                np.log1p(areas[1]),
                min(ci[idx].min(), 4),
                min(ci[idx].max(), 4),
                near_turn[idx].min(),
                near_turn[idx].max(),
                max(ahead[idx]),
                np.min(np.where(ahead[idx] > 0.92, perpendicular[idx], 20), initial=20),
                len(graph["roofFaces"]),
                len(graph["lines"]),
            ]
        )
    return np.column_stack([obs.matrix(p), np.array(parts)])


def evaluate_head(x, weights):
    # Stored standardisation is fit exclusively on the training buildings.
    x = np.clip((x - weights["mean"]) / weights["scale"], -6.0, 6.0)
    return np.tanh(x @ weights["linear"] + weights["bias"]) @ weights["out"] + weights["offset"]
