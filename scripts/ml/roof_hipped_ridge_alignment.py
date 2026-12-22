"""Recover the bearing of a short ridge between a photographed hip cap and its next junction."""

from collections import defaultdict

import numpy as np
from shapely.geometry import Point

from .roof_fold_evidence import KINDS, evaluate_head


def cap_groups(lines, roof, g):
    rim = np.asarray(roof.exterior.coords[:-1])
    nodes = defaultdict(list)

    def bucket(p):
        return tuple(np.round(np.asarray(p) * g / 0.025).astype(int))

    for q in lines:
        if q.get("faceSpans"):
            continue
        p = np.asarray(q["points"], float)
        for a, b in (p, p[::-1]):
            nodes[bucket(a)].append((q["kind"], a, b))
    out = []
    for attached in nodes.values():
        crest = [s for s in attached if s[0] == "ridge"]
        hips = [s for s in attached if s[0] == "hip"]
        if len(attached) != 3 or len(hips) != 2 or len(crest) != 1:
            continue
        a, b = crest[0][1:]
        if not 0.54 <= np.linalg.norm(b - a) * g <= 7.0:
            continue
        x, y = [s[2] for s in hips]
        corners = [np.argmin(np.linalg.norm(rim - v, axis=1)) for v in (x, y)]
        if any(np.linalg.norm(rim[i] - v) * g > 0.32 for i, v in zip(corners, (x, y), strict=True)):
            continue
        if (corners[0] - corners[1]) % len(rim) not in (1, len(rim) - 1):
            continue
        e = rim[corners]
        length = np.linalg.norm(e[1] - e[0])
        w = length * g
        if not 1.4 <= w <= 18:
            continue
        u = (e[1] - e[0]) / length
        n = u[::-1] * [-1, 1]
        mid = e.mean(0)
        if (a - mid) @ n < 0:
            n = -n
        d = (a - mid) @ n / length
        v = b - a
        cos = v @ n / np.linalg.norm(v)
        if not 0.22 <= d <= 0.9 or abs((a - mid) @ u) / length > 0.20 or cos < 0.82:
            continue
        if roof.boundary.distance(Point(b)) * g < 0.22:
            continue
        other = [s for s in nodes[bucket(b)] if np.linalg.norm(s[2] - a) * g > 0.08]
        out.append((a, b, e, u, n, other, w, cos))
    return out


def proposals(obs, graph, head, image_blend=0.25):
    offers = []
    for a, b, e, u, n, other, _width, cos in cap_groups(graph["lines"], obs.roof, obs.g):
        if cos > np.cos(np.deg2rad(5.0)) or not other:
            continue
        g = obs.g
        mid = e.mean(0)
        seed = np.stack([a, b])
        lateral = np.clip(np.mean((seed - mid) @ u) * g, -0.36, 0.36)
        # Both crest endpoints share one bearing. Depth and a small common offset
        # remain free, so unequal-pitch end caps can use their own photographed apex.
        shifts = (
            np.array(
                np.meshgrid(
                    [-0.18, 0, 0.18], [-0.54, -0.27, 0, 0.27, 0.54], [-0.45, -0.22, 0, 0.22, 0.45]
                )
            )
            .reshape(3, -1)
            .T
        )
        proj = (seed - mid) @ n
        q = (
            mid
            + (proj[None, :, None] + shifts[:, 1:, None] / g) * n
            + (lateral + shifts[:, :1])[:, :, None] * u / g
        )
        ok = (np.max(np.linalg.norm(q - seed, axis=2), axis=1) * g < 0.85) & (
            (q[:, 1] - q[:, 0]) @ n * g > 0.47
        )
        q = np.concatenate([seed[None], q[ok]])
        if len(q) < 2:
            continue
        other = [s for s in other if np.linalg.norm(s[2] - b) * g > 0.44]
        paths = [
            q,
            *(np.stack([q[:, 0], np.broadcast_to(p, q[:, 0].shape)], axis=1) for p in e),
            *(np.stack([q[:, 1], np.broadcast_to(p, q[:, 1].shape)], axis=1) for _, _, p in other),
        ]
        kinds = [0, 1, 1, *[KINDS.index(s[0]) for s in other]]
        paths = np.stack(paths, axis=1)
        d = paths[:, :, 1] - paths[:, :, 0]
        norm = np.maximum(np.linalg.norm(d, axis=2), 1e-8)
        bearing = np.einsum("ijk,jk->ij", d, d[0]) / (norm * norm[0])
        z = evaluate_head(obs.matrix(paths.reshape(-1, 2, 2)), head).reshape(len(q), len(kinds), 4)
        photo = 0.53 * z[:, :, 3] + 0.47 * z[:, np.arange(len(kinds)), kinds]
        direction = np.clip(np.einsum("ij,j->i", q[:, 1] - q[:, 0], n) / (norm[:, 0]), -1, 1)
        angular = 1.4 * np.sqrt(np.maximum(0.0, 1 - direction**2))
        score = (
            np.average(photo - 0.65 * (1 - bearing), axis=1, weights=np.minimum(norm[0] * g, 4))
            - angular
        )
        score -= 0.046 * g * np.linalg.norm(q - seed, axis=2).mean(1)
        score[np.any(bearing[:, 1:] < 0.94, axis=1)] = -np.inf
        j = int(np.argmax(score))
        if j and score[j] > score[0]:
            perpendicular = mid + proj[:, None] * n + lateral * u / g
            corrected = perpendicular + image_blend * (q[j] - perpendicular)
            moves = {tuple(np.round(p, 5)): v for p, v in zip(seed, corrected, strict=True)}
            offers.append((float(score[j] - score[0]), moves))
    return sorted(offers, key=lambda x: -x[0])
