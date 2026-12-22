"""Locate the end of a straight roof fold on its original photograph, including a turn into another crease."""

import numpy as np

from .training.train_vicmap_long_folds import endpoint_score
from .vicmap_junction_ends import KINDS, Photo, sample

# Stations are signed distances out from the observed tip. Zero always preserves the original tip.
STATIONS = np.arange(-14, 11, dtype=float) * 0.20
ZERO = 14
ANGLES = np.deg2rad(np.arange(16) * 22.5)


class StopPhoto(Photo):
    def __init__(self, image, roof, g):
        super().__init__(image, roof, g)
        ring = np.asarray(roof.simplify(0.23 / g).exterior.coords)[:-1]
        pre = np.roll(ring, 1, axis=0) - ring
        post = np.roll(ring, -1, axis=0) - ring
        cos = np.sum(pre * post, axis=1) / np.maximum(
            np.linalg.norm(pre, axis=1) * np.linalg.norm(post, axis=1), 1.0e-6
        )
        turn = pre[:, 0] * post[:, 1] - pre[:, 1] * post[:, 0]
        if not roof.exterior.is_ccw:
            turn *= -1
        self.corners = [ring[(cos > -0.7) & (s * turn > 0)] for s in (1, -1)]
        self.layers = np.dstack((self.bands, self.eave)).astype("float32")

    def features(self, centres, outward, kinds):
        """Evaluate the same physical neighborhood for an observed, extended, or trimmed tip."""
        p, u = np.asarray(centres), np.asarray(outward)
        v = u[:, ::-1] * [-1, 1]
        fan = (
            u[:, None] * np.cos(ANGLES)[None, :, None] + v[:, None] * np.sin(ANGLES)[None, :, None]
        )
        normal = fan[:, :, ::-1] * [-1, 1]
        radii = np.array([0.28, 0.58, 0.96, 1.45, 2.05])
        ray = p[:, None, None] + fan[:, :, None] * radii[None, None, :, None] / self.g
        off = np.array([-0.48, -0.21, 0, 0.21, 0.48])
        grid = (
            ray[:, :, :, None] + normal[:, :, None, None] * off[None, None, None, :, None] / self.g
        )
        values = sample(self.layers[:, :, 0], grid)
        cols = [np.asarray(kinds), *sample(self.layers, p[:, None])[:, 0].T[2:]]
        for step in (1, 2):
            lo, centre, hi = (
                values[:, :, :, 2 - step],
                values[:, :, :, 2],
                values[:, :, :, 2 + step],
            )
            diff, cap = hi - lo, centre - 0.5 * (lo + hi)
            for sl in (slice(0, 3), slice(2, 5)):
                strength = np.maximum(
                    np.abs(diff[:, :, sl].mean(2)), 1.65 * np.abs(cap[:, :, sl].mean(2))
                )
                # Preserve the signed forward/backward distinction and remove arbitrary left/right orientation.
                cols.extend([strength[:, 0], strength[:, 8], strength[:, 8] - strength[:, 0]])
                for angular in ([1, 15], [2, 3, 13, 14], [4, 5, 11, 12], [6, 7, 9, 10]):
                    cols.extend([strength[:, angular].max(1), strength[:, angular].mean(1)])
                cols.extend([cap[:, 0, sl].mean(1), cap[:, 8, sl].mean(1)])
        eaves = sample(self.eave, ray[:, :, [0, 2, 4]])
        for angular in ([0], [8], [4, 12], [2, 6, 10, 14]):
            cols.extend(eaves[:, angular].min(1).T)
            cols.extend(eaves[:, angular].max(1).T)
        for corners in self.corners:
            if len(corners):
                delta = (corners[None] - p[:, None]) * self.g
                dist = np.linalg.norm(delta, axis=2)
                near = delta[np.arange(len(p)), np.argmin(dist, axis=1)]
                cols.extend([dist.min(1), (near * u).sum(1), np.abs((near * v).sum(1))])
            else:
                cols.extend([np.full(len(p), 40.0), np.zeros(len(p)), np.full(len(p), 40.0)])
        return np.column_stack(cols).astype("float32")


def units(paths):
    v = paths[:, 1] - paths[:, 0]
    return v / np.maximum(np.linalg.norm(v, axis=1)[:, None], 1.0e-8)


def scan(frame, paths, kinds, weights):
    """Compare candidate stops on both sides of each original tip. Coordinates are never label inputs."""
    paths = np.asarray(paths, float).reshape(-1, 2, 2)
    u = units(paths)
    grid = paths[:, 1:2] + u[:, None] * STATIONS[None, :, None] / frame.g
    N = len(STATIONS)
    xx = frame.features(grid.reshape(-1, 2), np.repeat(u, N, axis=0), np.repeat(kinds, N))
    scores = endpoint_score(weights, xx).reshape(-1, N)
    eaves = sample(frame.eave, grid)
    return scores, eaves


def best_stop(scores, length, eaves, penalty):
    # Slightly average adjacent samples to avoid choosing an isolated roof tile or vent highlight.
    s = np.asarray(scores).copy()
    s[1:-1] = 0.25 * s[:-2] + 0.5 * s[1:-1] + 0.25 * s[2:]
    objective = s - penalty * np.abs(STATIONS)
    minimum = max(1.10, length * 0.48)
    objective[(length + STATIONS < minimum) | (eaves < -0.12)] = -np.inf
    objective[ZERO] = s[ZERO]
    i = int(np.argmax(objective))
    return float(STATIONS[i]), float(objective[i] - objective[ZERO]), float(s[i])


def free_tip(frame, path, others):
    point = path[1]
    if sample(frame.eave, point.reshape(1, 1, 2)).item() < 0.46:
        return False
    if len(others):
        a = others[:, 0]
        v = others[:, 1] - a
        t = ((point - a) * v).sum(1) / np.maximum((v * v).sum(1), 1.0e-8)
        dist = np.linalg.norm(point - (a + np.clip(t, 0, 1)[:, None] * v), axis=1)
        if min(dist) * frame.g < 0.36:
            return False
    return True


def safe_move(frame, edge, new_end, others):
    """Keep internal junctions attached, and reject extensions through another fold or across the eave."""
    from shapely.geometry import LineString

    g = frame.g
    new = np.array([edge[0], new_end])
    if sample(frame.eave, np.linspace(*new, 25)[None]).min() < min(
        -0.25, sample(frame.eave, edge[None]).min() - 0.05
    ):
        return False
    edit = LineString([edge[1], new_end])
    for other in others:
        # Ignore near-parallel neighbors unless the edited interval reaches their endpoint.
        a = LineString(other)
        if edit.intersects(a) or any(edit.distance(a.boundary.geoms[i]) * g < 0.15 for i in (0, 1)):
            return False
    return True


def prepare(frame, lines, weights):
    choices = []
    paths = np.array([[q["points"][0], q["points"][-1]] for q in lines], float).reshape(-1, 2, 2)
    for n, q in enumerate(lines):
        if (
            q.get("source")
            not in ("native junction termination", "native crease", "native learned fold field")
            or q["kind"] not in KINDS
            or len(q["points"]) != 2
        ):
            continue
        others = np.delete(paths, n, 0)
        for j, p in enumerate([paths[n, ::-1], paths[n]]):
            if np.linalg.norm(p[1] - p[0]) * frame.g >= 2.0 and free_tip(frame, p, others):
                choices.append((n, j, p, KINDS.index(q["kind"])))
    if not choices:
        return []
    p = np.array([q[2] for q in choices])
    scores, dist = scan(frame, p, [q[3] for q in choices], weights)
    return [(n, j, scores[k], dist[k]) for k, (n, j, _, _) in enumerate(choices)]


def draw(frame, lines, choices, option):
    after = list(lines)
    edits = []
    original = np.array([[q["points"][0], q["points"][-1]] for q in lines], float).reshape(-1, 2, 2)
    operations = []
    for n, j, scores, dist in choices:
        q = lines[n]
        if option["scope"] == "junction" and q.get("source") != "native junction termination":
            continue
        if option["scope"] == "ridges" and q["kind"] != "ridge":
            continue
        length = np.linalg.norm(original[n, 1] - original[n, 0]) * frame.g
        shift, gain, strength = best_stop(scores, length, dist, option["penalty"])
        if gain > option["gain"] and abs(shift) >= 0.39:
            operations.append((gain, n, j, shift, strength))
    for gain, n, j, shift, strength in sorted(operations, reverse=True):
        p = np.array(after[n]["points"], float)
        axis = original[n, j] - original[n, 1 - j]
        new = p[j] + shift / frame.g * axis / np.linalg.norm(axis)
        others = np.array(
            [[q["points"][0], q["points"][-1]] for i, q in enumerate(after) if i != n]
        ).reshape(-1, 2, 2)
        if np.linalg.norm(new - p[1 - j]) * frame.g < max(
            1.1, 0.48 * np.linalg.norm(axis) * frame.g
        ) or not safe_move(frame, p[[1 - j, j]], new, others):
            continue
        p[j] = new
        after[n] = dict(after[n], points=p.round(5).tolist())
        edits.append(
            dict(
                line=n,
                end=j,
                shiftM=round(shift, 3),
                gain=round(gain, 5),
                strength=round(strength, 5),
            )
        )
    return after, edits
