"""Reconcile a valley terminating on a roof fold with an inward eave corner on the same image."""

from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Point

from . import vicmap_valley_conflicts as conflict

KINDS = conflict.KINDS


class ReturnPhoto(conflict.Evidence):
    def __init__(self, image, roof, g):
        super().__init__(image, roof, g)
        ring = roof.simplify(0.19 / g).exterior
        xy = np.asarray(ring.coords)[:-1]
        self.corner_axes = []
        for p in self.notches:
            i = np.argmin(np.linalg.norm(xy - p, axis=1))
            left = conflict.unit(np.array([p, xy[(i - 1) % len(xy)]]))
            right = conflict.unit(np.array([p, xy[(i + 1) % len(xy)]]))
            axis = -(left + right)
            self.corner_axes.append((left, right, axis / max(np.linalg.norm(axis), 1.0e-8)))
        self.boundary = roof.boundary

    def orient(self, path):
        if not len(self.notches):
            return None
        ds = np.linalg.norm(path[:, None] - self.notches[None], axis=2)
        end, corner = np.unravel_index(ds.argmin(), ds.shape)
        if ds[end, corner] * self.g > 2.1:
            return None
        return path[[1 - end, end]], corner

    def geometry(self, p, index):
        g = self.g
        u = conflict.unit(p)
        left, right, bisector = self.corner_axes[index]
        d = (self.notches[index] - p[1]) * g
        near = conflict.junction.sample(self.eave, p[None])[0]
        return np.array(
            [
                conflict.length(p, g),
                *near,
                np.linalg.norm(d),
                d @ u,
                abs(d @ (u[::-1] * [-1, 1])),
                -bisector @ u,
                min(abs(left @ u), abs(right @ u)),
                max(abs(left @ u), abs(right @ u)),
                left @ right,
            ]
        )

    def evidence(self, segments):
        if not segments:
            return np.empty((0, 0))
        paths = np.array([p for p, _ in segments])
        axes = np.array([conflict.unit(p) for p in paths])
        norms = axes[:, ::-1] * [-1, 1]
        # Photometric continuity inside each face at the far end, middle and roof return.
        depths = np.linspace(0.08, 0.94, 13)
        offsets = np.array([-0.95, -0.58, -0.32, -0.16, 0, 0.16, 0.32, 0.58, 0.95])
        centre = paths[:, :1] + (paths[:, 1:] - paths[:, :1]) * depths[None, :, None]
        grid = centre[:, :, None] + norms[:, None, None] * offsets[None, None, :, None] / self.g
        values = conflict.junction.sample(self.bands, grid)
        cols = [np.vstack([self.geometry(p, index) for p, index in segments])]
        for j in (1, 2, 3):
            for scale in (0, 1):
                luminance = values[:, :, :, scale]
                contrast = luminance[:, :, 4 + j] - luminance[:, :, 4 - j]
                cap = luminance[:, :, 4] - 0.5 * (luminance[:, :, 4 + j] + luminance[:, :, 4 - j])
                for a in (contrast, cap):
                    parts = np.stack([v.mean(1) for v in np.array_split(a, 3, axis=1)], axis=1)
                    cols.extend(
                        [
                            np.abs(parts),
                            np.abs(parts.mean(1))[:, None],
                            np.abs(np.sign(a).mean(1))[:, None],
                        ]
                    )
        strips = self.descriptors(paths)
        cols.extend([strips[:, :12], strips[:, 36:]])
        return np.column_stack(cols).astype("float32")


def strength(frame, segments, weights):
    logits = conflict.endpoint_score(weights, frame.evidence(segments))
    return 1 / (1 + np.exp(-np.clip(logits, -30, 30)))


def variants(frame, arrangement):
    p = arrangement.valley
    hit = frame.orient(p)
    if hit is None:
        return []
    z, c = hit
    if np.linalg.norm(p[0] - z[0]) > 1.0e-4:
        return []  # The roof return must be at the eave end of the T.
    out = [("optical", p, c)]
    u = conflict.unit(p)
    g = frame.g
    corner = frame.notches[c]
    if np.linalg.norm(corner - p[1]) * g < 1.8 and (corner - p[1]) @ u * g >= -0.38:
        out.append(("corner", np.array([p[0], corner]), c))
    reach = LineString([p[1] - 0.10 * u / g, p[1] + 1.80 * u / g])
    intersection = reach.intersection(frame.boundary)
    if not intersection.is_empty:
        hits = list(intersection.geoms) if hasattr(intersection, "geoms") else [intersection]
        points = [np.array(z.coords[0]) for z in hits if z.geom_type == "Point"]
        if points:
            end = min(points, key=lambda v: np.linalg.norm(v - p[1]))
            if np.linalg.norm(end - corner) * g < 1.05 and all(
                np.linalg.norm(end - q[1]) * g > 0.14 for _, q, _ in out
            ):
                out.append(("edge", np.array([p[0], end]), c))
    return out


@dataclass
class Attachment:
    event: conflict.Conflict
    points: np.ndarray
    variant: str
    confidence: float
    old_confidence: float
    connection_gain: float
    seam_score: float


def options(frame, base, events, weights):
    if not len(frame.notches):
        return []
    packets = []
    segments = []
    for e in events:
        old = conflict.path(base[e.duplicate])
        pair = frame.orient(old)
        if pair is None:
            continue
        incumbent, corner = pair
        peer = conflict.path(base[e.cross])
        cross = LineString(peer)
        old_gap = cross.distance(Point(incumbent[0])) * frame.g
        old_corner = np.linalg.norm(incumbent[1] - frame.notches[corner]) * frame.g
        for arrangement in conflict.layouts(frame, base, e):
            if arrangement.action != "valley ends":
                continue
            for tag, p, c in variants(frame, arrangement):
                if c != corner or np.linalg.norm(p[0] - e.node) > 1.0e-4:
                    continue
                if not frame.roof.buffer(0.22 / frame.g).covers(LineString(p)):
                    continue
                if any(
                    conflict.graph.conflicts(p, conflict.path(q), frame.g)
                    for i, q in enumerate(base)
                    if i not in (e.duplicate, e.cross)
                ):
                    continue
                if conflict.graph.conflicts(p, peer, frame.g):
                    continue
                gap = np.linalg.norm(p[1] - frame.notches[c]) * frame.g
                improvement = min(old_gap, 1.0) + min(old_corner, 2.0) - min(gap, 2.0)
                # The feature is measured change at the two ends. A disconnected old candidate cannot win on length alone.
                packets.append((e, p, tag, improvement))
                segments.extend([(p, c), (incumbent, c)])
    if not packets:
        return []
    scores = strength(frame, segments, weights).reshape(-1, 2)
    return [
        Attachment(e, p, tag, float(q[0]), float(q[1]), float(gain), float(e.proposal["score"]))
        for (e, p, tag, gain), q in zip(packets, scores, strict=True)
    ]


def choose(choices, policy):
    selected = []
    for q in choices:
        if (
            q.event.proposal["level"] not in policy["levels"]
            or q.seam_score < policy["optical"]
            or q.variant not in policy["variants"]
        ):
            continue
        if (
            q.confidence < policy["support"]
            or q.connection_gain <= 0.08
            or q.confidence < q.old_confidence - policy["loss"]
        ):
            continue
        # Learned support makes each option compete with the incumbent. The tie-breaker rewards a completed physical junction.
        rank = (
            q.confidence
            + 0.22 * (q.confidence - q.old_confidence)
            + 0.22 * min(q.connection_gain, 1.5)
            + 0.11 * q.seam_score
        )
        selected.append((rank, q))
    return sorted(selected, key=lambda s: s[0], reverse=True)


def apply(frame, base, choices, policy):
    lines = list(base)
    edits = []
    used = set()
    for rank, q in choose(choices, policy):
        e = q.event
        if {e.duplicate, e.cross} & used:
            continue
        p = q.points.round(5)
        if any(
            conflict.graph.conflicts(p, conflict.path(z), frame.g)
            for i, z in enumerate(lines)
            if i != e.duplicate
        ):
            continue
        proposal = dict(
            e.proposal, kind="valley", points=p.tolist(), source="learned valley attachment"
        )
        edits.append(
            dict(
                action="valley ends",
                variant=q.variant,
                duplicateIndex=e.duplicate,
                crossIndex=e.cross,
                duplicate=lines[e.duplicate],
                crossBefore=lines[e.cross],
                crossAfter=lines[e.cross],
                valley=proposal,
                node=e.node.round(5).tolist(),
                proposal=e.proposal,
                score=round(rank, 5),
                support=round(q.confidence, 5),
                priorSupport=round(q.old_confidence, 5),
                attachmentGainM=round(q.connection_gain, 4),
            )
        )
        lines[e.duplicate] = proposal
        used.update([e.duplicate, e.cross])
    return lines, edits
