"""Image-first valley candidates, including short creases within a roof face and their full spans."""

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon

from . import aerial_valley_evidence as previous
from . import direct_roof_crests as crests
from . import fold_retrace
from . import valley_branches as branch
from . import valley_recovery_evidence as neural

SOURCES = (
    "native",
    "smoothed",
    "linked",
    "outlet",
    "inward_corner",
    "opposite_arm",
    "recurring_arm",
    "existing",
    "crest",
    "skeleton",
    "colour_edge",
    "mirrored_return",
)
EXTRA = (
    "native",
    "smoothed",
    "linked",
    "outlet",
    "crest",
    "skeleton",
    "native_span",
    "native_angle",
    "native_offset",
    "native_valley",
    "native_hip",
    "native_ridge",
    "outlet_alignment",
    "nearby_valleys",
    "nearby_hips",
    "nearby_ridges",
    "sun_strength",
    "face_phase",
    "phase_consistency",
    "band_width",
    "symmetric_darkness",
    "transverse_gradient",
    "hip_field",
    "ridge_field",
    "hip_direction",
    "ridge_direction",
    "roof_width",
    "gsd",
    "colour_edge",
    "mirrored_return",
)
NAMES = (*previous.NAMES, *EXTRA)
EMPTY = np.empty((0, 2, 2))


@dataclass
class Set:
    points: np.ndarray  # Original scene pixels.
    kinds: list
    groups: list
    features: np.ndarray


class Frame(previous.View):
    @cached_property
    def optical(self):
        p, x = fold_retrace.extract(self.photo, self.roof, self.g)
        scores = (
            fold_retrace.probabilities(x, fold_retrace._checkpoint()[0])
            if len(p)
            else np.empty((0, 4))
        )
        return p * self.g, scores

    @cached_property
    def native(self):
        return self.optical[0]

    def illumination(self):
        # Eave-adjacent faces typically fall toward the boundary. Estimate the illumination
        # direction on this building; independent of flight rotation and hemisphere.
        ring = np.array(self.simple.exterior.coords) * self.g
        a, b = ring[:-1], ring[1:]
        u, span = previous.unit(np.stack((a, b), axis=1))
        use = span >= 1.3
        if use.sum() < 3:
            return np.zeros(2)
        n = previous.normal(u[use])
        a, b = a[use], b[use]
        xy = (
            a[:, None]
            + (b - a)[:, None] * np.linspace(0.22, 0.78, 5)[None, :, None]
            + 0.65 * n[:, None]
        )
        signal = np.median(self.sample(xy), axis=1)
        weight = np.sqrt(np.minimum(span[use], 12))
        design = np.column_stack((-n, np.ones(len(n))))
        if np.linalg.matrix_rank(design) < 3:
            return np.zeros(2)
        solution = np.linalg.lstsq(design * weight[:, None], signal * weight, rcond=None)[0][:2]
        return np.clip(solution, -55, 55)


def colour_edges(view):
    """Trace colour boundaries and end them at independently detected image corners."""
    raw = []
    shape = (
        int(view.origin[0]),
        int(view.origin[1]),
        int(view.origin[0] + view.grey.shape[1]),
        int(view.origin[1] + view.grey.shape[0]),
    )
    rgb = np.asarray(view.photo.crop(shape).convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    for source in (lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]):
        for blur in (0.06, 0.18):
            im = cv2.GaussianBlur(source, (0, 0), max(0.5, blur / view.g))
            lo, hi = np.percentile(im, [3, 97])
            if hi - lo < 3:
                continue
            im = np.clip((im.astype(float) - lo) * (255 / max(hi - lo, 10)), 0, 255).astype(
                np.uint8
            )
            edges = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(im)[0]
            if edges is not None:
                raw.append((edges.reshape(-1, 2, 2) + view.origin) * view.g)
    if not raw:
        return []
    raw = np.concatenate(raw)
    length = previous.unit(raw)[1]
    opt = raw[
        (length >= max(0.8, 4 * view.g))
        & (length < 20)
        & shapely.covers(view.safe, shapely.linestrings(raw))
    ]
    fine = fold_retrace.extract(view.photo, view.roof, view.g, fine=True)[0] * view.g
    if len(fine):
        opt = np.concatenate((opt, fine))
    if not len(opt):
        return []
    # Independently detected changes of direction provide stops within the footprint.
    corners = cv2.goodFeaturesToTrack(
        view.grey,
        maxCorners=100,
        qualityLevel=0.045,
        minDistance=max(2, 0.58 / view.g),
        blockSize=3,
    )
    if corners is not None:
        anchors = (corners.reshape(-1, 2) + view.origin) * view.g
        anchors = anchors[shapely.covers(view.safe, shapely.points(anchors))]
    else:
        anchors = np.zeros((0, 2))
    anchors = np.concatenate((anchors, view.corners, view.convex))
    more = []
    if len(anchors):
        for p in opt:
            u, sz = previous.unit(p)
            along = (anchors - p[0]) @ u
            off = np.abs((anchors - p[0]) @ previous.normal(u))
            near = np.where((off < 0.43) & (along > -0.95) & (along < sz + 0.95))[0]
            ends = (
                sorted(near, key=lambda i: abs(along[i]) + off[i])[:1]
                + sorted(near, key=lambda i: abs(along[i] - sz) + off[i])[:1]
            )
            if len(set(ends)) == 2:
                q = anchors[ends]
                if (
                    max(np.linalg.norm(q - p, axis=1)) <= 1.25
                    and min(np.linalg.norm(q - p, axis=1)) > 0.10
                ):
                    more.append(q)
    if more:
        opt = np.concatenate((opt, more))
    _, keep = np.unique(
        np.rint(np.asarray([sorted(p.tolist()) for p in opt]).reshape(-1, 4) / 0.2).astype(int),
        axis=0,
        return_index=True,
    )
    opt = opt[np.sort(keep)]
    rank = view.strength(opt) + 0.75 * np.minimum(previous.unit(opt)[1], 8)
    return opt[np.argsort(-rank, kind="stable")[:120]]


def mirrored_returns(view, layers):
    """Use a photographed crease and an adjoining axis to propose the other side of a dormer."""
    opt = view.native
    g = view.g
    lines = layers["automatic"]["lines"]
    extra = [np.array(r["points"]) * g for r in lines]
    if extra:
        opt = np.concatenate((np.array(extra), opt))
    if not len(opt):
        return []
    u, span = previous.unit(opt)
    pot = []
    for j, axis in enumerate(opt[:70]):
        t = (opt - axis[0]) @ u[j]
        off = np.abs((opt - axis[0]) @ previous.normal(u[j]))
        near = (off < 0.80) & (t > -0.7) & (t < span[j] + 0.7)
        angle = np.abs(u @ u[j])
        for i, k in zip(
            *np.nonzero(
                near
                & (angle[:, None] > 0.18)
                & (angle[:, None] < 0.91)
                & (span[:, None] >= 1.4)
                & (span[:, None] <= 11)
            ),
            strict=True,
        ):
            at = axis[0] + u[j] * np.clip(t[i, k], 0, span[j])
            v = opt[i, 1 - k] - opt[i, k]
            q = at + 2 * (v @ u[j]) * u[j] - v
            if np.linalg.norm(opt[i, k] - at) > 0.95:
                continue
            pot.append([at, q])
    if not pot:
        return []
    p = np.array(pot)
    p = p[shapely.covers(view.safe, shapely.linestrings(p))]
    if not len(p):
        return []
    _, idx = np.unique(np.rint(p.reshape(-1, 4) / 0.22), axis=0, return_index=True)
    p = p[np.sort(idx)]
    s = view.strength(p) + 1.1 * view.support(p)[:, 0] + 0.4 * np.minimum(8, previous.unit(p)[1])
    return p[np.argsort(-s, kind="stable")[:75]]


def evidence_sources(view, layers):
    candidates = []

    def add(points, kind):
        start = len(candidates)
        for i, q in enumerate(points, start):
            candidates.append(previous.Hypothesis(q, kind, f"{kind}-{i}", (0, 0, 1, 0, 0)))

    add(view.native, "native")
    # Alternate extents help when the painted/metal seam stops just before the roof edge.
    extended = []
    for p in view.native:
        u, length = previous.unit(p)
        q = p.copy()
        for k, direction in ((0, -u), (1, u)):
            hits = view.boundary_hits(p[k], direction[None], min(2.4, 0.45 * length))
            if hits and view.safe.covers(shapely.LineString([p[1 - k], hits[0][1]])):
                q[k] = hits[0][1]
        if np.linalg.norm(q - p, axis=1).max() >= 0.22 and view.safe.covers(shapely.LineString(q)):
            extended.append(q)
    add(extended, "outlet")
    soft = view.raw[len(view.native) :]
    if len(soft):
        # Retain multiple scales, angles and depths while limiting repeated tile texture.
        strength = view.strength(soft) + np.minimum(8, previous.unit(soft)[1]) * 0.7
        add(soft[np.argsort(-strength, kind="stable")[:64]], "smoothed")
    skeleton = view.skeleton / view.g
    raw = branch._optical(view.grey, view.origin, view.roof, view.g)
    if len(raw):
        junctions = branch._junctions(raw, view.g)
        linked = branch._linked(view.grey, view.origin, view.roof, raw, junctions, skeleton, view.g)
        add(linked[:75] * view.g, "linked")
        variants, source = branch._hypotheses(
            raw, skeleton, junctions, view.corners / view.g, view.rays, [], view.g
        )
        add(variants[(source == 3) | (source == 4)][:72] * view.g, "linked")
    add(view.skeleton, "skeleton")
    add(colour_edges(view), "colour_edge")
    add(mirrored_returns(view, layers), "mirrored_return")
    candidates.extend(previous.corner_arms(view))
    candidates.extend(previous.common_junctions(view))
    candidates.extend(previous.recurring_arms(view, layers))
    # Preserve the exact extent of incumbent and review-only lines for rescoring.
    priority = []
    seen = set()
    for layer in layers.values():
        for r in layer["lines"]:
            p = np.asarray(r["points"]) * view.g
            key = (r["id"], tuple(p.flat))
            if key in seen:
                continue
            seen.add(key)
            kind = "existing" if r["kind"] == "valley" else "crest"
            priority.append(previous.Hypothesis(p, kind, r["id"], (0, 0, 1, 0, r.get("score", 0))))
    # Retain exact originals even if multiple layers disagree. Competing proposals
    # within a fifth of a metre share only one training/inference example.
    output = priority.copy()

    def key(p):
        return tuple(np.rint(np.asarray(sorted(p.tolist())) / 0.16).astype(int).flat)

    used = {key(r.points) for r in priority}
    for r in candidates:
        k = key(r.points)
        if k not in used:
            output.append(r)
            used.add(k)
    if not output:
        return []
    coords = np.array([r.points for r in output])
    lens = previous.unit(coords)[1]
    ok = (
        (lens >= max(0.85, 4 * view.g))
        & (lens <= 30)
        & shapely.covers(view.safe, shapely.linestrings(coords))
    )
    return [r for r, f in zip(output, ok, strict=True) if f]


def similarity(p, q):
    """Continuous angular, lateral and longitudinal agreement between finite segments."""
    u, length = previous.unit(p)
    v, span = previous.unit(q)
    ang = np.abs(u @ v.T)
    delta = q[None] - p[:, None, :1]
    along = np.einsum("ijpk,ik->ijp", delta, u)
    ov = np.maximum(0, np.minimum(length[:, None], along.max(2)) - np.maximum(0, along.min(2)))
    offset = abs(np.einsum("ijk,ik->ij", delta.mean(2), previous.normal(u)))
    score = (
        np.exp(-(((1 - ang) / 0.035) ** 2) - (offset / 0.55) ** 2)
        * ov
        / np.maximum(length[:, None], span)
    )
    return score, ang, offset


def extra_features(view, rows, layers):
    p = np.array([r.points for r in rows])
    u, length = previous.unit(p)
    kinds = np.asarray([r.kind for r in rows])
    native, types = view.optical
    if len(native):
        score, angles, offset = similarity(p, native)
        i = np.arange(len(p))
        best = score.argmax(1)
        agreement = score[i, best]
        optics = [
            agreement,
            angles[i, best],
            np.minimum(4, offset[i, best]),
            *(types[best, k] * agreement for k in (3, 2, 1)),
        ]
    else:
        optics = np.zeros((6, len(p)))
    corners = view.corners
    if len(corners):
        displacement = p[:, :, None] - corners
        distance = np.linalg.norm(displacement, axis=3)
        aligned = np.stack((u @ view.rays.T, -u @ view.rays.T), axis=1)
        alignment = np.max(np.maximum(0, aligned) * np.exp(-distance / 1.1), axis=(1, 2))
    else:
        alignment = np.zeros(len(p))
    neighbours = []
    for kind in ("valley", "hip", "ridge"):
        other = [r["points"] for r in layers["automatic"]["lines"] if r["kind"] == kind]
        neighbours.append(
            similarity(p, np.array(other) * view.g)[0].max(1) if other else np.zeros(len(p))
        )
    n = previous.normal(u)
    sun = view.illumination()
    stations = p[:, :1] + (p[:, 1:] - p[:, :1]) * np.linspace(0.18, 0.82, 7)[None, :, None]
    widths = np.array([-1.15, -0.67, -0.31, 0, 0.31, 0.67, 1.15])
    pixels = view.sample(stations[:, :, None] + n[:, None, None] * widths[None, None, :, None])
    left, mid, right = pixels[:, :, 1], pixels[:, :, 3], pixels[:, :, 5]
    light_projection = (-n @ sun) / (np.linalg.norm(sun) + 7)
    gradient = right - left
    phase = light_projection[:, None] * gradient
    outer = pixels[:, :, 6] - pixels[:, :, 0]
    shade = [
        np.full(len(p), np.linalg.norm(sun)),
        np.median(phase, axis=1),
        np.mean(phase > 3, axis=1),
        np.median(abs(outer) - abs(gradient), axis=1),
        np.median(np.minimum(left, right) - mid, axis=1),
        np.median(abs(gradient), axis=1),
    ]
    chip, origin, step = neural.roof_chip(view.photo, view.roof, view.g)
    _, fields = crests.aligned_fields(chip, crests.registered(crests.REGISTRATION.read_bytes())[0])
    metric_p = p / view.g
    hip = neural.field_features(metric_p, fields[8:16], origin, step, view.g)
    ridge = neural.field_features(metric_p, fields[:8], origin, step, view.g)
    return np.column_stack(
        (
            *(kinds == k for k in EXTRA[:6]),
            *optics,
            alignment,
            *neighbours,
            *shade,
            hip[1],
            ridge[1],
            hip[3],
            ridge[3],
            np.full(len(p), np.sqrt(view.metric.area)),
            np.full(len(p), view.g),
            kinds == "colour_edge",
            kinds == "mirrored_return",
        )
    )


def pool(photo, roof, g, layers):
    if (
        not isinstance(roof, Polygon)
        or roof.is_empty
        or not roof.is_valid
        or not 0.035 <= g <= 0.40
        or not 28 <= roof.area * g * g <= 1800
        or min(roof.bounds[:2]) < 1
        or np.any(np.asarray(roof.bounds[2:]) >= np.asarray(photo.size) - 1)
    ):
        return Set(EMPTY, [], [], np.empty((0, len(NAMES)), np.float32))
    view = Frame(photo, roof, g)
    rows = evidence_sources(view, layers)
    if not rows:
        return Set(EMPTY, [], [], np.empty((0, len(NAMES)), np.float32))
    x = np.column_stack((previous.features(view, rows), extra_features(view, rows, layers))).astype(
        np.float32
    )
    if x.shape[1] != len(NAMES) or not np.isfinite(x).all():
        raise ValueError("Invalid image evidence for a valley")
    return Set(
        np.array([r.points / g for r in rows]), [r.kind for r in rows], [r.group for r in rows], x
    )
