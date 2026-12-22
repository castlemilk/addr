"""Image-supported roof branches measured between eaves and junctions. All coordinates are in source pixels."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from . import fold_retrace as base

WEIGHTS = Path(__file__).parent / "data/fold-model/valley-branches-v3.npz"
VERSION = "surveyed-valley-branches-v3"
SOURCES = (
    "optical",
    "short optical",
    "skeleton",
    "junction",
    "eave return",
    "prior",
    "paired junctions",
)
STATIONS = np.linspace(0.10, 0.90, 11)
OFFSETS = np.array([-1.8, -1.1, -0.60, -0.28, 0, 0.28, 0.60, 1.1, 1.8])
EMPTY = np.empty((0, 2, 2))


def _outline(roof, gsd):
    simple = orient(roof.simplify(0.30 / gsd, preserve_topology=True), sign=1)
    v = np.array(simple.exterior.coords[:-1])
    d = np.roll(v, -1, axis=0) - v
    lengths = np.linalg.norm(d, axis=1)
    unit = d / np.maximum(lengths[:, None], 1e-8)
    prev = np.roll(unit, 1, axis=0)
    turn = prev[:, 0] * unit[:, 1] - prev[:, 1] * unit[:, 0]
    # At a reflex corner the inward bisector points away from the two adjoining eaves.
    ray = prev - unit
    ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-8)
    reflex = (turn < -0.42) & (np.minimum(lengths, np.roll(lengths, 1)) * gsd > 0.65)
    return simple, v[reflex], ray[reflex], v[turn > 0.42]


def _skeleton(simple, origin, gsd):
    from py_straight_skeleton import StraightSkeletonAlgorithm
    from py_straight_skeleton.polygon_math import DegenerateLAVError, VertexNotComputedError

    class BoundedSkeleton(StraightSkeletonAlgorithm):
        def _initialize_from(self, exterior, holes):
            super()._initialize_from(exterior, holes)
            get_event = self.queue.get
            budget = 16 * (len(exterior) + sum(map(len, holes)))

            def next_event():
                nonlocal budget
                budget -= 1
                if budget < 0:
                    raise ValueError("Degenerate footprint repeatedly queued the same wavefront")
                return get_event()

            self.queue.get = next_event

    if len(simple.exterior.coords) + sum(len(r.coords) for r in simple.interiors) > 64:
        return EMPTY

    # The solver works in metres in a local frame, including small courtyard eaves.
    def ring(r):
        return ((np.asarray(r.coords[:-1]) - origin) * gsd).tolist()

    try:
        sk = BoundedSkeleton().compute_skeleton(
            exterior=ring(simple.exterior), holes=[ring(h) for h in simple.interiors]
        )
        arcs = [
            [[a.position.x, a.position.y], [b.position.x, b.position.y]]
            for a, b in sk.arc_iterator()
        ]
    except (
        ArithmeticError,
        IndexError,
        ValueError,
        RuntimeError,
        AssertionError,
        KeyError,
        DegenerateLAVError,
        VertexNotComputedError,
    ):
        return EMPTY
    return np.array(arcs).reshape(-1, 2, 2) / gsd + origin


def _unique(points, source, gsd):
    # De-duplicate both endpoints. A short arm embedded in a longer crease has a different extent.
    if len(points) == 0:
        return EMPTY, np.empty(0, int)
    a, b = points[:, 0], points[:, 1]
    rev = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
    keys = np.where(rev[:, None, None], points[:, ::-1], points)
    _, ids = np.unique(
        np.rint(keys.reshape(-1, 4) * gsd / 0.20).astype(int), axis=0, return_index=True
    )
    ids.sort()
    return points[ids], source[ids]


def _optical(gray, origin, roof, gsd):
    enhanced = cv2.createCLAHE(clipLimit=2, tileGridSize=(4, 4)).apply(gray)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    raw = []
    for channel, scale in ((gray, 1), (enhanced, 1), (enhanced, 2)):
        chip = (
            cv2.resize(channel, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            if scale > 1
            else channel
        )
        found = detector.detect(chip)[0]
        if found is not None:
            raw.extend((found.reshape(-1, 2, 2) + 0.5) / scale - 0.5 + origin)
    if not raw:
        return EMPTY
    raw = np.array(raw, dtype=float)
    size = np.linalg.norm(raw[:, 1] - raw[:, 0], axis=1)
    idx = np.flatnonzero(size >= max(0.78 / gsd, 4))
    idx = idx[np.argsort(-size[idx], kind="stable")]
    # Clip straight evidence at the eave before making junctions, and discard disconnected pieces.
    clipped = shapely.intersection(shapely.linestrings(raw[idx]), roof.buffer(-0.12 / gsd))
    raw = np.array(
        [
            [g.coords[0], g.coords[-1]]
            for g in clipped
            if g.geom_type == "LineString" and g.length * gsd >= 0.78
        ]
    ).reshape(-1, 2, 2)
    raw, _ = _unique(raw, np.zeros(len(raw)), gsd)
    return raw[:112]


def _junctions(raw, gsd):
    size, axis, _ = base._directions(raw)
    if len(raw) < 2:
        return np.empty((0, 2))
    i, j = np.triu_indices(len(raw), 1)
    u, v = axis[i], axis[j]
    diff = raw[j, 0] - raw[i, 0]

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    den = cross(u, v)
    ok = abs(den) > 0.48
    t = cross(diff, v) / np.where(ok, den, 1)
    s = cross(diff, u) / np.where(ok, den, 1)
    end = np.minimum(np.minimum(abs(t), abs(size[i] - t)), np.minimum(abs(s), abs(size[j] - s)))
    ok &= (t > -0.65 / gsd) & (t < size[i] + 0.65 / gsd)
    ok &= (s > -0.65 / gsd) & (s < size[j] + 0.65 / gsd) & (end * gsd < 0.7)
    hits = (raw[i, 0] + t[:, None] * u)[ok]
    _, ids = np.unique(np.rint(hits * gsd / 0.48).astype(int), axis=0, return_index=True)
    return hits[np.sort(ids)[:120]]


def _linked(gray, origin, roof, raw, junctions, skeleton, gsd):
    """Recover a low-contrast crease between two visible junctions, including short roof steps."""
    smooth = cv2.GaussianBlur(gray, (0, 0), max(0.75, 0.19 / gsd))
    mask = np.zeros(gray.shape, np.uint8)
    for i, ring in enumerate((roof.exterior, *roof.interiors)):
        cv2.fillPoly(
            mask, [np.rint(np.asarray(ring.coords) - origin).astype(np.int32)], 255 if i == 0 else 0
        )
    found = cv2.goodFeaturesToTrack(
        smooth, maxCorners=64, qualityLevel=0.012, minDistance=max(2.5, 0.63 / gsd), mask=mask
    )
    if found is None:
        return EMPTY
    nodes = np.concatenate(
        (found[:, 0] + origin, junctions, raw[:72].reshape(-1, 2), skeleton.reshape(-1, 2))
    )
    _, ix = np.unique(np.rint(nodes * gsd / 0.40).astype(int), axis=0, return_index=True)
    nodes = nodes[np.sort(ix)[:220]]
    i, j = np.triu_indices(len(nodes), 1)
    length = np.linalg.norm(nodes[j] - nodes[i], axis=1) * gsd
    ok = (length >= max(0.85, 4 * gsd)) & (length <= 10)
    i, j = i[ok], j[ok]
    if not len(i):
        return EMPTY
    pairs = np.stack((nodes[i], nodes[j]), axis=1)
    size, axes, normals = base._directions(pairs)
    # Sample both flanks and the crease itself. Enforce optical support along the span,
    # allowing a short gap under a cap or a bright patch of weathered roof tiles.
    sample = (pairs[:, :1] - origin) + STATIONS[None, :, None] * (pairs[:, 1:] - pairs[:, :1])
    responses = []
    for width in (0.32, 0.67):
        profiles = []
        for side in (-1, 0, 1):
            at = (sample + (side * width / gsd) * normals[:, None]).astype(np.float32)
            profiles.append(cv2.remap(smooth, at[..., 0], at[..., 1], cv2.INTER_LINEAR))
        a, b, c = np.asarray(profiles, dtype=np.float32)
        responses.append(np.maximum(abs(a - c), 1.6 * abs(b - (a + c) / 2)))
    response = np.maximum(*responses)
    strength = np.sqrt(np.maximum(0, response.mean(axis=1) * np.quantile(response, 0.25, axis=1)))
    # Retain competing directions at each endpoint; repeated parallel texture cannot use its budget.
    angle = np.arctan2(axes[:, 1], axes[:, 0]) % np.pi
    sector = np.floor(angle / (np.pi / 8)).astype(int)
    score = strength * np.minimum(1, size * gsd / 1.5)
    eligible = np.flatnonzero(score >= 2.0)
    order = eligible[np.argsort(-score[eligible], kind="stable")]
    kept, seen, counts = [], set(), np.zeros(len(nodes), int)
    for k in order:
        if (
            (i[k], sector[k]) in seen
            or (j[k], sector[k]) in seen
            or max(counts[i[k]], counts[j[k]]) >= 5
        ):
            continue
        kept.append(k)
        seen.update(((i[k], sector[k]), (j[k], sector[k])))
        counts[[i[k], j[k]]] += 1
        if len(kept) >= 96:
            break
    # Allow native edge endpoints within one metre to move onto stronger measured corners.
    # This corrects drift in a long, slightly off-angle line without shortening every line arbitrarily.
    snapped = []
    optical_nodes = raw.reshape(-1, 2)
    for line in np.concatenate((raw[:56], skeleton)):
        dist = np.linalg.norm(line[:, None] - optical_nodes, axis=2) * gsd
        choices = [np.flatnonzero((d < 0.95) & (d > 0.10)) for d in dist]
        first, second = [
            h[np.argsort(d[h], kind="stable")[:3]] for d, h in zip(dist, choices, strict=True)
        ]
        snapped.extend(
            [optical_nodes[a], optical_nodes[b]] for a in first for b in second if a != b
        )
        snapped.extend([line[0], optical_nodes[b]] for b in second[:2])
        snapped.extend([optical_nodes[a], line[1]] for a in first[:2])
    # Bridge two measured fragments when their directions and lateral offsets agree.
    _, directions, normals = base._directions(raw)
    a, b = np.triu_indices(len(raw), 1)
    diff = raw[b].mean(axis=1) - raw[a].mean(axis=1)
    close = (abs((directions[a] * directions[b]).sum(axis=1)) > 0.91) & (
        abs((diff * normals[a]).sum(axis=1)) * gsd < 0.55
    )
    for m, n in zip(a[close], b[close], strict=True):
        gap = np.linalg.norm(raw[m, :, None] - raw[n, None, :], axis=2) * gsd
        if 0.12 < gap.min() < 1.9:
            u, v = np.unravel_index(gap.argmax(), gap.shape)
            snapped.append([raw[m, u], raw[n, v]])
    # A small return can be too short for an independent line fit. Two clusters of nonparallel
    # segment ends can still measure it. Use one centroid per junction on the native photograph.
    end = raw.reshape(-1, 2)
    axis = np.repeat(directions, 2, axis=0)
    dist = np.linalg.norm(end[:, None] - end, axis=2) * gsd
    near = dist < 0.65
    supported = (near & (abs(axis @ axis.T) < 0.85)).any(axis=1)
    centers = (near @ end) / near.sum(axis=1)[:, None]
    centers = centers[supported]
    if len(centers):
        _, keep = np.unique(np.rint(centers * gsd / 0.36).astype(int), axis=0, return_index=True)
        centers = centers[np.sort(keep)]
        si, sj = np.triu_indices(len(centers), 1)
        length = np.linalg.norm(centers[sj] - centers[si], axis=1) * gsd
        short = (length >= max(0.85, 4 * gsd)) & (length <= 2.9)
        short_pairs = np.stack((centers[si[short]], centers[sj[short]]), axis=1)
        if len(short_pairs):
            overlap = _alignment(short_pairs, raw, gsd)
            snapped.extend(
                short_pairs[
                    np.flatnonzero(overlap > 0.22)[
                        np.argsort(-overlap[overlap > 0.22], kind="stable")[:96]
                    ]
                ]
            )
    return np.concatenate((pairs[kept], np.array(snapped).reshape(-1, 2, 2)))


def _hypotheses(raw, skeleton, joins, corners, rays, prior, gsd):
    batches = []

    def add(lines, label):
        arr = np.array(lines).reshape(-1, 2, 2)
        if len(arr):
            batches.append((arr, np.full(len(arr), label, dtype=int)))

    add(raw, 0)
    add(skeleton, 2)
    add(prior, 5)
    # Two visible edges meeting in a notch often end a detected segment early or break it in two.
    anchors = np.concatenate((joins, corners), axis=0)
    if len(anchors):
        split = []
        for pts in raw[:64]:
            d = pts[1] - pts[0]
            size = np.linalg.norm(d) * gsd
            u = d / max(size / gsd, 1e-8)
            disp = (anchors - pts[0]) * gsd
            along = disp @ u
            side = abs(disp[:, 0] * u[1] - disp[:, 1] * u[0])
            for k in (0, 1):
                stop = (1 - k) * size
                pos = abs(along - k * size)
                ok = (
                    (side < 0.55)
                    & (pos < min(2.3, 0.60 * size))
                    & (pos > 0.24)
                    & (abs(stop - along) >= 0.82)
                )
                ids = np.flatnonzero(ok)
                if len(ids):
                    score = side[ids] * 1.8 + abs(pos[ids] - 0.8)
                    for h in ids[np.argsort(score, kind="stable")[:2]]:
                        split.append([pts[1 - k], anchors[h]])
        add(split, 3)
    if len(corners):
        nodes = np.concatenate((joins, raw[:72].reshape(-1, 2), skeleton.reshape(-1, 2)))
        returns = []
        for corner, ray in zip(corners, rays, strict=True):
            disp = (nodes - corner) * gsd
            size = np.linalg.norm(disp, axis=1)
            along = disp @ ray
            side = abs(disp[:, 0] * ray[1] - disp[:, 1] * ray[0])
            ok = (size > 0.82) & (size < 15) & (along > 0.74 * size)
            ids = np.flatnonzero(ok)
            # Keep competing measurements at different distances along the same wing.
            for lo, hi in ((0.82, 2.6), (2.6, 5), (5, 8), (8, 15)):
                band = ids[(size[ids] >= lo) & (size[ids] < hi)]
                if len(band):
                    cost = side[band] / size[band]
                    for h in band[np.argsort(cost, kind="stable")[:4]]:
                        returns.append([corner, nodes[h]])
        add(returns, 4)
    if not batches:
        return EMPTY, np.empty(0, int)
    return _unique(
        np.concatenate([a for a, _ in batches]), np.concatenate([s for _, s in batches]), gsd
    )


def _alignment(points, other, gsd):
    if not len(other):
        return np.zeros(len(points))
    size, axis, normal = base._directions(points)
    _, directions, _ = base._directions(other)
    delta = other[None] - points[:, None, :1]
    gap = abs(np.einsum("ijkl,il->ijk", delta, normal)).mean(axis=-1) * gsd
    along = np.einsum("ijkl,il->ijk", delta, axis)
    overlap = np.maximum(
        0, np.minimum(along.max(axis=2), size[:, None]) - np.maximum(along.min(axis=2), 0)
    )
    return (
        np.exp(-gap / 0.38)
        * abs(axis @ directions.T) ** 20
        * overlap
        / np.maximum(size[:, None], 1e-7)
    ).max(axis=1)


def _features(gray, origin, roof, points, source, context, gsd):
    raw, skeleton, joins, corners, rays, convex = context
    size, axis, normal = base._directions(points)
    # Orient every profile from its nearest reentrant eave into the roof, regardless of detector order.
    if len(corners):
        distance = np.linalg.norm(points[:, :, None] - corners, axis=3) * gsd
        ix = distance.reshape(len(points), -1).argmin(axis=1)
        corner = corners[ix % len(corners)]
        reverse = ix // len(corners) == 1
        near = distance.reshape(len(points), -1).min(axis=1)
        ray = rays[ix % len(corners)]
    else:
        reverse = points[:, 0, 0] > points[:, 1, 0]
        near, corner, ray = np.full(len(points), 20.0), points[:, 0], np.zeros_like(axis)
    p = np.where(reverse[:, None, None], points[:, ::-1], points)
    axis = np.where(reverse[:, None], -axis, axis)
    normal = np.where(reverse[:, None], -normal, normal)
    direction = (axis * ray).sum(axis=1)
    corner_gap = (
        abs((corner - p[:, 0])[:, 0] * axis[:, 1] - (corner - p[:, 0])[:, 1] * axis[:, 0]) * gsd
    )

    def nearest(nodes):
        if not len(nodes):
            return np.full((len(p), 2), 20.0)
        return np.minimum(20, np.linalg.norm(p[:, :, None] - nodes, axis=3).min(axis=2) * gsd)

    sample = p[:, :1] + STATIONS[None, :, None] * (p[:, 1:] - p[:, :1])
    at = sample[:, :, None] - origin + normal[:, None, None] * OFFSETS[None, None, :, None] / gsd
    uv = at.reshape(len(p), -1, 2).astype(np.float32)
    profile = (
        cv2.remap(gray, uv[:, :, 0], uv[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        .reshape(at.shape[:-1])
        .astype(np.float32)
        / 255
    )
    left, right = profile[:, :, :4][:, :, ::-1], profile[:, :, 5:]
    differences = abs(left - right)
    trough = np.minimum(left, right) - profile[:, :, 4:5]
    peak = profile[:, :, 4:5] - np.maximum(left, right)
    interior = (
        shapely.distance(roof.boundary, shapely.points(p.reshape(-1, 2))).reshape(-1, 2) * gsd
    )
    axis_error = base._corners(roof, points, axis, gsd)[1]
    # Anisotropy is relative to the eave; absolute compass direction and building identifiers never enter fitting.
    x = np.column_stack(
        (
            np.log1p(size * gsd),
            np.full(len(p), np.log1p(roof.area * gsd**2)),
            axis_error,
            np.minimum(near, 20),
            np.minimum(corner_gap, 10),
            direction,
            nearest(convex),
            nearest(joins),
            interior,
            _alignment(points, raw, gsd),
            _alignment(points, skeleton, gsd),
            *[(source == i) for i in (0, 2, 3, 4, 6)],
            differences.mean(axis=1),
            differences.std(axis=1),
            abs((left - right).mean(axis=1)),
            trough.mean(axis=1),
            peak.mean(axis=1),
            np.maximum(trough, 0).mean(axis=1),
            np.maximum(peak, 0).mean(axis=1),
            profile.std(axis=1).mean(axis=1),
            *[
                differences[:, part, 1:3].mean(axis=1)
                for part in (slice(0, 4), slice(4, 7), slice(7, 11))
            ],
        )
    )
    return x.astype(np.float32)


def generate(photo, roof, gsd, prior=()):
    if (
        not isinstance(roof, Polygon)
        or roof.is_empty
        or not roof.is_valid
        or not 0.04 <= gsd <= 0.32
        or not 35 <= roof.area * gsd**2 <= 1600
    ):
        return EMPTY, np.empty((0, 0), np.float32), np.empty(0, int)
    origin = np.floor(roof.bounds[:2]).astype(int) - 3
    high = np.ceil(roof.bounds[2:]).astype(int) + 4
    if np.any(origin < 0) or np.any(high > photo.size):
        return EMPTY, np.empty((0, 0), np.float32), np.empty(0, int)
    gray = np.asarray(photo.crop((*origin, *high)).convert("L"))
    simple, corners, rays, convex = _outline(roof, gsd)
    raw = _optical(gray, origin, roof, gsd)
    if not len(raw):
        return EMPTY, np.empty((0, 0), np.float32), np.empty(0, int)
    skeleton = _skeleton(simple, origin, gsd)
    joins = _junctions(raw, gsd)
    pts, source = _hypotheses(raw, skeleton, joins, corners, rays, prior, gsd)
    linked = _linked(gray, origin, roof, raw, joins, skeleton, gsd)
    pts, source = _unique(
        np.concatenate((pts, linked)), np.r_[source, np.full(len(linked), 6, int)], gsd
    )
    lengths = np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1) * gsd
    ok = (lengths >= max(0.78, 4 * gsd)) & shapely.covers(
        roof.buffer(1e-6), shapely.linestrings(pts)
    )
    pts, source = pts[ok], source[ok]
    if not len(pts):
        return EMPTY, np.empty((0, 0), np.float32), np.empty(0, int)
    return (
        pts,
        _features(
            gray, origin, roof, pts, source, (raw, skeleton, joins, corners, rays, convex), gsd
        ),
        source,
    )


@lru_cache(maxsize=1)
def checkpoint():
    from io import BytesIO
    from zipfile import BadZipFile

    try:
        raw = WEIGHTS.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != json.loads(WEIGHTS.with_suffix(".json").read_bytes())["checkpointSha256"]:
            raise ValueError("Valley branch checkpoint checksum differs from the fitted model")
        with np.load(BytesIO(raw), allow_pickle=False) as f:
            params = dict(f)
        size = len(params["leaf"])
        if not size or any(
            params[k].shape != (size,) for k in ("feature", "cut", "value", "left", "right")
        ):
            raise ValueError("Incomplete branch trees")
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        raise base.FoldModelUnavailable("Trained valley branch parameters are unavailable") from exc
    return params, digest


def tree_scores(x, params):
    # Compact numerical export of the fitted trees. Neither training libraries nor labels are needed at inference.
    scores = np.full(len(x), float(params["bias"].item()))
    for start in params["start"]:
        nodes = np.full(len(x), start)
        for _ in range(int(params["depth"].item()) + 1):
            active = ~params["leaf"][nodes]
            if not active.any():
                break
            ix = np.flatnonzero(active)
            n = nodes[ix]
            left = x[ix, params["feature"][n]] <= params["cut"][n]
            nodes[ix] = np.where(left, params["left"][n], params["right"][n])
        scores += params["value"][nodes]
    return scores


def probabilities(x, params):
    return 1 / (1 + np.exp(-np.clip(tree_scores(x, params), -40, 40)))


def select(points, scores, gsd, *, existing=(), minimum=0, limit=6):
    """One suggestion per spatial branch. Preserve parallel returns on different sides of a wing."""
    selected = [np.array(a) for a in existing]
    ids = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < minimum or len(ids) >= limit:
            break
        line = points[i]
        if selected and (
            base._redundant(line, selected, gsd)
            or any(base._redundant(old, [line], gsd) for old in selected)
        ):
            continue
        selected.append(line)
        ids.append(int(i))
    return ids


def structural_evidence(x):
    """Near a reentrant eave, the optical seam must follow the inward bisector and measured skeleton."""
    return (
        (x[:, 3] < 0.65)
        & (x[:, 5] > 0.85)
        & (x[:, 13] > 0.65)
        & (x[:, 2] > 0.80)
        & (x[:, 12] > 0.50)
    )


@lru_cache(maxsize=1)
def selection_policy():
    try:
        raw = WEIGHTS.with_name("valley-branch-selection-v3.json").read_bytes()
        policy = json.loads(raw)
        if (
            policy["checkpointSha256"] != checkpoint()[1]
            or not 0 < policy["automatic"] <= 1.01
            or policy["maximumAutomaticPerRoof"] < 1
        ):
            raise ValueError("Valley selection was calibrated for different weights")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise base.FoldModelUnavailable("Valley selection calibration is unavailable") from exc
    return policy, hashlib.sha256(raw).hexdigest()
