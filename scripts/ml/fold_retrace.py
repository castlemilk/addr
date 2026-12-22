"""Predict visible roof folds from a registered RGB aerial and a building outline alone."""

import hashlib
from collections import Counter
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np
from PIL import Image
from shapely import contains_xy
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points

WEIGHTS = Path(__file__).parent / "data/fold-model/linz-rgb-folds-v1.npz"
BASE_VERSION = "linz-rgb-folds-v1"
VERSION = "rgb-folds-surveyed-valleys-v2"
KINDS = ("other", "ridge", "hip", "valley")
FEATURES = (
    "length",
    "relative_length",
    "area",
    "rectangularity",
    "reentrant_fraction",
    "axis_error",
    "near_eave",
    "far_eave",
    "mid_eave",
    "convex_distance",
    "concave_distance",
    "convex_alignment",
    "concave_alignment",
    "min_neighbours",
    "max_neighbours",
    "contrast",
    "contrast_consistency",
    "stripe",
    "stripe_strength",
    "stripe_consistency",
    "along_texture",
    "flank_texture",
    "colour_step",
    "saturation",
    "green_excess",
    "min_flank_contrast",
)


def _directions(points):
    delta = points[:, 1] - points[:, 0]
    length = np.linalg.norm(delta, axis=1)
    axis = delta / np.maximum(length[:, None], 1e-8)
    return length, axis, np.stack((-axis[:, 1], axis[:, 0]), axis=1)


def _merge(lines, interior, gsd):
    """Fit one centreline to nearby collinear observations of the same cap or seam."""
    if not len(lines):
        return np.empty((0, 2, 2))
    lengths, axes, normals = _directions(lines)
    used = np.zeros(len(lines), dtype=bool)
    merged = []
    for i in np.argsort(-lengths, kind="stable"):
        if used[i]:
            continue
        center = lines[i].mean(axis=0)
        offsets = (lines - center) @ normals[i]
        projections = (lines - center) @ axes[i]
        lo, hi = projections.min(axis=1), projections.max(axis=1)
        close = (
            ~used
            & (np.abs(axes @ axes[i]) > 0.990)
            & (np.max(np.abs(offsets), axis=1) * gsd < 0.42)
        )
        group = np.zeros(len(lines), dtype=bool)
        left, right = lo[i], hi[i]
        for _ in range(3):
            group = close & (lo <= right + 0.8 / gsd) & (hi >= left - 0.8 / gsd)
            left, right = lo[group].min(), hi[group].max()
        shift = np.average(offsets[group].mean(axis=1), weights=lengths[group])
        ends = center + shift * normals[i] + np.array([left, right])[:, None] * axes[i]
        if not interior.buffer(1e-6).covers(LineString(ends)):
            group[:] = False
            group[i] = True
            ends = lines[i]
        used |= group
        if np.linalg.norm(ends[1] - ends[0]) * gsd >= 1.4:
            merged.append(ends)
    return np.asarray(merged).reshape(-1, 2, 2)


def _corners(roof, points, axis, gsd):
    # Small wobbles in a footprint aren't structural corners.
    outline = roof.simplify(0.4 / gsd, preserve_topology=True).exterior
    vertices = np.asarray(outline.coords)[:-1]
    delta = np.roll(vertices, -1, axis=0) - vertices
    length = np.linalg.norm(delta, axis=1)
    unit = delta / np.maximum(length[:, None], 1e-6)
    previous = np.roll(unit, 1, axis=0)
    turn = (previous[:, 0] * unit[:, 1] - previous[:, 1] * unit[:, 0]) * (
        1 if outline.is_ccw else -1
    )
    # Distance to the most applicable roof axis, weighting major eaves through the fourth harmonic.
    angle = np.arctan2(unit[:, 1], unit[:, 0])
    main = np.angle(np.sum(length * np.exp(4j * angle))) / 4
    err = np.abs(np.sin(2 * (np.arctan2(axis[:, 1], axis[:, 0]) - main)))

    def nearest(group):
        subset = vertices[group]
        if not len(subset):
            return np.full(len(points), 20.0), np.zeros(len(points))
        rays = subset[None, None] - points[:, :, None]
        distances = np.linalg.norm(rays, axis=3).reshape(len(points), -1)
        ind = np.argmin(distances, axis=1)
        dist = distances[np.arange(len(points)), ind]
        ray = rays.reshape(len(points), -1, 2)[np.arange(len(points)), ind]
        alignment = np.abs((ray * axis).sum(axis=1)) / np.maximum(dist, 1e-6)
        return np.minimum(dist * gsd, 20), alignment

    return (turn < -0.38).mean(), err, *nearest(turn > 0.38), *nearest(turn < -0.38)


def extract(photo, roof, gsd, *, fine=False):
    """Return scene-pixel segments and feature rows. Shared by fitting and inference."""
    empty = np.empty((0, 2, 2)), np.empty((0, len(FEATURES)), np.float32)
    if (
        not np.isfinite(gsd)
        or not 0.04 <= gsd <= 0.50
        or roof.is_empty
        or not roof.is_valid
        or not isinstance(roof, Polygon)
        or roof.area * gsd**2 < 12
    ):
        return empty
    x, y, right, bottom = roof.bounds
    if min(x, y) <= 1 or right >= photo.width - 1 or bottom >= photo.height - 1:
        return empty
    origin = np.maximum(np.floor([x, y]).astype(int) - 3, 0)
    image = np.asarray(
        photo.crop(
            (
                *origin,
                min(photo.width, int(np.ceil(right)) + 4),
                min(photo.height, int(np.ceil(bottom)) + 4),
            )
        ).convert("RGB")
    )
    if min(image.shape[:2]) < 10:
        return empty
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    poly = Polygon(
        np.asarray(roof.exterior.coords) - origin,
        [np.asarray(h.coords) - origin for h in roof.interiors],
    )
    interior = poly.buffer(-max(0.25 / gsd, 0.75))
    if interior.is_empty:
        return empty
    enhanced = cv2.createCLAHE(clipLimit=2, tileGridSize=(4, 4)).apply(gray)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    observed = []
    channels = (
        (cv2.resize(enhanced, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),)
        if fine
        else (gray, enhanced)
    )
    for channel in channels:
        raw = detector.detect(channel)[0]
        if raw is None:
            continue
        if fine:
            raw = (raw + 0.5) / 2 - 0.5
        for ends in raw.reshape(-1, 2, 2):
            if np.linalg.norm(ends[1] - ends[0]) * gsd < 1.1:
                continue
            clip = interior.intersection(LineString(ends))
            for piece in getattr(clip, "geoms", (clip,)):
                if piece.geom_type == "LineString" and piece.length * gsd >= 1.1:
                    observed.append([piece.coords[0], piece.coords[-1]])
    points = _merge(np.asarray(observed), interior, gsd)
    if not len(points):
        return empty
    length, axis, normal = _directions(points)
    length *= gsd
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(np.asarray(poly.exterior.coords)).astype(np.int32)], 1)
    for hole in poly.interiors:
        cv2.fillPoly(mask, [np.rint(np.asarray(hole.coords)).astype(np.int32)], 0)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * gsd
    stations = (
        points[:, :1] + (points[:, 1:] - points[:, :1]) * np.linspace(0.12, 0.88, 11)[None, :, None]
    )

    def sample(arr, at):
        indexed = np.rint(at).astype(int)
        return arr[
            np.clip(indexed[..., 1], 0, gray.shape[0] - 1),
            np.clip(indexed[..., 0], 0, gray.shape[1] - 1),
        ]

    edge_dist = sample(dist, points)
    depth = sample(dist, stations).mean(axis=1)
    reentrant, err, convex, convex_dir, concave, concave_dir = _corners(poly, points, axis, gsd)
    neighbours = np.zeros((len(points), 2))
    for i, ends in enumerate(points):
        distances = np.linalg.norm(ends[:, None, None] - points, axis=3).min(axis=2)
        neighbours[i] = ((distances * gsd < 1.30) & (np.abs(axis @ axis[i]) < 0.95)).sum(axis=1)
    minus, middle, plus = (
        sample(image, stations + off / gsd * normal[:, None]).astype(float) / 255
        for off in (-0.80, 0.0, 0.80)
    )
    a, b, c = (rgb @ np.array([0.299, 0.587, 0.114]) for rgb in (minus, middle, plus))
    step, stripe = c - a, b - (a + c) * 0.5
    area = poly.area * gsd**2
    base = np.ones(len(points))
    rectangle = cv2.minAreaRect(np.asarray(poly.exterior.coords, np.float32))[1]
    rectangle_area = max(poly.area, rectangle[0] * rectangle[1])
    feats = np.stack(
        (
            np.log1p(length),
            length / np.sqrt(area),
            base * np.log(area),
            base * poly.area / rectangle_area,
            base * reentrant,
            err,
            edge_dist.min(axis=1),
            edge_dist.max(axis=1),
            depth,
            convex,
            concave,
            convex_dir,
            concave_dir,
            np.minimum(6, neighbours.min(axis=1)),
            np.minimum(6, neighbours.max(axis=1)),
            np.abs(step).mean(axis=1),
            np.abs(step.mean(axis=1)),
            stripe.mean(axis=1),
            np.abs(stripe).mean(axis=1),
            np.abs(np.sign(stripe).mean(axis=1)),
            b.std(axis=1),
            (a.std(axis=1) + c.std(axis=1)) / 2,
            np.linalg.norm((plus - minus).mean(axis=1), axis=1),
            np.ptp(middle, axis=2).mean(axis=1),
            (middle[:, :, 1] - (middle[:, :, 0] + middle[:, :, 2]) / 2).mean(axis=1),
            np.minimum(np.abs(b - a).mean(axis=1), np.abs(b - c).mean(axis=1)),
        ),
        axis=1,
    )
    return points + origin, feats.astype(np.float32)


class FoldModelUnavailable(RuntimeError):
    """The trained parameters could not be loaded."""


def _checkpoint():
    try:
        return _load_parameters(WEIGHTS.read_bytes())
    except OSError as exc:
        raise FoldModelUnavailable("Trained roof-fold parameters are unavailable") from exc


@lru_cache(maxsize=1)
def _load_parameters(raw):
    from io import BytesIO

    try:
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            params = dict(data)
        if tuple(params["features"]) != FEATURES or tuple(params["classes"]) != KINDS:
            raise ValueError("Incompatible feature schema")
        widths = (len(FEATURES), 56, 32, len(KINDS))
        shapes = {"mean": (widths[0],), "scale": (widths[0],), "thresholds": (widths[-1],)}
        for i in range(3):
            shapes[f"w{i}"] = (widths[i], widths[i + 1])
            shapes[f"b{i}"] = (widths[i + 1],)
        if (
            any(
                params[k].shape != dim or not np.isfinite(params[k]).all()
                for k, dim in shapes.items()
            )
            or (params["scale"] <= 0).any()
        ):
            raise ValueError("Invalid parameter dimensions or values")
    except (KeyError, TypeError, OSError, ValueError, BadZipFile) as exc:
        raise FoldModelUnavailable("Trained roof-fold parameters are unavailable") from exc
    return params, hashlib.sha256(raw).hexdigest()


def probabilities(features, params):
    x = (features - params["mean"]) / params["scale"]
    for i in (0, 1):
        x = np.maximum(x @ params[f"w{i}"] + params[f"b{i}"], 0)
    logits = x @ params["w2"] + params["b2"]
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _redundant(points, previous, gsd):
    """Twin edges of cap tiles, nearby eaves and coincident detections count once."""
    segment = LineString(points)
    for other in previous:
        delta = np.diff(points, axis=0)[0]
        axis = np.diff(other, axis=0)[0]
        if abs(delta @ axis) < 0.96 * np.linalg.norm(delta) * np.linalg.norm(axis):
            continue
        overlap = segment.intersection(
            LineString(other).buffer(0.55 / gsd, cap_style="flat")
        ).length
        if overlap > 0.6 * segment.length:
            return True
    return False


def _centre_caps(rows, roof, gsd):
    """The two borders of a cap tile must terminate at a single ridge or hip."""
    merged = []
    for row in rows:
        points = np.asarray(row["points"])
        direction = points[1] - points[0]
        length = np.linalg.norm(direction)
        direction /= length
        paired = False
        for other in merged:
            if other["kind"] != row["kind"]:
                continue
            ref = np.asarray(other["points"])
            vec = ref[1] - ref[0]
            span = np.linalg.norm(vec)
            vec /= span
            if abs(direction @ vec) < 0.960:
                continue
            normal = np.array([-vec[1], vec[0]])
            along = (points - ref[0]) @ vec
            start, end = max(0, along.min()), min(span, along.max())
            if end - start < 0.50 * min(span, length):
                continue
            gaps = (points - ref[0]) @ normal
            offsets = np.interp([start, end], np.sort(along), gaps[np.argsort(along)])
            if max(abs(offsets)) * gsd > 0.95:
                continue
            aligned = direction * (1 if direction @ vec > 0 else -1)
            axis = vec * span + aligned * length
            axis /= np.linalg.norm(axis)
            midpoint = (points.mean(axis=0) * length + ref.mean(axis=0) * span) / (span + length)
            extent = (np.concatenate((ref, points)) - midpoint) @ axis
            ends = midpoint + np.array([extent.min(), extent.max()])[:, None] * axis
            if roof.covers(LineString(ends)):
                other.update(points=ends.tolist(), score=max(other["score"], row["score"]))
                paired = True
                break
        if not paired:
            merged.append(dict(row))
    return merged


def _snap(rows, roof, gsd):
    """Meet measured arms locally, split T-junctions and reject unsupported crossings."""
    if not rows:
        return []
    points = np.asarray([row["points"] for row in rows], float)
    length, axes, _ = _directions(points)
    ends = points.reshape(-1, 2)
    original = ends.copy()
    assigned = set()
    radius = 1.05 / gsd
    extent = roof.buffer(1.0e-7)
    # Extrapolate only a short distance from measured line ends. A node needs
    # two non-parallel observations; proximity alone also occurs on cap tiles.
    for a in range(len(ends)):
        if a in assigned:
            continue
        i = a // 2
        distance = np.linalg.norm(original - original[a], axis=1)
        for b_ in np.argsort(distance, kind="stable"):
            b, j = int(b_), int(b_) // 2
            if distance[b] > 2 * radius:
                break
            if j == i or b in assigned or abs(axes[i] @ axes[j]) > 0.93:
                continue
            mat = np.column_stack((axes[i], -axes[j]))
            shift = np.linalg.solve(mat, original[b] - original[a])
            if np.max(np.abs(shift)) > radius:
                continue
            node = original[a] + shift[0] * axes[i]
            if not extent.covers(Point(node)):
                continue
            near = np.flatnonzero(np.linalg.norm(original - node, axis=1) <= radius)
            members = [a, b]
            for k in near:
                if k // 2 in (i, j) or k in assigned:
                    continue
                offset = node - original[k]
                normal_gap = abs(axes[k // 2, 0] * offset[1] - axes[k // 2, 1] * offset[0])
                if normal_gap * gsd <= 0.35 and all(k // 2 != m // 2 for m in members):
                    members.append(int(k))
            if all(extent.covers(LineString([node, ends[k ^ 1]])) for k in members):
                for k in members:
                    ends[k] = node
                assigned.update(members)
                break
    # A nearby clear eave terminates a dangling hip. Snap along the observed
    # direction and keep courtyard boundaries instead of jumping a gap.
    for k, point in enumerate(original):
        if k in assigned:
            continue
        direction = axes[k // 2] * (-1 if k % 2 == 0 else 1)
        ray = LineString([point, point + direction * (1.3 / gsd)])
        hits = ray.intersection(roof.boundary)
        if not hits.is_empty:
            terminal = np.array(nearest_points(Point(point), hits)[1].coords[0])
            if extent.covers(LineString([terminal, ends[k ^ 1]])):
                ends[k] = terminal
                assigned.add(k)
                continue
        # A T branch may meet the middle of a measured ridge.
        for j in range(len(rows)):
            if j == k // 2 or abs(axes[k // 2] @ axes[j]) > 0.90:
                continue
            hits = ray.intersection(LineString(points[j]))
            if hits.geom_type == "Point" and not hits.is_empty:
                end = np.asarray(hits.coords[0])
                if extent.covers(LineString([end, ends[k ^ 1]])):
                    ends[k] = end
                    break
    accepted, paths = [], []
    for row, pair in zip(rows, points, strict=True):
        path = LineString(pair)
        if path.length * gsd < 1 or not extent.covers(path):
            continue
        # An X through two line interiors does not identify a physical junction.
        invalid = False
        for other in paths:
            hit = path.intersection(other)
            if hit.is_empty:
                continue
            if hit.geom_type != "Point" or (
                hit.distance(path.boundary) * gsd > 0.07
                and hit.distance(other.boundary) * gsd > 0.07
            ):
                invalid = True
                break
        if not invalid:
            paths.append(path)
            accepted.append(row)
    out = []
    for i, (path, row) in enumerate(zip(paths, accepted, strict=True)):
        distances = [0, path.length]
        for j, other in enumerate(paths):
            if i == j:
                continue
            for xy in other.coords:
                pt = Point(xy)
                d = path.project(pt)
                if pt.distance(path) < 1e-6 and 0.15 / gsd < d < path.length - 0.15 / gsd:
                    distances.append(d)
        positions = sorted(set(round(float(v), 8) for v in distances))
        for k, (a, b) in enumerate(pairwise(positions)):
            if (b - a) * gsd < 0.15:
                continue
            pts = [list(path.interpolate(v).coords[0]) for v in (a, b)]
            out.append(
                {
                    **row,
                    "id": row["id"] if len(positions) == 2 else f"{row['id']}-{k}",
                    "points": np.round(pts, 3).tolist(),
                }
            )
    return out


def _single_apex(lines, roof, gsd):
    """Resolve adjacent T contacts on a cap to one Y within native image uncertainty."""
    endpoints = [[tuple(p) for p in line["points"]] for line in lines]
    degree = Counter(p for pair in endpoints for p in pair)
    replacement = {}
    for line, (a, b) in zip(lines, endpoints, strict=True):
        if (
            line["kind"] != "ridge"
            or min(degree[a], degree[b]) < 3
            or a in replacement
            or b in replacement
        ):
            continue
        if np.linalg.norm(np.subtract(a, b)) * gsd <= 0.50:
            node = tuple(np.round(np.mean([a, b], axis=0), 3))
            replacement[a] = replacement[b] = node
    revised, pairs = [], []
    for line, (a, b) in zip(lines, endpoints, strict=True):
        a, b = replacement.get(a, a), replacement.get(b, b)
        if a != b:
            revised.append(line)
            pairs.append((a, b))
    degree = Counter(p for pair in pairs for p in pair)
    output, paths = [], []
    for line, (a, b) in zip(revised, pairs, strict=True):
        path = LineString((a, b))
        # A sub-metre ridge tip protruding beyond a junction is often the end of the cap.
        if (
            line["kind"] == "ridge"
            and path.length * gsd <= 0.9
            and min(degree[a], degree[b]) == 1
            and max(degree[a], degree[b]) >= 3
            and roof.boundary.distance(path) * gsd > 1
        ):
            continue
        if not roof.buffer(0.002).covers(path):
            return lines
        for other in paths:
            hit = other.intersection(path)
            if not hit.is_empty and (
                hit.geom_type != "Point"
                or hit.distance(other.boundary) > 0.003
                or hit.distance(path.boundary) > 0.003
            ):
                return lines
        output.append({**line, "points": [list(a), list(b)]})
        paths.append(path)
    return output


def model_identity(
    specialist=True, *, branches=True, junctions=True, endpoints=True, review_selection=False
):
    from . import fold_valleys

    _, digest = _checkpoint()
    if not specialist:
        return {"version": BASE_VERSION, "checkpointSha256": digest}
    _, valley = fold_valleys.checkpoint()
    identity = {
        "version": VERSION,
        "checkpointSha256": hashlib.sha256((digest + valley).encode()).hexdigest(),
        "baseCheckpointSha256": digest,
        "valleyCheckpointSha256": valley,
    }
    if branches:
        from . import valley_branches

        _, branch = valley_branches.checkpoint()
        _, policy = valley_branches.selection_policy()
        identity.update(
            version=valley_branches.VERSION,
            branchCheckpointSha256=branch,
            branchPolicySha256=policy,
            checkpointSha256=hashlib.sha256(
                (digest + valley + branch + policy).encode()
            ).hexdigest(),
        )
        if junctions:
            from . import valley_junctions

            _, ranker = valley_junctions.checkpoint()
            identity.update(
                version="roof-valley-junctions-v4",
                junctionCheckpointSha256=ranker,
                checkpointSha256=hashlib.sha256(
                    (identity["checkpointSha256"] + ranker).encode()
                ).hexdigest(),
            )
            if endpoints:
                from . import valley_check_selection

                _, selector = valley_check_selection.checkpoint()
                identity.update(
                    version=valley_check_selection.VERSION,
                    endpointCheckpointSha256=selector,
                    checkpointSha256=hashlib.sha256(
                        (identity["checkpointSha256"] + selector).encode()
                    ).hexdigest(),
                )
                if review_selection:
                    from . import valley_review_model

                    _, rank = valley_review_model.checkpoint()
                    identity.update(
                        version=valley_review_model.VERSION,
                        reviewCheckpointSha256=rank,
                        checkpointSha256=hashlib.sha256(
                            (identity["checkpointSha256"] + rank).encode()
                        ).hexdigest(),
                    )
    return identity


def _predict_native(photo, roof, gsd, *, specialist=True):
    from . import fold_valleys

    params, _ = _checkpoint()
    output = {
        **model_identity(specialist, branches=False),
        "lines": [],
        "visibleSeams": [],
        "candidateCount": 0,
        "status": "no_supported_lines",
    }
    # Coverage of the trained model. Coarser imagery and very large buildings
    # require their own validation before exposing predictions in the viewer.
    if (
        not 0.12 <= gsd <= 0.32
        or roof.geom_type != "Polygon"
        or not roof.is_valid
        or roof.is_empty
        or not 35 <= roof.area * gsd**2 <= 1600
    ):
        return {**output, "status": "outside_training_range"}
    points, features = extract(photo, roof, gsd)
    native_count = len(points)
    if specialist:
        points, features, native_count = fold_valleys.candidates(
            photo, roof, gsd, native=(points, features)
        )
    output["candidateCount"] = len(points)
    if not len(points):
        return output
    scores = probabilities(features, params)
    kinds = scores.argmax(axis=1)
    eligible = scores.max(axis=1) >= params["thresholds"][kinds]
    valley_review = np.zeros(len(points), dtype=bool)
    valley_scores = np.zeros(len(points))
    if specialist:
        valley_params, _ = fold_valleys.checkpoint()
        context = fold_valleys.features(photo, roof, gsd, points, features)
        valley_scores = probabilities(context, valley_params)[:, 1]
        publish_cut, review_cut = valley_params["thresholds"]
        valley = valley_scores >= publish_cut
        valley_review = (valley_scores >= review_cut) & ~valley
        # Only the specialist decides valleys. Existing hip/ridge inference is frozen.
        eligible &= (kinds != 3) & (np.arange(len(points)) < native_count)
        kinds[valley] = 3
        scores[valley, 3] = valley_scores[valley]
        eligible |= valley
    certain, uncertain, selected = [], [], []
    # Prefer the longer of two measurements of a cap when probabilities are similar.
    lengths, _, normals = _directions(points)
    stations = points[:, :1] + np.linspace(0.12, 0.88, 9)[None, :, None] * (
        points[:, 1:] - points[:, :1]
    )
    left = stations + normals[:, None] * (2.25 / gsd)
    right = stations - normals[:, None] * (2.25 / gsd)
    two_flanks = (
        contains_xy(roof, left[..., 0], left[..., 1])
        & contains_xy(roof, right[..., 0], right[..., 1])
    ).sum(axis=1) >= 4
    narrow_flanks = two_flanks
    if specialist:
        near_left = stations + normals[:, None] / gsd
        near_right = stations - normals[:, None] / gsd
        narrow_flanks = (
            contains_xy(roof, near_left[..., 0], near_left[..., 1])
            & contains_xy(roof, near_right[..., 0], near_right[..., 1])
        ).sum(axis=1) >= 5
    rank = scores[np.arange(len(scores)), kinds] * np.minimum(1.0, lengths * gsd / 4)
    for index in np.argsort(-rank, kind="stable"):
        kind = kinds[index]
        p = float(scores[index, kind])
        review = valley_review[index] and narrow_flanks[index]
        if (kind == 0 or p < 0.40) and not review:
            continue
        ends = points[index]
        if _redundant(ends, selected, gsd):
            continue
        # A gutter projects as a strong edge, but isn't an interior fold.
        stations = ends[0] + np.linspace(0.1, 0.9, 7)[:, None] * (ends[1] - ends[0])
        to_eave = np.array([roof.boundary.distance(Point(pt)) * gsd for pt in stations])
        if np.quantile(to_eave, 0.8) < 0.85:
            continue
        row = {"id": f"rgb-{index}", "points": ends.tolist()}
        flanks = narrow_flanks[index] if kind == 3 else two_flanks[index]
        if eligible[index] and flanks:
            certain.append({**row, "kind": KINDS[kind], "score": round(p, 4)})
            selected.append(ends)
        elif review:
            uncertain.append(
                {**row, "possibleKind": "valley", "score": round(float(valley_scores[index]), 4)}
            )
        elif index < native_count and lengths[index] * gsd >= 2 and two_flanks[index]:
            uncertain.append(row)
    centered = _centre_caps(certain, roof, gsd)
    connected = []
    for i, row in enumerate(centered):
        path = LineString(row["points"])
        # A short isolated ridge may also be furniture or a change of level.
        if (
            row["kind"] == "ridge"
            and path.length * gsd < 4
            and all(
                path.distance(LineString(other["points"])) * gsd > 1.10
                for j, other in enumerate(centered)
                if i != j and other["kind"] != "ridge"
            )
        ):
            uncertain.append({"id": row["id"], "points": row["points"]})
        else:
            connected.append(row)
    output["lines"] = _single_apex(_snap(connected, roof, gsd), roof, gsd)
    typed = [np.asarray(line["points"]) for line in output["lines"]]
    for row in sorted(uncertain, key=lambda r: -r.get("score", 0)):
        seg = np.asarray(row["points"])
        if not _redundant(seg, typed, gsd) and not any(
            LineString(seg).crosses(LineString(t)) for t in typed
        ):
            output["visibleSeams"].append({**row, "points": seg.round(3).tolist()})
            typed.append(seg)
    if output["lines"]:
        output["status"] = "partial_trace"
    return output


def _predict_at_scale(photo, roof, gsd, *, specialist=True):
    """Match the training scale when a finer aerial is available and reverse the pixel transform."""
    if (
        not 0.04 <= gsd < 0.19
        or roof.is_empty
        or not roof.is_valid
        or roof.geom_type != "Polygon"
        or not 35 <= roof.area * gsd**2 <= 1600
    ):
        return _predict_native(photo, roof, gsd, specialist=specialist)
    x, y, right, bottom = roof.bounds
    if min(x, y) <= 1 or right >= photo.width - 1 or bottom >= photo.height - 1:
        return _predict_native(photo, roof, gsd, specialist=specialist)
    pad = int(np.ceil(3.5 / gsd))
    left, top = np.maximum(np.floor([x, y]).astype(int) - pad, 0)
    r, b = np.minimum(np.ceil([right, bottom]).astype(int) + pad, photo.size)
    width, height = r - left, b - top
    size = tuple(np.maximum(1, np.rint(np.array([width, height]) * gsd / 0.2359375)).astype(int))
    sx, sy = size[0] / width, size[1] / height
    tx, ty = (0.5 - left) * sx - 0.5, (0.5 - top) * sy - 0.5
    smaller = photo.crop((left, top, r, b)).resize(size, Image.Resampling.LANCZOS)
    projected = affine_transform(roof, [sx, 0, 0, sy, tx, ty])
    result = _predict_native(smaller, projected, gsd / np.sqrt(sx * sy), specialist=specialist)
    for row in result["lines"] + result["visibleSeams"]:
        row["points"] = np.round((np.asarray(row["points"]) - [tx, ty]) / [sx, sy], 3).tolist()
    return result


def predict(
    photo,
    roof,
    gsd,
    *,
    specialist=True,
    branches=True,
    junctions=True,
    endpoints=True,
    review_selection=False,
):
    trace = _predict_at_scale(photo, roof, gsd, specialist=specialist)
    if specialist and branches:
        from . import valley_branch_model

        trace = valley_branch_model.refine(trace, photo, roof, gsd)
        if junctions:
            from . import valley_junctions

            trace = valley_junctions.refine(trace, photo, roof, gsd)
            if endpoints:
                from . import valley_endpoints

                trace = valley_endpoints.refine(trace, photo, roof, gsd)
        trace.update(
            model_identity(
                junctions=junctions, endpoints=endpoints, review_selection=review_selection
            )
        )
    return trace


@lru_cache(maxsize=1)
def implementation_digest():
    from . import (
        fold_valleys,
        roof_fold_detail,
        valley_branch_model,
        valley_branches,
        valley_check_selection,
        valley_endpoints,
        valley_junctions,
        valley_priority,
        valley_review_model,
    )

    return hashlib.sha256(
        b"".join(
            Path(module).read_bytes()
            for module in (
                __file__,
                fold_valleys.__file__,
                roof_fold_detail.__file__,
                valley_branches.__file__,
                valley_branch_model.__file__,
                valley_junctions.__file__,
                valley_endpoints.__file__,
                valley_check_selection.__file__,
                valley_priority.__file__,
                valley_review_model.__file__,
            )
        )
    ).hexdigest()


def scene_prediction(
    scene,
    obj,
    photo,
    *,
    specialist=True,
    detail_cache=None,
    branches=True,
    junctions=True,
    endpoints=True,
    review_selection=False,
):
    """The snapshot can cache an RGB prediction; older scenes run the same inference on demand."""
    import json

    from .scene_roof_network import grid

    if (
        obj.get("kind") != "building"
        or obj.get("clipped_by_frame")
        or obj.get("manual_template")
        or obj.get("status") in ("superseded", "rejected")
        or obj.get("structure_kind") == "shade-sail"
        or obj.get("roof_line_edits")
        or obj.get("roof_geometry_source") == "reviewer-template"
        or obj.get("roof_type") == "flat"
    ):
        return None
    if photo.size != (
        scene.get("image_width", photo.width),
        scene.get("image_height", photo.height),
    ):
        raise ValueError("Source dimensions differ from the registered frame")
    gsd = grid(scene)[1]
    roof = Polygon(obj["ring"], obj.get("holes") or [])
    if roof.is_empty or not roof.is_valid:
        return None
    x, y, right, bottom = roof.bounds
    if min(x, y) <= 1 or right >= photo.width - 1 or bottom >= photo.height - 1:
        return None
    image_hash = (
        scene.get("image_sha256") or hashlib.sha256(photo.convert("RGB").tobytes()).hexdigest()
    )
    input_hash = hashlib.sha256(
        json.dumps(
            [image_hash, gsd, obj["ring"], obj.get("holes") or []],
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()
    from . import roof_fold_detail

    detail = (
        roof_fold_detail.registered_detail(scene, photo, roof, gsd, detail_cache)
        if specialist
        else None
    )
    cached = obj.get("roof_fold_prediction") or {}
    identity = model_identity(
        specialist,
        branches=branches,
        junctions=junctions,
        endpoints=endpoints,
        review_selection=review_selection,
    )
    if (
        cached.get("sourceSha256") == input_hash
        and cached.get("version") == identity["version"]
        and cached.get("checkpointSha256") == identity["checkpointSha256"]
        and cached.get("implementationSha256") == implementation_digest()
        and cached.get("detailImagery") == (detail[3] if detail else None)
    ):
        return cached
    trace = predict(photo, roof, gsd, specialist=specialist, branches=False)
    if detail:
        trace = roof_fold_detail.review(detail, roof, gsd, trace)
    if specialist and branches:
        from . import valley_branch_model

        trace = valley_branch_model.refine(trace, photo, roof, gsd, detail)
        if junctions:
            from . import valley_junctions

            trace = valley_junctions.refine(trace, photo, roof, gsd, detail)
            if endpoints:
                from . import valley_endpoints

                trace = valley_endpoints.refine(trace, photo, roof, gsd, detail)
    return {
        **trace,
        **identity,
        "sourceSha256": input_hash,
        "implementationSha256": implementation_digest(),
    }
