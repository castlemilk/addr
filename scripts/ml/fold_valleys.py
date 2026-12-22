"""Image-only valley specialist. It scores a seam in the context of its two adjoining planes."""

import hashlib
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

from . import fold_retrace as base

WEIGHTS = Path(__file__).parent / "data/fold-model/surveyed-valleys-v2.npz"
VERSION = "surveyed-valleys-v2"
OFFSETS = np.array([0.0, 0.30, 0.65, 1.15, 1.85])
CONTEXT = (
    "reentrant_ray",
    "convex_ray",
    "reentrant_along",
    "convex_along",
    "near_join",
    "far_join",
    "near_oblique_join",
    "far_oblique_join",
    "parallel_twin",
    "roof_relative_light",
    "shadow_edge_asymmetry",
    "base_ridge",
    "base_hip",
    "base_valley",
    "solar_quality",
    "solar_slope_065",
    "solar_slope_115",
    "solar_slope_185",
    "solar_edge_direction",
    "valley_neighbour",
    "hip_neighbour",
    *(f"profile_{station}_{distance}" for station in range(3) for distance in range(7)),
    *(
        f"{kind}_{distance:g}"
        for distance in OFFSETS[1:]
        for kind in (
            "flank_difference",
            "flank_consistency",
            "dark_channel",
            "bright_channel",
            "centre_to_dark",
            "centre_to_light",
            "flank_texture_min",
            "flank_texture_max",
        )
    ),
)
FEATURES = (*base.FEATURES, *CONTEXT)


def candidates(photo, roof, gsd, *, native=None):
    """Retain the entire frozen native candidate set, then look for finer, shorter seams."""
    original, features = native if native is not None else base.extract(photo, roof, gsd)
    fine, extra = base.extract(photo, roof, gsd, fine=True)
    keep = []
    known = list(original)
    for i, line in enumerate(fine):
        if not base._redundant(line, known, gsd):
            keep.append(i)
            known.append(line)
    return (
        np.concatenate((original, fine[keep])),
        np.concatenate((features, extra[keep])),
        len(original),
    )


def _corner_context(roof, points, axes, gsd):
    outline = roof.simplify(0.38 / gsd, preserve_topology=True).exterior
    v = np.asarray(outline.coords)[:-1]
    diff = np.roll(v, -1, axis=0) - v
    unit = diff / np.maximum(np.linalg.norm(diff, axis=1)[:, None], 1e-6)
    prev = np.roll(unit, 1, axis=0)
    turn = (prev[:, 0] * unit[:, 1] - prev[:, 1] * unit[:, 0]) * (1 if outline.is_ccw else -1)
    outward = np.stack((-axes, axes), axis=1)
    rays, distances = [], []
    for corners in (v[turn < -0.38], v[turn > 0.38]):
        if not len(corners):
            rays.append(np.zeros(len(points)))
            distances.append(np.full(len(points), 12.0))
            continue
        delta = (corners[None, None] - points[:, :, None]) * gsd
        along = (delta * outward[:, :, None]).sum(axis=3)
        gap = abs(delta[..., 0] * outward[:, :, None, 1] - delta[..., 1] * outward[:, :, None, 0])
        affinity = np.exp(-gap / 0.62 - np.maximum(along, 0) / 4.0 - np.maximum(-along, 0) / 0.65)
        idx = affinity.reshape(len(points), -1).argmax(axis=1)
        rays.append(affinity.reshape(len(points), -1).max(axis=1))
        distances.append(
            np.clip(along.reshape(len(points), -1)[np.arange(len(points)), idx], -3, 12)
        )
    return *rays, *distances


def features(photo, roof, gsd, points, rows):
    if not len(points):
        return np.empty((0, len(FEATURES)), np.float32)
    _, axis, normal = base._directions(points)
    corner = _corner_context(roof, points, axis, gsd)
    # Intersections close to either end distinguish a real multi-plane return from a shadow stripe.
    joins = np.zeros((len(points), 2))
    oblique = np.zeros_like(joins)
    twins = np.zeros(len(points))
    for i, line in enumerate(points):
        gap = np.linalg.norm(line[:, None, None] - points, axis=3).min(axis=2) * gsd
        cos = abs(axis @ axis[i])
        joins[i] = (np.exp(-gap / 0.85) * (cos < 0.93)).sum(axis=1)
        oblique[i] = (np.exp(-gap / 1.05) * ((cos > 0.38) & (cos < 0.90))).sum(axis=1)
        # Parallel edges from gutters, solar panels and level changes can look like one fold.
        offset = (points - line.mean(axis=0)) * gsd
        parallel = (cos > 0.97) & (abs(offset @ normal[i]).max(axis=1) < 1.35)
        along = offset @ axis[i]
        overlap = np.minimum(
            along.max(axis=1), np.linalg.norm(line[1] - line[0]) * gsd / 2
        ) - np.maximum(along.min(axis=1), -np.linalg.norm(line[1] - line[0]) * gsd / 2)
        twins[i] = min(5, np.sum(parallel & (overlap > 1)) - 1)
    pad = int(np.ceil(2.2 / gsd)) + 1
    low = np.maximum(np.floor(roof.bounds[:2]).astype(int) - pad, 0)
    high = np.minimum(np.ceil(roof.bounds[2:]).astype(int) + pad, photo.size)
    gray = np.asarray(photo.crop((*low, *high)).convert("L"), dtype=np.float32) / 255
    stations = (
        points[:, :1]
        + np.linspace(0.10, 0.90, 11)[None, :, None] * (points[:, 1:] - points[:, :1])
        - low
    )

    def sample(off):
        at = (stations + off * normal[:, None] / gsd).astype(np.float32)
        return cv2.remap(
            gray, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    center = sample(0)
    cols, field = [], {}
    for d in OFFSETS[1:]:
        left, right = sample(-d), sample(d)
        field[d] = (left, right)
        contrast = left - right
        channel = center - (left + right) / 2
        lstd, rstd = left.std(axis=1), right.std(axis=1)
        cols.extend(
            (
                abs(contrast).mean(axis=1),
                abs(contrast.mean(axis=1)),
                np.maximum(-channel, 0).mean(axis=1),
                np.maximum(channel, 0).mean(axis=1),
                (center - np.minimum(left, right)).mean(axis=1),
                (np.maximum(left, right) - center).mean(axis=1),
                np.minimum(lstd, rstd),
                np.maximum(lstd, rstd),
            )
        )
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(np.asarray(roof.exterior.coords) - low).astype(np.int32)], 1)
    for hole in roof.interiors:
        cv2.fillPoly(mask, [np.rint(np.asarray(hole.coords) - low).astype(np.int32)], 0)
    # Determine which flank normally faces the light on ridges elsewhere on this roof.
    # The same directional brightness change across a trough has the opposite sign.
    probs = base.probabilities(rows, base._checkpoint()[0])
    left, right = field[1.15]
    brightness = (right - left).mean(axis=1)
    confidence = (probs[:, 1] + probs[:, 2]) ** 3 * np.minimum(1, np.expm1(rows[:, 0]) / 3)
    normal_outer = normal[:, :, None] * normal[:, None, :]
    weighted_normal = confidence[:, None, None] * normal_outer
    response = (confidence * brightness)[:, None] * normal
    # Leave the line itself out so a high hip prior cannot determine its own evidence.
    system = weighted_normal.sum(axis=0) - weighted_normal + 0.35 * np.eye(2)
    sunlight = np.linalg.solve(system, (response.sum(axis=0) - response)[:, :, None])[:, :, 0]
    sun_dir = (normal * sunlight).sum(axis=1)
    solar = [np.linalg.norm(sunlight, axis=1)]
    for d in (0.65, 1.15, 1.85):
        a, b = field[d]
        solar.append((b - a).mean(axis=1) * sun_dir / (abs(sun_dir) + 0.035))
    solar.append(abs(sun_dir))
    # Orient the longitudinal profile from eave to centre and its flanks from dark to light.
    contour = np.asarray(roof.exterior.coords, np.float32)
    depth = np.array(
        [
            [abs(cv2.pointPolygonTest(contour, tuple(map(float, pt)), True)) for pt in line]
            for line in points
        ]
    )
    reverse = depth[:, 0] > depth[:, 1]
    profile = np.stack(
        [
            field[1.85][0],
            field[1.15][0],
            field[0.30][0],
            center,
            field[0.30][1],
            field[1.15][1],
            field[1.85][1],
        ],
        axis=2,
    )
    profile = np.where(reverse[:, None, None], profile[:, ::-1, :], profile)
    profile = np.where((brightness < 0)[:, None, None], profile[:, :, ::-1], profile)
    profile = profile - np.median(profile, axis=(1, 2), keepdims=True)
    patches = [chunk.mean(axis=1) for chunk in np.array_split(profile, 3, axis=1)]
    adjacent = np.zeros((len(points), 2))
    for i, line in enumerate(points):
        distance = np.linalg.norm(line[:, None, None] - points, axis=3).min(axis=(0, 2)) * gsd
        align = abs(axis @ axis[i])
        reach = np.exp(-distance / 0.9) * (align < 0.91)
        adjacent[i] = (reach * probs[:, 3]).max(), (reach * probs[:, 2]).max()
    context = np.column_stack(
        (
            *corner,
            joins.min(axis=1),
            joins.max(axis=1),
            oblique.min(axis=1),
            oblique.max(axis=1),
            twins,
            center.mean(axis=1) - np.median(gray[mask > 0]),
            abs(abs((left - center).mean(axis=1)) - abs((right - center).mean(axis=1))),
            probs[:, 1:],
            *solar,
            adjacent,
            *patches,
            *cols,
        )
    )
    # The direction emitted by the optical detector has no physical significance.
    return np.column_stack((rows, context)).astype(np.float32)


def checkpoint():
    try:
        return _read(WEIGHTS.read_bytes())
    except OSError as exc:
        raise base.FoldModelUnavailable("Valley model unavailable") from exc


@lru_cache(maxsize=1)
def _read(raw):
    try:
        with np.load(BytesIO(raw), allow_pickle=False) as src:
            p = dict(src)
        if tuple(p["features"]) != FEATURES or tuple(p["classes"]) != ("other", "valley", "step"):
            raise ValueError("Incompatible valley features")
        widths = (len(FEATURES), 72, 32, 3)
        shapes = {"mean": (widths[0],), "scale": (widths[0],), "thresholds": (2,)}
        for i in range(3):
            shapes[f"w{i}"] = (widths[i], widths[i + 1])
            shapes[f"b{i}"] = (widths[i + 1],)
        if (
            any(p[k].shape != shape or not np.isfinite(p[k]).all() for k, shape in shapes.items())
            or (p["scale"] <= 0).any()
        ):
            raise ValueError("Invalid valley weights")
        if not 0 < p["thresholds"][1] <= p["thresholds"][0] <= 1:
            raise ValueError("Invalid valley operating points")
    except (KeyError, OSError, ValueError, TypeError, BadZipFile) as exc:
        raise base.FoldModelUnavailable("Valley model unavailable") from exc
    return p, hashlib.sha256(raw).hexdigest()
