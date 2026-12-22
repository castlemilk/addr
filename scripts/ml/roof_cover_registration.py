"""Register two aerial measurements of a small roof return using eaves outside its interior."""

import hashlib
from functools import cache

import cv2
import numpy as np
from shapely import normalize
from shapely.geometry import Polygon

from . import roof_cover_optics as optics
from . import roof_end_surfaces as previous

VERSION = "registered-cover-surfaces-v3"


def rim_samples(corners, rim, g):
    a, b, c, d = corners
    edges = [(a, b), (b, c), (c, d)]
    for start, stop in zip(rim, np.roll(rim, -1, axis=0), strict=True):
        if np.linalg.norm(start - stop) * g < 1.4:
            continue
        if any(
            np.linalg.norm(start - u) + np.linalg.norm(stop - v) < 0.025 / g
            or np.linalg.norm(start - v) + np.linalg.norm(stop - u) < 0.025 / g
            for u, v in edges[:3]
        ):
            continue
        edges.append((start, stop))

    samples, normals, slices = [], [], []
    for start, stop in edges:
        axis = stop - start
        length = np.linalg.norm(axis)
        count = int(np.clip(round(length * 0.65), 6, 36))
        along = np.linspace(0.16, 0.84, count)
        begin = len(samples)
        samples.extend(start + along[:, None] * axis)
        normals.extend([axis[::-1] * [-1, 1] / length] * count)
        slices.append(slice(begin, begin + count))
    return np.asarray(samples), np.asarray(normals), slices


def registration(image, corners, support, g):
    """Choose a native-pixel shift before measuring any colour inside the projection."""
    points, normals, groups = support
    if len(groups) < 6:
        return None
    span = min(np.linalg.norm(corners[1] - corners[2]), np.linalg.norm(corners[0] - corners[1]))
    radius = int(min(0.72 / g, 0.22 * span, 10))
    if radius < 1:
        return None
    pad = radius + 3
    lo = np.maximum(np.floor(points.min(axis=0)).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(points.max(axis=0)).astype(int) + pad + 1, image.size)
    inside = ((points >= lo + pad) & (points < hi - pad)).all(axis=1)
    if not all(inside[s].all() for s in groups[:3]) or sum(inside[s].all() for s in groups[3:]) < 3:
        return None
    crop = np.asarray(image.crop((*lo, *hi)).convert("L"), dtype=np.float32)
    crop = cv2.GaussianBlur(crop, (3, 3), 0.65)
    grid = np.arange(-radius, radius + 1)
    shifts = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    distance = np.linalg.norm(shifts, axis=1)
    shifts = shifts[distance <= radius]
    distance = np.linalg.norm(shifts, axis=1)
    loc = (points[None] - lo + shifts[:, None]).astype(np.float32)
    directed = np.zeros(loc.shape[:2], np.float32)
    for dim, orders in enumerate(((1, 0), (0, 1))):
        gradient = cv2.Sobel(crop, cv2.CV_32F, *orders, ksize=3, scale=0.125)
        directed += cv2.remap(gradient, loc, None, cv2.INTER_LINEAR) * normals[None, :, dim]
    response = np.minimum(abs(directed), 42)
    groups = [s for s in groups if inside[s].all()]

    def edge_scores(half):
        scores = np.column_stack([np.median(response[:, s][:, half::2], axis=1) for s in groups])
        local = scores[:, :3].mean(axis=1)
        return scores[:, :3], local, scores[:, 3:].mean(axis=1)

    first, second = (edge_scores(i) for i in (0, 1))
    zero = int(np.argmin(distance))
    quality = [(local + 0.8 * body - 1.0 * distance) for _, local, body in (first, second)]
    best = int(np.argmax(quality[0] + quality[1]))
    edges = (first[0] + second[0]) / 2
    body = (first[2] + second[2]) / 2
    shift = shifts[best]
    if best != zero and (
        min(q[best] - q[zero] for q in quality) < 1.0
        or np.linalg.norm(shifts[quality[0].argmax()] - shifts[quality[1].argmax()]) * g > 0.30
        or body[best] < body[zero] - 0.75
    ):
        best, shift = zero, shifts[zero]
    return dict(
        shift=shift,
        edges=edges[best],
        body=float(body[best]),
        bodyGain=float(body[best] - body[zero]),
    )


def bounded_fitting(image, corners, g):
    """Check for one surrounding roof finish, allowing small isolated marks in its interior."""
    observation = optics.observe(image, corners, g)
    if observation is None:
        return None
    details, sheet = observation
    h, w = sheet.shape[:2]

    # The sampling grid starts 8% inside the outline. At a small projection,
    # that still includes the gutter. Keep a physical clearance at the free
    # eaves, with at least half the sheet remaining for the crease check.
    def inset(n):
        return max(1, min(round(n * 0.23), round(0.42 / g - (0.08 / 0.84) * n)))

    core = sheet[inset(h) : -max(1, round(0.11 * h)), inset(w) : -inset(w)]
    if min(core.shape[:2]) < 7:
        return None
    base = np.median(core, axis=(0, 1))
    if not 52 <= base.mean() <= 220 or base[1] > 1.08 * max(base[0], base[2]) + 3:
        return None
    gray = core.mean(axis=2)
    delta = abs(core - base).max(axis=2)
    inlier = delta <= 24
    if inlier.mean() < 0.78:
        return None
    for half in np.array_split(inlier, 2):
        if min(q.mean() for q in np.array_split(half, 2, axis=1)) < 0.55:
            return None
    for cross in (core, core.transpose(1, 0, 2)):
        left, right = np.array_split(cross, 2)
        if np.abs(np.median(left, axis=(0, 1)) - np.median(right, axis=(0, 1))).max() > 18:
            return None
        light = cross.mean(axis=2)
        # A vent can dominate a short cross-section. A seam continues at the
        # same location across the roof, with consistent bright or dark polarity.
        ridge = light[1:-1] - (light[2:] + light[:-2]) / 2
        crest = np.maximum((ridge > 9).mean(axis=1), (ridge < -9).mean(axis=1))
        jump = light[2:] - light[:-2]
        step = np.maximum((jump > 16).mean(axis=1), (jump < -16).mean(axis=1))
        if max(crest[1:-1].max(), step[1:-1].max()) >= 0.70:
            return None
    mask = np.uint8((delta > 26) | (abs(gray - base.mean()) > 22))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    height, width = mask.shape
    for x, y, sw, sh, area in stats[1:count]:
        if area < 3:
            continue
        rim_trim = (sh <= 2 and (y == 0 or y + sh == height)) or (
            sw <= 2 and (x == 0 or x + sw == width)
        )
        if not rim_trim and (sw > 0.55 * width or sh > 0.55 * height or area > 0.17 * mask.size):
            return None
    if previous.visible_hip(image, corners, g):
        return None
    return {
        **details,
        "materialShare": round(float(inlier.mean()), 3),
        "evidence": "continuous roof material around isolated variations",
    }


def paired_measurement(images, corners, rim, g):
    if g <= 0 or len(images) < 2 or len({im.size for im in images}) != 1:
        return None
    support = rim_samples(corners, rim, g)
    alignment = [registration(im, corners, support, g) for im in images]
    if not all(alignment):
        return None
    shifts = np.array([a["shift"] for a in alignment])
    # The displayed outline needs at least one capture tied directly to it.
    if min(np.linalg.norm(shifts, axis=1)) * g > 0.22:
        return None
    if any(np.linalg.norm(a["shift"]) * g > 0.32 and a["bodyGain"] < 0.5 for a in alignment):
        return None
    pad = int(np.ceil(0.6 / g)) + 3
    lo = np.floor(corners.min(axis=0)).astype(int) - pad
    hi = np.ceil(corners.max(axis=0)).astype(int) + pad + 1
    chips = []
    for im, shift in zip(images, shifts, strict=True):
        if (lo + shift < 0).any() or (hi + shift > im.size).any():
            return None
        chips.append(im.crop(tuple(np.r_[lo + shift, hi + shift])))
    coords = corners - lo
    edges = np.min([q["edges"] for q in alignment], axis=0)
    evidence = previous.paired_observations(chips, coords, g) if np.any(shifts) else None
    if evidence is None:
        evidence = [bounded_fitting(im, coords, g) for im in chips]
    if not all(evidence) or len({r["sampleDigest"] for r in evidence}) < 2:
        return None
    rgb_edges = np.min([r.get("edgeContrast", [0, 0, 0]) for r in evidence], axis=0)
    if not (
        (edges[1] >= 4 and max(edges[0], edges[2]) >= 5)
        or (rgb_edges[1] >= 24 and max(rgb_edges[0], rgb_edges[2]) >= 24)
    ):
        return None
    if all("materialShare" in r for r in evidence) and min(r["halfContrast"] for r in evidence) > 8:
        return None
    return [
        {
            **r,
            "sampleShiftPx": a["shift"].tolist(),
            "widerEaveGain": round(a["bodyGain"], 2),
            "rimResponse": a["edges"].round(2).tolist(),
        }
        for r, a in zip(evidence, alignment, strict=True)
    ]


def supplementary(roof, g, captures, skip=()):
    corners_list = list(previous.projections(roof, g))
    if not corners_list:
        return
    views = captures()
    if not views or not views.get("views"):
        return
    scale = views["factor"]
    origin = views["origin"]
    rim = (np.asarray(roof.exterior.coords[:-1]) - origin) * scale
    for corners in corners_list:
        panel = Polygon(corners)
        uid = "cover-" + hashlib.sha256(normalize(panel).wkb).hexdigest()[:16]
        if uid in skip:
            continue
        evidence = paired_measurement(
            [views["image"], *views["views"]], (corners - origin) * scale, rim, g / scale
        )
        if evidence:
            yield (
                panel,
                dict(
                    id=uid,
                    form="likely-single-plane",
                    status="inferred",
                    version=VERSION,
                    ring=corners.tolist(),
                    join=corners[[0, 3]].tolist(),
                    areaM2=round(panel.area * g**2, 3),
                    observations=evidence,
                ),
            )


def resolve(photo, roof, g, graph, objects=(), optics=None, *, sparse=False):
    @cache
    def captures():
        return optics() if callable(optics) else optics

    result = previous.resolve(photo, roof, g, graph, objects, captures, sparse=sparse)
    if graph.get("heightSource"):
        return result
    existing = {r["id"] for r in result.get("roofAttachments", [])}
    for panel, mark in supplementary(roof, g, captures, existing):
        result = previous.apply_cover(result, panel, mark, roof, g)
    return result


def for_scene(root, scene, photo, roof, g, graph, *, sparse=False):
    from .query_small_eaves import blind

    def captures():
        native = {}
        try:
            blind(root, scene, photo, roof, g, stepped=True, optics=native)
        except OSError:
            return {}
        return native

    return resolve(photo, roof, g, graph, scene.get("objects", []), captures, sparse=sparse)
