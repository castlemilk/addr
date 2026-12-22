"""Find lower sections along any side of a roof, including a rectangular footprint."""

import hashlib
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .roof_shadow_eaves import Frame, eligible
from .roof_valley_release import probability

VERSION = "eave-strips-v1"
MODEL = Path(__file__).resolve().parent / "data" / "fold-model" / VERSION
PITCH = 0.125


@dataclass
class Side:
    frame: Frame
    depths: np.ndarray
    features: np.ndarray

    def section(self, depth, g):
        # A half-plane cut keeps every unrelated return on the far side.
        f = self.frame
        return Polygon(
            f.world([[-1, -1], [depth, -1], [depth, f.width + 1], [-1, f.width + 1]]) / g
        )


def directions(roof, g):
    if (
        roof.has_z
        or not 0.035 <= g <= 0.25
        or roof.geom_type != "Polygon"
        or roof.is_empty
        or not roof.is_valid
        or not 40 <= roof.area * g * g <= 1400
    ):
        return
    # Projected survey triangles can leave slivers smaller than an image
    # pixel. They must not veto an exterior scan. Keep the supplied geometry
    # (including all holes) for the actual cut. Never bridge a courtyard.
    if sum(Polygon(ring).area for ring in roof.interiors) > 2:
        return
    r = np.array(roof.exterior.coords)[:-1] * g
    if len(r) < 4 or len(r) > 80:
        return
    # Vote modulo 90 degrees, then orient the same pair of axes four ways.
    edges = np.roll(r, -1, axis=0) - r
    spans = np.linalg.norm(edges, axis=1)
    vote = np.dot(spans**2, np.exp(4j * np.arctan2(edges[:, 1], edges[:, 0])))
    if abs(vote) < 0.54 * np.dot(spans, spans):
        return
    angle = np.angle(vote) / 4
    u = np.array([np.cos(angle), np.sin(angle)])
    for _ in range(4):
        v = u[::-1] * [-1, 1]
        axes = np.column_stack([u, v])
        points = r @ axes
        origin = points.min(0)
        length, width = np.ptp(points, axis=0)
        if 5.1 <= length <= 60 and 4.0 <= width <= 60:
            yield Frame(axes @ origin, axes, length, width, 0), points - origin
        u = v


def features(rgb, frame, rim, g, *, align_mask=False):
    """Measure coherent edge changes between a dark outer strip and the inboard roof.

    Work in metres, then transform the proposed edge back to the original frame.
    Each column of the rectified image is a perpendicular section of this eave.
    """
    step = PITCH
    depth, width = frame.length, frame.width
    rows = int(np.ceil(depth / step))
    cols = int(np.ceil(width / step))
    y, x = np.indices((rows, cols), dtype="f4")
    sites = frame.world(np.stack((y + 0.5, x + 0.5), axis=2) * step) / g
    uv = sites.astype("f4")
    mask = np.zeros((rows, cols), np.uint8)
    # Frame coordinates are (depth, width). In the rectified image these
    # are (row, column), while OpenCV requires (column, row). Keep the
    # old order only for the original weights and their frozen replay.
    pixel_xy = rim[:, ::-1] if align_mask else rim
    cv2.fillPoly(mask, [np.rint((pixel_xy / step - 0.5) * 16).astype("i4")], 1, shift=4)
    inside = mask.astype(bool)
    if np.any(uv[inside] < 1) or np.any(uv[inside] >= np.array(rgb.shape[1::-1]) - 1):
        return
    # Match the training sampler on OpenCV 4 and 5. Float maps otherwise
    # round some samples differently, moving the winning cut by two pixels.
    maps = cv2.convertMaps(uv, None, cv2.CV_16SC2)
    data = cv2.remap(rgb, *maps, cv2.INTER_LINEAR).astype("f4")
    grey = data @ np.array([0.299, 0.587, 0.114], dtype="f4")
    if (inside & (grey < 95)).sum() < 1.5 / step**2:
        return
    # Interior looks across the eave, not at adjacent lawn. We require enough
    # adjacent foreground on both sides of the potential step.
    indices = np.arange(6, min(int(0.56 * rows), 73, rows - 15))
    if not len(indices):
        return

    def integral(a):
        return np.concatenate((np.zeros_like(a[:1]), np.cumsum(a, axis=0)))

    count = integral(mask.astype("f4"))
    total = count[-1].sum()
    strip = count[indices].sum(axis=1)
    section = inside[indices - 3] & inside[indices + 3] & inside[indices + 7]
    possible = (strip >= 3 / step**2) & (strip < 0.415 * total) & (section.sum(1) >= 20)
    if not possible.any():
        return
    i = indices[possible]
    section = section[possible]
    n = section.sum(1)

    def mean(values):
        return np.sum(values * section, axis=1) / n

    def change(channel, offset, span):
        prefix = integral(channel)
        left = (prefix[i - offset] - prefix[i - offset - span]) / span
        right = (prefix[i + offset + span] - prefix[i + offset]) / span
        return left, right

    dark, light = change(grey, 1, 4)
    gain = light - dark
    outer = count[i].sum(axis=1)

    def split(channel):
        acc = integral((channel * inside).sum(axis=1))
        return acc[i] / outer, (acc[-1] - acc[i]) / (total - outer)

    low, high = split(grey)
    shade, rest = split(grey < 88)
    good = mean((gain > 15) & (dark < 91))
    # The remaining features are deliberately independent of a specific pitch.
    keep = (low < 110) & (high - low > 9) & (good > 0.10) & (mean(gain) > 3)
    if not keep.any():
        return

    def context(a):
        return np.mean(np.stack([a[i + j] for j in range(-2, 3)]), axis=0)

    edge = grey[i + 1] - grey[i - 2]
    inner = grey[i + np.arange(7, 15)[:, None]].mean(0)
    xedge = np.abs(np.diff(grey, axis=1, prepend=grey[:, :1]))
    yedge = np.abs(np.diff(grey, axis=0, prepend=grey[:1]))
    saturation = data.max(2) - data.min(2)
    green = data[:, :, 1] - 0.5 * (data[:, :, 0] + data[:, :, 2])
    pos = i * step
    # Corners at the same depth are evidence of a return, not a requirement.
    stops = rim[:, 0]
    dist = np.abs(pos[:, None] - stops)
    near = dist < 0.32
    left = np.min(np.where(near, rim[:, 1], width), axis=1)
    right = np.max(np.where(near, rim[:, 1], 0), axis=1)
    span = np.maximum(right - left, 0)
    runs = (np.diff(section.astype("i4"), axis=1) > 0).sum(1)
    depth_profile = (section & (count[i] >= i[:, None] * 0.8)).sum(1) / n
    flags = [
        pos,
        pos / depth,
        np.full_like(pos, width),
        outer / total,
        n * step,
        n / cols,
        runs,
        depth_profile,
        dist.min(1),
        near.sum(1),
        span / width,
        np.clip(outer / (i * cols), 0, 1),
        (total - outer) / ((rows - i) * cols),
        low,
        high,
        high - low,
        low / (high + 1),
        shade,
        rest,
        shade - rest,
        mean(dark),
        mean(light),
        mean(gain),
        mean(inner - dark),
        mean(light - inner),
        good,
        mean(gain > 30),
        mean(gain < 0),
        mean(edge > 12),
        mean(edge),
        mean(abs(edge)),
        mean(abs(gain)),
        mean(gain**2) - mean(gain) ** 2,
        mean(inside[i + 14]),
        mean((light > 88) & (inner > 88)),
        mean((grey[i - 5] < 88) & (grey[i - 3] < 88) & (inner > 88)),
        mean(context(yedge)),
        mean(context(xedge)),
        mean(np.max(np.stack([grey[i + j] for j in range(-1, 2)]), axis=0) - light),
    ]
    for channel in (green, saturation, xedge, yedge, grey < 55, grey > 125):
        a, b = split(channel)
        flags.extend([a, b])
    # Do both ends of the apparent step reach a supporting side? A band
    # surrounded by roof pixels often belongs to a panel or a pitch shadow.
    bounds = np.column_stack(
        (np.argmax(section, axis=1), cols - 1 - np.argmax(section[:, ::-1], axis=1))
    )
    endpoints = np.clip(
        bounds[:, :, None] + np.array([1, -1])[None, :, None] * np.arange(1, 5), 0, cols - 1
    )
    for lightmap in (grey, xedge):
        values = lightmap[i[:, None, None, None] + np.arange(-4, 5), endpoints[:, :, :, None]]
        ends = values.mean(axis=(2, 3))
        flags.extend([ends.min(1), ends.max(1)])
    for channel in (data[:, :, 0], data[:, :, 2], green, saturation):
        a, b = change(channel, 1, 4)
        flags.extend([mean(b - a), mean(abs(b - a))])
    return Side(frame, pos[keep], np.column_stack(flags)[keep].astype("f4"))


def bank(photo, roof, g, *, align_mask=False):
    rgb = np.asarray(photo.convert("RGB"))
    return [
        s
        for frame, rim in directions(roof, g)
        if (s := features(rgb, frame, rim, g, align_mask=align_mask)) is not None
    ]


def coherent(x):
    """Veto narrow fragments, competing edge directions and a dark inboard face."""
    width, outside, inside, reversed_edge, backing = x[..., [5, 13, 14, 27, 33]].T
    return (
        (width >= 0.5) & (backing >= 0.9) & (reversed_edge < 0.33) & (inside >= 80) & (outside < 95)
    )


@cache
def model():
    card = json.loads(MODEL.with_suffix(".json").read_text())
    path = MODEL.with_suffix(".npz")
    if (
        card["version"] != VERSION
        or not card["reviewOnly"]
        or hashlib.sha256(path.read_bytes()).hexdigest() != card["weights"]
    ):
        raise ValueError("Wrong strip model")
    with np.load(path, allow_pickle=False) as f:
        return card, dict(f)


def polygon(p):
    return dict(ring=list(p.exterior.coords), holes=[list(r.coords) for r in p.interiors])


def partition(roof, side, depth, g):
    if depth <= 0:
        return
    strip = side.section(depth, g)
    main = roof.difference(strip)
    lower = roof.intersection(strip)
    if (
        any(p.geom_type != "Polygon" or not p.is_valid or p.is_empty for p in (main, lower))
        or lower.area * g * g < 2
        or main.area < 0.60 * roof.area
        or abs(main.area + lower.area - roof.area) * g * g > 1e-6
    ):
        return
    return dict(upper=polygon(main), lower=polygon(lower), reviewOnly=True)


def strip_veto(p, g):
    """Require a substantial band along an eave. Deep wings need a different model.

    Use the area per metre of shared eave. The deepest point can be very
    misleading when a stepped perimeter only touches one end of the cut.
    """
    upper, lower = [Polygon(q["ring"], q["holes"]) for q in (p["upper"], p["lower"])]
    span = upper.intersection(lower).length * g
    if span <= 0 or p["depthM"] > span:
        return "deep wing"
    if lower.area * g * g < 2.0 * span:
        return "thin rim"
    return None


def scan(photo, roof, g):
    """Return a single review hypothesis. Never substitute a runner-up after a veto."""
    sides = bank(photo, roof, g)
    if not sides:
        return {"candidates": 0, "reason": "no edge", "proposal": None}
    card, weights = model()
    x = np.vstack([s.features for s in sides])
    scores = probability(x, weights)
    best = int(np.argmax(scores))
    out = dict(candidates=len(x), score=float(scores[best]), proposal=None)
    if scores[best] < card["cutoff"]:
        return dict(out, reason="weak")
    if not coherent(x[best]):
        return dict(out, reason="edge veto")
    for s in sides:
        if best < len(s.depths):
            depth = float(s.depths[best]) - card["bufferM"]
            p = partition(roof, s, depth, g)
            if p is None:
                return dict(out, reason="invalid partition")
            p["depthM"] = depth
            if reason := strip_veto(p, g):
                return dict(out, reason=reason, rejected=p)
            return dict(out, proposal=p, reason="review")
        best -= len(s.depths)
    raise AssertionError("No side for ranked cut")


def review(graph, photo, roof, g):
    """Non-mutating review API for a graph already processed by the shadow stage."""
    if not eligible(graph, roof, g):
        return None
    return scan(photo, roof, g)["proposal"]
