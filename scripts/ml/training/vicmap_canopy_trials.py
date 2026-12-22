"""Produce reproducible native ridge-end observations and controlled tree/cut-outline trials."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Point, Polygon

from .. import vicmap_ridge_continuation as model
from .fit_mooroolbark_vicmap import seed


@dataclass
class Tip:
    group: str
    old_error: float
    candidates: list
    false_line: bool = False


def target_error(p, end, marks, g):
    """Locate the independently marked terminal point for a drawn axis, when one is identifiable."""
    axis = p[end] - p[1 - end]
    length = np.linalg.norm(axis)
    axis /= max(length, 1.0e-7)
    closest = None
    for m in marks:
        if m["kind"] != "ridge" or len(m["points"]) != 2:
            continue
        truth = model.path(m) * g
        size, direction = model.axes(truth[None])
        if abs(direction[0] @ axis) < 0.975:
            continue
        station = (truth - p[1 - end]) @ axis
        across = abs((truth - p[1 - end]) @ (axis[::-1] * [-1, 1]))
        overlap = max(0.0, min(length, station.max()) - max(0.0, station.min()))
        if across.mean() > 0.55 or overlap < 0.50 * min(length, size[0]):
            continue
        ix = np.argmax(station)
        quality = overlap / max(length, size[0]) - 0.45 * across.mean()
        if closest is None or quality > closest[0]:
            closest = quality, truth[ix]
    return None if closest is None else closest[1]


def summarize(candidates, old, target, g, group):
    none = target is None
    e0 = 0.0 if none else float(np.linalg.norm(old * g - target))
    rows = []
    for q in candidates:
        dist = q["distanceM"]
        now = dist if none else float(np.linalg.norm(np.array(q["tip"]) * g - target))
        rows.append((q["x"], e0 - now, dist, now))
    return Tip(group, e0, rows, none)


def natural(im, roof, g, lines, marks, complete):
    frame = model.Frame(im, roof, g)
    result = []
    for i, line in enumerate(lines):
        if line["kind"] != "ridge":
            continue
        for end in (0, 1):
            ops = frame.proposals(lines, i, end)
            if not ops:
                continue
            p = model.path(line)
            t = target_error(p * g, end, marks, g)
            if t is not None or complete:
                result.append(summarize(ops, p[end], t, g, "natural"))
    return result


def canopy(im, tip, u, g, rng, hidden):
    """A repeatable, mottled crown on the same image, either beside or across the old stop."""
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    n = u[::-1] * [-1, 1]
    radius = rng.uniform(1.4, 2.6) / g
    centre = tip + n * rng.choice((-1, 1)) * radius * (
        rng.uniform(0.72, 1.25) if not hidden else rng.uniform(0.0, 0.52)
    )
    h, w = a.shape[:2]
    ox, oy = np.maximum(0, np.floor(centre - radius * 1.3).astype(int))
    ex, ey = np.minimum([w, h], np.ceil(centre + radius * 1.3 + 1).astype(int))
    if ox >= ex or oy >= ey:
        return im
    y, x = np.mgrid[oy:ey, ox:ex]
    d = np.sqrt(((x - centre[0]) / radius) ** 2 + ((y - centre[1]) / (0.86 * radius)) ** 2)
    noise = cv2.GaussianBlur(rng.normal(size=d.shape).astype("float32"), (0, 0), 1.6)
    alpha = np.clip((1.0 + 0.37 * noise - d) * 9, 0, 1)
    shade = np.clip(1.0 + 0.55 * noise + 0.12 * rng.normal(size=d.shape), 0.48, 1.52)
    color = (
        np.array([rng.uniform(50, 73), rng.uniform(83, 115), rng.uniform(43, 72)])
        * shade[:, :, None]
    )
    a[oy:ey, ox:ex] = a[oy:ey, ox:ex] * (1 - alpha[:, :, None]) + color * alpha[:, :, None]
    return Image.fromarray(a.clip(0, 255).astype("uint8"))


def clipped(im, roof, g, p, end, rng):
    """Cut the photographed corner with a sloping boundary and shorten the line to the cut."""
    start, target = p[1 - end], p[end]
    d = target - start
    size = np.linalg.norm(d) * g
    u = d / max(1e-8, np.linalg.norm(d))
    n = u[::-1] * [-1, 1]
    depth = min(rng.uniform(1.20, 4.25), size * 0.34)
    half = rng.uniform(1.6, 3.3)
    side = rng.uniform(0.15, 0.65) * half * rng.choice((-1, 1))
    # The independently surveyed rim on either side survives this local notch.
    a = target + (-depth * u + side * n) / g
    b = target + (1.8 * u + (side - half * 2.2) * n) / g
    c = target + (1.8 * u + (side + half * 2.2) * n) / g
    cut = roof.difference(Polygon([a, b, c]))
    if cut.geom_type != "Polygon" or cut.is_empty or not cut.is_valid:
        return None
    closest = model.distances_on_ray(start + u * 0.06 / g, u, cut.exterior, (size + 0.6) / g)
    if not closest:
        return None
    tip = start + u * (closest[0] + 0.06 / g - rng.uniform(0.05, 0.25) / g)
    missing = (target - tip) @ u * g
    if missing < 0.65 or missing > 4.75 or not cut.covers(Point(tip)):
        return None
    return cut, tip, u


def stress(im, roof, g, marks, uid, complete, phase):
    rng = np.random.default_rng(seed("canopy-ridge/" + phase + "/" + uid))
    records = []
    ridges = [m for m in marks if m["kind"] == "ridge" and len(m["points"]) == 2]
    edges = []
    for m in ridges:
        p = model.path(m)
        if np.linalg.norm(p[1] - p[0]) * g < 4.2:
            continue
        for end in (0, 1):
            if roof.exterior.distance(Point(p[end])) * g < 0.42:
                edges.append((p, end, True))
    # A flat roof can still have a painted seam or a visible sheet join. Keep those in the negatives.
    if not ridges and complete and not roof.interiors:
        rim = np.array(roof.minimum_rotated_rectangle.exterior.coords)
        dims, dirs = model.axes(np.stack((rim[:-1], rim[1:]), axis=1))
        mid = np.array(roof.representative_point().coords)[0]
        axis = dirs[np.argmax(dims)]
        stops = [
            model.distances_on_ray(mid, v, roof.exterior, dims.max() * 1.7) for v in (-axis, axis)
        ]
        if all(stops):
            p = np.stack([mid - axis * stops[0][0], mid + axis * stops[1][0]])
            if np.linalg.norm(p[1] - p[0]) * g >= 4.2:
                edges.append((p, int(rng.integers(2)), False))
    if len(edges) > 4:
        edges = [edges[i] for i in rng.choice(len(edges), 4, replace=False)]
    for p, end, real in edges:
        for hidden in (False, True):
            pack = clipped(im, roof, g, p, end, rng)
            if pack is None:
                continue
            cut, tip, u = pack
            picture = canopy(im, tip, u, g, rng, hidden)
            short = p.copy()
            short[end] = tip
            stub = dict(kind="ridge", points=short.tolist())
            frame = model.Frame(picture, cut, g)
            ops = frame.proposals([stub], 0, end)
            group = ("covered" if hidden else "beside") if real else "false-crease"
            records.append(summarize(ops, tip, p[end] * g if real else None, g, group))
            if real:
                # Keep the same eave hypothesis and canopy. Move the photographed roof edge to
                # the old stop, so extending would really trace the garden or the lower roof.
                shift = tip - p[end]
                src = np.array(im.convert("RGB"))
                stopped = cv2.warpAffine(
                    src,
                    np.array([[1.0, 0.0, shift[0]], [0.0, 1.0, shift[1]]]),
                    (src.shape[1], src.shape[0]),
                    borderMode=cv2.BORDER_REFLECT,
                )
                stopped = canopy(
                    Image.fromarray(stopped),
                    tip,
                    u,
                    g,
                    np.random.default_rng(seed(uid + str(end) + str(hidden) + str(float(tip[0])))),
                    hidden,
                )
                at_stop = model.Frame(stopped, cut, g).proposals([stub], 0, end)
                records.append(summarize(at_stop, tip, tip * g, g, "true-stop"))
                # Two observed hips already meet a true ridge tip. The structural stop is visible
                # to the model even if the surrounding eave and imagery suggest a continuation.
                n = u[::-1] * [-1, 1]
                fan = [
                    dict(
                        kind="hip",
                        points=[tip.tolist(), (tip + (-u * 1.4 + d * n * 1.7) / g).tolist()],
                    )
                    for d in (-1, 1)
                ]
                reject = frame.proposals([stub, *fan], 0, end)
                records.append(summarize(reject, tip, tip * g, g, "intact-junction"))
    return records
