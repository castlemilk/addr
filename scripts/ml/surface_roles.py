"""Associate native Vicmap roof instances without conflating use with footprint membership.

Coordinates here are native photo pixels. A mapped footprint is registered once,
before scoring parts. Region extraction and type features never see a trace.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely import Polygon, get_parts
from shapely.affinity import translate

from .eave_context import raster, register, sample


@dataclass
class Region:
    shape: Polygon
    source: str
    score: float


def iou(a, b):
    cross = (a & b).area
    return cross / max(1e-6, a.area + b.area - cross)


def largest(q):
    return max(
        (p for p in get_parts(q) if p.geom_type == "Polygon"),
        key=lambda p: p.area,
        default=Polygon(),
    )


def components(mask, g, area=3):
    cs = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in cs:
        if cv2.contourArea(c) * g * g < area:
            continue
        piece = largest(Polygon(c[:, 0]).buffer(0)).simplify(0.16 / g)
        if piece.is_valid and piece.area * g * g >= area:
            yield piece


def proposals(sc, q, g, fields):
    # Deduplicate near-identical responses to two prompts, even for a tiny
    # patio that is itself the mapped object. Retain submasks within a roof.
    opts = []
    for j, src in enumerate(["building", "cover"]):
        for a, s in zip(sc.cache[f"p{j}"], sc.cache[f"s{j}"], strict=True):
            if s < (0.28 if j == 0 else 0.22):
                continue
            for p in components(a > 127, g):
                if p.distance(q) * g <= 2.6:
                    opts.append(Region(p, src, float(s)))
    if not opts:
        return []
    roofs = [o for o in opts if o.source == "building" and iou(o.shape, q) > 0.18]
    anchor = max(roofs or opts, key=lambda o: iou(o.shape, q) * (0.8 + 0.2 * o.score))
    if iou(anchor.shape, q) < 0.09:
        return []
    extra = (fields["context"][:, :, 2] + fields["direct"][:, :, 2]) * 0.5
    for patch in components(extra > 0.53, g, 5):
        if patch.distance(q) * g <= 0.8 and patch.area < 0.65 * q.area:
            opts.append(Region(patch, "context", 0.5))
    out = [anchor]
    for o in sorted(opts, key=lambda z: -z.score):
        p = o.shape
        if p.distance(anchor.shape) * g > 3 or any(iou(p, v.shape) > 0.57 for v in out):
            continue
        if p.area > anchor.shape.area * 1.25 and (p & anchor.shape).area > 0.58 * anchor.shape.area:
            # Keep only the additional evidence when the prompted mask
            # wraps the target rather than erasing the smaller instance.
            p = largest(p - anchor.shape)
            if p.area * g * g < 5:
                continue
            o = Region(p, o.source, o.score)
        if any(
            (p & v.shape).area > 0.76 * min(p.area, v.shape.area)
            and min(p.area, v.shape.area) > 0.58 * max(p.area, v.shape.area)
            for v in out
        ):
            continue
        out.append(o)
    return out


def colour(rgb):
    rgb = rgb.astype("f")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    green = rgb[:, :, 1] - 0.5 * (rgb[:, :, 0] + rgb[:, :, 2])
    pavement = (np.ptp(rgb, axis=2) < 24) & (gray > 93) & (gray < 230) & (abs(lap) < 20)
    return np.dstack([rgb, gray, abs(lap), green, pavement])


def appearance(c, p, g, view):
    # Probe all four sides, since a driveway is not always at the bottom.
    m = raster(p, c.shape[:2])
    x = c[m]
    v = np.asarray(p.minimum_rotated_rectangle.exterior.coords)
    lengths = np.linalg.norm(np.diff(v, axis=0), axis=1)
    short, long = min(lengths) * g, max(lengths) * g
    light = x[:, 3]
    runs = []
    for a, b in zip(v[:-1], v[1:], strict=True):
        mid = (a + b) * 0.5
        n = mid - v[:4].mean(0)
        n /= np.linalg.norm(n)
        # A strip starting beyond the eave. Exclude likely buildings.
        pts = (
            a
            + (b - a) * np.linspace(0.1, 0.9, 14)[None, :, None]
            + n * np.linspace(0.48, 3.75, 14)[:, None, None] / g
        )
        px = sample(c, pts)
        clear = sample(view.raw[:, :, :3], pts).max(-1) < 0.36
        inside = (
            (pts[:, :, 0] >= 0)
            & (pts[:, :, 0] < c.shape[1])
            & (pts[:, :, 1] >= 0)
            & (pts[:, :, 1] < c.shape[0])
        )
        runs.append(
            [
                np.mean(px[:, :, 6] * clear * inside),
                np.mean((px[:, :, 5] > 9) * inside),
                np.mean((px[:, :, 3] < 65) * inside),
            ]
        )
    runs = np.array(runs)
    # Periodic bands, with no assumption that a translucent roof is open.
    uv = np.linspace(0.12, 0.88, 32)
    strip = sample(c, v[0] + (v[1] - v[0]) * uv[None, :, None] + (v[3] - v[0]) * uv[:, None, None])
    lines = []
    for d in [0, 1]:
        y = strip[:, :, 3].mean(d)
        lines.append(np.abs(np.fft.rfft(y - y.mean()))[2:11].max() / len(y))
    return dict(
        area=p.area * g * g,
        short=short,
        long=long,
        aspect=short / long,
        box=p.area * g * g / (short * long),
        intensity=np.mean(light),
        variation=np.std(light),
        texture=x[:, 4].mean(),
        stripe=max(lines),
        green=np.mean(x[:, 5] > 10),
        saturation=np.ptp(x[:, :3], axis=1).mean(),
        shade=np.mean(light < 79),
        pavement=runs[:, 0].max(),
        pavedSides=runs[:, 0].mean(),
        garden=runs[:, 1].max(),
        dark=runs[:, 2].max(),
        roof=view.raw[m, 0].mean(),
        patio=view.raw[m, 1].mean(),
        canopy=view.raw[m, 3].mean(),
    )


def describe(sc, fields, p, g):
    view = register(sc, p, g)
    q = translate(p, *(view.shift / g))
    options = proposals(sc, q, g, fields)
    result = dict(alignment=view.detail, regions=[])
    if not options:
        return result
    a = options[0].shape
    c = colour(sc.im)
    colours = np.median(c[raster(a, c.shape[:2]), :3], axis=0)
    for o in options:
        b = o.shape
        m = raster(b, c.shape[:2])
        if not m.any():
            continue
        visual = appearance(c, b, g, view)
        # Use target-relative contact and photo competition separately from type.
        geom = dict(
            score=o.score,
            building=o.source == "building",
            contextMask=o.source == "context",
            scale=b.area / q.area,
            anchorPart=(b & a).area / b.area,
            anchorShare=(b & a).area / a.area,
            inside=(q & b).area / b.area,
            contribution=(q & b).area / q.area,
            gap=a.distance(b) * g,
            toStart=b.distance(q) * g,
            contact=b.boundary.intersection(a.buffer(0.45 / g)).length * g,
            touch=b.boundary.intersection(a.buffer(0.7 / g)).length / b.length,
            far=(b - q.buffer(0.55 / g)).area / b.area,
            offset=view.spread,
            support=view.purity,
            difference=np.linalg.norm(np.median(c[m, :3], axis=0) - colours),
        )
        for key, layer in fields.items():
            z = layer[m]
            geom[key + "Main"] = z[:, 1].mean()
            geom[key + "Cover"] = z[:, 2].mean()
        result["regions"].append(
            dict(
                source=o.source,
                shape=b,
                feature={k: float(v) for k, v in (visual | geom).items()},
                visual=list(visual),
            )
        )
    return result
