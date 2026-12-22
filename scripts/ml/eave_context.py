"""Register an aerial once, then compare entire eaves without moving the map.

The camera estimate is held fixed across every option. An instance can support
a second surface without providing a licence to expand the outer boundary.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely import Polygon

from .eave_bearings import TRACK, align, bearing, radiometry, residual
from .roof_corner_anchors import spans
from .run_offsets import image_data


def norm(x):
    return np.sqrt(np.sum(x * x, axis=-1))


def raster(p, shape):
    a = np.zeros(shape, np.uint8)
    return cv2.fillPoly(
        a, [np.rint(np.asarray(r.coords)).astype("i") for r in [p.exterior, *p.interiors]], 1
    ).astype(bool)


def sample(a, x):
    h, w = a.shape[:2]
    idx = np.rint(x).astype("i")
    return a[idx[..., 1].clip(0, h - 1), idx[..., 0].clip(0, w - 1)]


def strongest(sc, p):
    """Match roof instances, retaining competing masks and the independent cover cue."""
    shape = sc.im.shape[:2]
    m = raster(p, shape)
    raw = sc.cache

    def confidence(j, min_score):
        a = raw["p" + str(j)]
        b = raw["s" + str(j)]
        good = b > min_score
        if not good.any():
            return np.zeros(shape, "f")
        return np.max(a[good] * b[good, None, None], axis=0) / 255.0

    z = raw["p0"]
    patio = confidence(1, 0.22)
    tree = confidence(2, 0.42)
    roof = np.zeros(shape, "f")
    other = roof.copy()
    idx = -1
    purity = 0.0
    if len(z):
        binary = z > 127
        inter = binary[:, m].sum(1)
        areas = binary.sum((1, 2))
        iou = inter / np.maximum(1, areas + m.sum() - inter)
        idx = int(np.argmax(iou * (0.8 + 0.2 * raw["s0"])))
        purity = float(iou[idx])
        for j, a in enumerate(z):
            if raw["s0"][j] < 0.28:
                continue
            if (j == idx and purity > 0.105) or (
                inter[j] > 0.61 * areas[j] and areas[j] > 0.035 * m.sum()
            ):
                np.maximum(roof, a.astype("f") / 255, out=roof)
            elif iou[j] < 0.16:
                np.maximum(other, a.astype("f") / 255, out=other)
    return np.stack([roof, patio, other, tree], -1), purity


@dataclass
class View:
    raw: np.ndarray
    shift: np.ndarray
    spread: float
    angle: float
    direction: float
    agreement: float
    purity: float
    detail: dict


def register(sc, p, g):
    masks, purity = strongest(sc, p)
    # Soft edges from the image gradient and support across a narrow lip.
    lab = image_data(sc.im)
    lum = lab[:, :, 0]
    grad = np.stack([cv2.Sobel(lum, cv2.CV_32F, i, 1 - i, ksize=3) for i in [1, 0]], -1)
    grad = grad / np.maximum(80.0, norm(grad)[..., None])
    data = np.dstack([masks, lab[:, :, :3], grad])
    v, t, n, d = spans(p)
    angle, _ = bearing(t, d)
    theta, agreement = radiometry(lab, v, g, angle)
    pts = v[:, None] + (t * d[:, None])[:, None] * np.linspace(0.05, 0.95, 15)[None, :, None]
    center = pts[:, None] + n[:, None, None] * TRACK[None, :, None, None] / g
    band = n[:, None, None] * 0.33 / g
    inner = sample(data, center - band)
    outer = sample(data, center + band)
    here = sample(data, center)
    contrast = (norm(inner[..., 4:7] - outer[..., 4:7]) / 30).clip(0, 1)
    edge = abs((here[..., 7:9] * n[:, None, None]).sum(-1))
    score = (
        (0.52 * (inner[..., 0] - outer[..., 0]) + 0.30 * contrast + 0.18 * edge)
        * (1 - 0.62 * here[..., 3])
    ).mean(2)
    votes, benefit = align(score, n, d * g)
    shift = votes[0]
    spread = norm(votes[1:] - shift)
    return View(
        data,
        shift,
        float(np.mean(spread)),
        angle,
        theta,
        agreement,
        purity,
        dict(
            shiftM=shift.round(4).tolist(),
            withoutSideM=votes[1:].round(4).tolist(),
            stabilityM=round(float(np.mean(spread)), 4),
            peakM=round(float(spread.max()), 4),
            benefit=round(float(benefit[0]), 4),
            photoDeg=round(float(np.rad2deg(theta)), 3),
            mapDeg=round(float(np.rad2deg(angle)), 3),
            support=round(purity, 4),
        ),
    )


def describe(p, options, g, view, layers):
    """Batch edge and corner evidence. Shared runs have the same value for every drawing."""
    shapes = [p, *options]
    runs = [spans(q) for q in shapes]
    v, t, n, d = [np.concatenate(chunks) for chunks in zip(*runs, strict=True)]
    group = np.repeat(np.arange(len(shapes)), [len(z[0]) for z in runs])

    def pool(values, w=d):
        return np.bincount(group, values * w) / np.maximum(1e-6, np.bincount(group, w))

    def minimum(values):
        y = np.full(len(shapes), np.inf)
        np.minimum.at(y, group, values)
        return y

    # Differentiate a fragmentary tree edge from an intentional setback.
    prev = np.concatenate([np.roll(z[1], 1, 0) for z in runs])
    bend = (t * prev).sum(1)
    turn = prev[:, 0] * t[:, 1] - prev[:, 1] * t[:, 0]
    a = np.arctan2(t[:, 1], t[:, 0])
    unit = np.ones(len(t))
    areas = np.array([q.area for q in shapes]) * g * g
    count = np.bincount(group)
    stats = dict(
        area=areas,
        complex=count,
        rough=pool(abs(bend), unit),
        jagged=pool((abs(bend) > 0.25) & (abs(bend) < 0.98), unit),
        returns=pool(turn < -0.9, unit),
        tiny=pool(d * g < 0.64, unit),
        length=np.bincount(group, d * g),
        axis=pool(abs(residual(a - view.direction))),
        regular=pool(abs(residual(a - view.angle))),
        short=-minimum(-d * g) / np.maximum(1, np.bincount(group, d * g)),
        box=areas / (np.bincount(group, d * g) ** 2 + 0.001),
        bend=minimum(turn),
    )
    centers = v[:, None] + (t * d[:, None])[:, None] * np.linspace(0.045, 0.955, 13)[None, :, None]
    band = n[:, None] * 0.37 / g
    for key, shift in [("raw", np.zeros(2)), ("fit", view.shift)]:
        c = centers + shift / g
        one = sample(view.raw, c - band)
        two = sample(view.raw, c + band)
        here = sample(view.raw, c)
        gradient = abs((here[..., 7:9] * n[:, None]).sum(-1))
        contrast = (norm(one[..., 4:7] - two[..., 4:7]) / 32).clip(0, 1)
        sam = one[..., 0] - two[..., 0]
        merit = (0.5 * sam + 0.3 * contrast + 0.2 * gradient) * (1 - 0.64 * here[..., 3])
        stats[key + "support"] = pool(merit.mean(1))
        stats[key + "end"] = pool(np.minimum(merit[:, :4].mean(1), merit[:, -4:].mean(1)))
        stats[key + "inside"] = pool(one[..., 0].mean(1))
        stats[key + "outside"] = pool(two[..., 0].mean(1))
        stats[key + "worst"] = minimum(merit.mean(1))
        stats[key + "colour"] = pool(contrast.mean(1))
        stats[key + "cover"] = pool((one[..., 1] - two[..., 1]).mean(1))
        stats[key + "tree"] = pool(here[..., 3].mean(1))
        stats[key + "other"] = pool(one[..., 2].mean(1))
    for key, fields in layers.items():
        a = sample(fields, c - band * 1.6)
        b = sample(fields, c + band * 1.6)
        for j in [0, 1, 2]:
            sign = -1 if j == 0 else 1
            z = (a[..., j] - b[..., j]) * sign
            stats[key + str(j) + "joint"] = pool(z.mean(1))
            stats[key + str(j) + "leftRight"] = pool(
                np.minimum(z[:, :4].mean(1), z[:, -4:].mean(1))
            )
            stats[key + str(j) + "inside"] = pool(a[..., j].mean(1))
    out = {k: np.repeat(x[0], len(options)) for k, x in stats.items()}
    for k, x in stats.items():
        out[k + "Delta"] = x[1:] - x[0]
    for k, x in dict(
        offset=norm(view.shift),
        stability=view.spread,
        agreement=view.agreement,
        purity=view.purity,
        tilt=abs(residual(view.direction - view.angle)),
    ).items():
        out[k] = np.full(len(options), x)
    out["gap"] = np.array([q.hausdorff_distance(p) * g for q in options])
    out["relative"] = out["areaDelta"] / max(0.1, areas[0])
    out["delta"] = np.array([(p ^ q).area * g * g for q in options])
    out["mix"] = abs(out["areaDelta"]) / np.maximum(0.001, out["delta"])
    return out


def proposed(p, g, view):
    """Same proposal families for training. No target coordinates in these functions."""
    from .eave_bearings import box
    from .eave_continuation import free_ends, profiles

    v = spans(p)[0]
    if len(v) > 4 and p.area / p.minimum_rotated_rectangle.area > 0.57:
        theta = np.asarray(p.minimum_rotated_rectangle.exterior.coords)
        for angle in (np.arctan2(*(theta[1] - theta[0])[::-1]), view.angle, view.direction):
            for trim in (False, True):
                yield "frame", Polygon(box(v, angle, g, trim))
    if len(v) > 6:
        for q, _ in profiles(p, g):
            yield "side", q
    if len(v) <= 12:
        for q in free_ends(p, g, view.direction):
            yield "free", q
