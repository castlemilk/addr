"""One-sided roof evidence, in metres. Photo layers are features, never labels."""

from dataclasses import dataclass

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon

from . import roof_junction_geometry as geo
from .intersecting_pitch_evidence import cross, units

norm = np.linalg.norm


@dataclass
class Projection:
    edge: int
    front: np.ndarray
    inward: np.ndarray
    lateral: np.ndarray
    width: float
    inset: float
    count: int
    depth: float
    left: bool
    right: bool


def wings(ctx):
    """The two outer corners give the centreline. Require at least one
    measurable setback. This also admits gables flush with one wall."""
    r = ctx.ring
    n = len(r)
    if n < 6 or n > 32 or any(Polygon(h).area > 0.025 for h in ctx.shape.interiors):
        return []
    t = units(ctx.sides)
    turn = cross(np.roll(t, 1, axis=0), t)
    result = []
    for k in range(n):
        j = (k + 1) % n
        width = norm(ctx.sides[k])
        if not 2.7 <= width <= 15 or min(turn[k], turn[j]) < 0.992:
            continue
        reflex = np.array([turn[k - 1], turn[(j + 1) % n]]) < -0.965
        if not reflex.any():
            continue
        axis = t[k]
        inward = axis[::-1] * [-1, 1]
        start = r[k] + axis * width / 2
        side = np.array([r[k - 1] - r[k], ctx.sides[j]]) @ inward
        step = float(np.mean(side[reflex]))
        if (
            step < 0.20
            or step > 1.6 * width
            or min(side) < step - 0.32
            or abs(side[reflex] - step).max() > 0.32
        ):
            continue
        ray = np.array([[start + 0.02 * inward, start + inward]])
        reach = float(geo.image.to_edge(ctx, ray)[0] + 0.02)
        if not 2 < reach - step < 32:
            continue
        result.append(
            Projection(
                k,
                start,
                inward,
                axis,
                width,
                step,
                int(sum(reflex)),
                reach,
                bool(reflex[0]),
                bool(reflex[1]),
            )
        )
    return result


def peaks(ctx, wing):
    """Vote at the far end of a cap, across a through ridge or at the
    intersection of one photographed diagonal with the gable axis."""
    q = ctx.segments - wing.front
    x = q @ wing.inward
    y = q @ wing.lateral
    s = norm(q[:, 1] - q[:, 0], axis=1)
    tilt = abs(units(q[:, 1] - q[:, 0]) @ wing.inward)
    w = 0.5 * wing.width
    d = wing.inset
    # Ignore peripheral texture when the only signal is at a fascia.
    central = (abs(y).mean(1) < 0.40) & (tilt > 0.985) & (x.min(1) < d + 1.2) & (x.max(1) > d + 0.5)
    along = np.flatnonzero(central)
    across = (tilt < 0.10) & (abs(y.mean(1)) < w + 1) & (s >= 1.6)
    # Ridge intercepts and two-sided seam intersections.
    den = y[:, 1] - y[:, 0]
    safe = np.where(abs(den) > 0.01, den, 1)
    intercept = x[:, 0] - y[:, 0] * (x[:, 1] - x[:, 0]) / safe
    diagonal = (
        (tilt > 0.41)
        & (tilt < 0.89)
        & (x.max(1) > d + 0.2)
        & (abs(y).min(1) < 1.4)
        & (x.mean(1) < intercept)
        & (abs(y).max(1) < w + 0.95)
    )
    optical = np.flatnonzero(diagonal)
    # Retain a geometric fallback even if a shadow cuts the ridge.
    vote = np.r_[
        x[along, :].max(1)[:2],
        intercept[optical][:4],
        intercept[across][:3],
        d + w,
        (wing.depth + d) / 2,
        d + 0.75 * w,
        d + 1.25 * w,
    ]
    use = []
    for a in vote:
        if d + 0.7 < a < min(wing.depth - 0.55, d + 2.8 * w + 2) and all(
            abs(a - b) > 0.19 for b in use
        ):
            use.append(a)
    return np.asarray(use[:9])


def propose(ctx, wing):
    distances = peaks(ctx, wing)
    w = wing.width * 0.5
    d = wing.inset
    opts = []
    for x in distances:
        # Valley may run through to the inside eave, end at a raised
        # side wall, or meet a recessed corner on the main slope.
        opts.append((x, d, w))
        opts.append((x, d, w - min(0.42, w * 0.16)))
        for ratio in (0.64, 0.78, 0.90, 1.0, 1.16, 1.36):
            if x - w * ratio > d + 0.48:
                opts.append((x, x - w * ratio, w))
    if not opts:
        return
    a = np.array(opts)
    x, h, width = a.T
    valid = (x - h > 0.46 * width) & (x - h < 1.9 * width)
    if not valid.any():
        return
    x, h, width = a[valid].T
    origin = wing.front + x[:, None] * wing.inward
    base = wing.front + h[:, None] * wing.inward
    left = base - width[:, None] * wing.lateral
    right = base + width[:, None] * wing.lateral
    geometry = np.stack([origin, left, right], 1)
    paths = shapely.linestrings(geometry[:, [1, 0, 2]])
    ok = shapely.covers(ctx.shape.buffer(0.012), paths)
    if ok.any():
        return geometry[ok]


def layers(ctx):
    """OCR-style local background division in the log domain. Keep original
    lightness and colour separate from the locally normalised stroke map."""
    gray = ctx.detail[:, :, 0].astype(np.float32)
    value = np.log(gray + 12)
    low = cv2.GaussianBlur(value, (0, 0), max(1.5, 0.70 / ctx.g))
    high = value - low
    std = np.sqrt(cv2.GaussianBlur(high * high, (0, 0), max(1.5, 0.50 / ctx.g)) + 0.0025)
    ink = np.clip(high / std, -2.5, 2.5)
    near = cv2.GaussianBlur(value, (0, 0), max(0.7, 0.19 / ctx.g))
    stroke = np.clip((value - near) / std, -1.6, 1.6)
    return np.stack([ink, stroke, gray], axis=2).astype("f4")


def sample(ctx, layer, start, stop):
    """Deskew only the strip along the proposed line. Close interruptions
    along its direction, never between neighbouring parallel lines."""
    direction = units(stop - start)
    normal = direction[:, ::-1] * [-1, 1]
    t = np.linspace(0.06, 0.94, 25)
    loc = start[:, None] + (stop - start)[:, None] * t[None, :, None]
    width = np.array([-0.53, -0.26, -0.12, 0, 0.12, 0.26, 0.53])
    grid = loc[:, :, None] + normal[:, None, None] * width[None, None, :, None]
    xy = grid / ctx.g + ctx.offset
    raw = geo.image.edge.read_at(layer, xy)
    profile = raw.transpose(2, 0, 1, 3)
    bg, stroke, light = (profile[:, :, :, i] for i in range(3))
    edge = bg[-2] - bg[1]
    fine = bg[-3] - bg[2]
    high = stroke[3] - (stroke[1] + stroke[-2]) / 2
    grad = np.diff(bg[1:-1], axis=0)
    strongest = abs(grad).max(0)
    # Three adjacent samples can cover a small glare spot. Include the
    # unclosed profile and the change to distinguish an unsupported gap.
    binary = ((abs(edge) > 0.64) | (abs(high) > 0.44)).astype("uint8")
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((1, 3), "uint8"))
    vote = (abs(grad[1:3]).max(0) + 0.03) / (strongest + 0.03)
    attended = []
    for s in (edge, fine, high):
        attended.extend([abs(s.mean(1)), abs(s).mean(1), abs(s.mean(1)) / (0.10 + abs(s).mean(1))])
    attended.extend(
        [
            binary.mean(1),
            closed.mean(1),
            closed[:, :8].mean(1),
            closed[:, -8:].mean(1),
            vote.mean(1),
            strongest.mean(1),
            (light[3] < 55).mean(1),
            np.std(light[3], axis=1),
        ]
    )
    return np.column_stack(attended)


def descriptors(ctx, wing, options, layer):
    o, left_tip, r = options.transpose(1, 0, 2)
    stem = wing.front
    x = (o - stem) @ wing.inward
    h = ((left_tip + r) * 0.5 - stem) @ wing.inward
    w = norm(r - left_tip, axis=1) * 0.5
    flank = min(wing.width * 0.52, 3.8)
    start = np.repeat(o, 7, axis=0)
    end = np.stack(
        [
            left_tip,
            r,
            np.tile(stem, (len(o), 1)),
            o + wing.lateral * flank,
            o - wing.lateral * flank,
            2 * o - left_tip,
            2 * o - r,
        ],
        axis=1,
    ).reshape(-1, 2)
    # Four rays on the proposed side, and evidence against an extension
    # on the reverse side. Both versions see the identical candidate list.
    base = np.column_stack([geo.support(ctx, start, end)[:, :4], geo.strips(ctx, start, end)])
    extra = sample(ctx, layer, start, end)

    def packed(data):
        left, right, cap, a, b, opp1, opp2 = data.reshape(len(o), 7, -1).transpose(1, 0, 2)
        fea = np.concatenate(
            [
                np.minimum(left, right),
                np.maximum(left, right),
                cap,
                np.minimum(a, b),
                np.maximum(a, b),
                np.maximum(opp1, opp2),
            ],
            axis=1,
        )
        return fea

    info = np.column_stack(
        [
            x,
            h,
            w,
            (x - h) / w,
            x / wing.depth,
            x - wing.inset,
            wing.width * 0.5 - w,
            h - wing.inset,
            np.tile(
                [wing.width, wing.depth, wing.inset, wing.count, len(ctx.ring), int(ctx.mixed)],
                (len(o), 1),
            ),
        ]
    )
    regular = np.column_stack([info, packed(base)])
    return regular.astype("f4"), packed(extra).astype("f4")


def bank(ctx):
    if ctx is None:
        return
    entries = []
    layer = None
    for wing in wings(ctx):
        options = propose(ctx, wing)
        if options is None:
            continue
        if layer is None:
            layer = layers(ctx)
        x, y = descriptors(ctx, wing, options, layer)
        entries.append((wing, options, x, y))
    if entries:
        return entries
