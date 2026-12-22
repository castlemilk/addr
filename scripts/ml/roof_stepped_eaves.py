"""Recover an outward step without moving the other eaves. Original pixel centres, y down."""

import cv2
import numpy as np
from scipy.special import expit
from shapely import Polygon, union_all

from .roof_eave_continuation import continuation
from .roof_eave_routing import valid_photo
from .roof_interior_valleys import logits
from .roof_level_support import mag, sample
from .roof_missing_wings import unit


def rectangles(base, u, v, starts, ends, depths):
    left = base + np.asarray(starts)[..., None] * u
    right = base + np.asarray(ends)[..., None] * u
    h = np.asarray(depths)[..., None] * v
    return np.stack([left, left + h, right + h, right], axis=-2)


def describe(rgb, g, rects):
    """Photometric evidence only. No dimensions, crop location, survey or IDs.

    Vertex order starts on the old eave, goes outward and back at the other
    end. Compare the two returns without favouring either side of a roof.
    """
    corners = np.asarray(rects)
    x = corners[:, 3] - corners[:, 0]
    y = corners[:, 1] - corners[:, 0]
    width = mag(x)
    depth = mag(y)
    u = unit(x)
    v = unit(y)

    def grid(xs, ys):
        return sample(
            rgb,
            corners[:, 0, None, None]
            + xs[:, None, :, None] * u[:, None, None]
            + ys[:, :, None, None] * v[:, None, None],
        )

    along = width[:, None] * np.linspace(0.08, 0.92, 13)
    outward = depth[:, None] * np.linspace(0.06, 0.94, 15)
    steps = np.array([0.12, 0.25, 0.48, 0.84, 1.25]) / g
    offset = np.r_[-steps[::-1], 0, steps]
    across = grid(
        along,
        np.concatenate([np.broadcast_to(offset, (len(x), 11)), depth[:, None] + offset], axis=1),
    )
    sides = grid(
        np.concatenate([np.broadcast_to(offset, (len(x), 11)), width[:, None] + offset], axis=1),
        outward,
    )
    interior = grid(along, outward)

    def edge(z):
        # Each transverse probe includes both sides of the proposed line.
        inner, outer = z[:, :, 6:], z[:, :, :5][:, :, ::-1]
        jump = mag(inner - outer)
        delta = inner - outer
        light = z.mean(3)
        dark = np.maximum(np.minimum(light[:, :, 2], light[:, :, 8]) - light[:, :, 4:7].min(2), 0)
        bright = np.maximum(
            light[:, :, 4:7].max(2) - np.maximum(light[:, :, 2], light[:, :, 8]), 0
        )
        col = z - z.mean(-1, keepdims=True)
        chroma = mag(col[:, :, 7:10].mean(2) - col[:, :, 1:4].mean(2))
        grad = mag(z[:, :, 2:] - z[:, :, :-2])
        p = grad.mean(1)
        return np.column_stack(
            [
                jump.mean(1),
                mag(delta.mean(1)),
                jump[:, :, 1:4].mean(2).std(1),
                (jump[:, :, 2] > 0.14).mean(1),
                chroma.mean(1),
                (chroma > 0.035).mean(1),
                dark.mean(1),
                dark.max(1),
                bright.mean(1),
                p[:, 4],
                p[:, 3:6].max(1),
                p.max(1) - p[:, 4],
                grad.max(2).mean(1),
                (grad[:, :, 2:7].max(2) > 0.16).mean(1),
            ]
        )

    old = edge(across[:, :11].transpose(0, 2, 1, 3))
    end = edge(across[:, 11:].transpose(0, 2, 1, 3))
    left = edge(sides[:, :, :11])
    right = edge(sides[:, :, 11:][:, :, ::-1])

    def texture(z):
        light = z.mean(-1)
        colour = z - light[..., None]
        mean = z.mean((1, 2))
        base = light.mean(2)
        spread = mag(z - mean[:, None, None])
        return np.column_stack(
            [
                mean,
                colour.std((1, 2)),
                light.std((1, 2)),
                spread.mean((1, 2)),
                (z[:, :, :, 1] - np.maximum(z[:, :, :, 0], z[:, :, :, 2]) > 0.018).mean((1, 2)),
                (light < 0.14).mean((1, 2)),
                np.abs(np.diff(base, axis=1)).max(1),
                np.abs(np.diff(light, axis=2)).mean((1, 2)),
            ]
        )

    roof = across[:, :5]
    # A coherent gap across the join is different from a stain or a skylight.
    mean = roof.mean((1, 2))
    change = mag(interior - mean[:, None, None])
    rgbdiff = interior - mean[:, None, None]
    tint = mag(rgbdiff - rgbdiff.mean(-1, keepdims=True))
    tr = texture(roof)
    ti = texture(interior)
    a = interior.mean(2)
    grad = mag(np.diff(interior, axis=1))
    return np.column_stack(
        [
            old,
            end,
            np.minimum(left, right),
            np.maximum(left, right),
            ti,
            tr,
            abs(tr - ti),
            change.mean((1, 2)),
            change.mean(2).max(1),
            tint.mean((1, 2)),
            tint.mean(2).max(1),
            mag(np.diff(a, axis=1)).max(1),
            grad.mean(2).max(1),
            (grad > 0.12).mean(2).max(1),
            mag(a[:, 0] - a[:, -1]),
            (tint < 0.05).mean((1, 2)),
        ]
    ).astype("f4")


def options(a, b, rgb, g):
    """Search one eave for two returns, allowing both inside the old span."""
    u = unit(b - a)
    v = u[::-1] * [1, -1]
    span = float(mag(b - a))
    if not 3.5 <= span * g <= 36:
        return
    n = round(span)
    m = round(6.4 / g)
    xy = (
        a
        + np.linspace(-2 * span / n, span + 2 * span / n, n + 5)[:, None] * u
        + np.arange(-2, m + 3)[:, None, None] * v
    )
    # The search window can run past the crop. Never admit an option
    # whose transverse probes extend beyond the actual photograph.
    im = cv2.remap(
        rgb, xy.astype("f4"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype("f4")
    tint = im - im.mean(-1, keepdims=True)

    def strength(x, c):
        return 0.58 * np.minimum(1, mag(x) / 69) + 0.42 * np.minimum(1, mag(c) / 15)

    gx = strength(im[2:-2, 4:] - im[2:-2, :-4], tint[2:-2, 4:] - tint[2:-2, :-4])
    gy = strength(im[4:, 2:-2] - im[:-4, 2:-2], tint[4:, 2:-2] - tint[:-4, 2:-2])
    d = np.arange(1, m + 2)[:, None]
    rails = gx.cumsum(0) / d
    # Select independent peaks. A strong gutter can span several pixels.
    peaks = rails >= cv2.dilate(rails, np.ones((1, 9), "u1")) - 1e-6
    keep = min(9, n + 1)
    ix = np.argpartition(np.where(peaks, rails, 0), -keep, axis=1)[:, -keep:]
    ix = np.column_stack((ix, np.zeros(m + 1, int), np.full(m + 1, n, int)))
    lo, hi = np.triu_indices(ix.shape[1], 1)
    lft = np.minimum(ix[:, lo], ix[:, hi])
    rgt = np.maximum(ix[:, lo], ix[:, hi])
    lft[lft * g < 0.6] = 0
    rgt[(n - rgt) * g < 0.6] = n
    size = (rgt - lft) * g
    depth = (d - 1) * g
    pref = np.cumsum(gy, axis=1)

    def average(row):
        return (pref[row, rgt] - pref[row, lft]) / np.maximum(1, rgt - lft)

    outer = average(d - 1)
    seam = average(0)
    left, right = rails[d - 1, lft], rails[d - 1, rgt]
    support = np.minimum(left, right)
    # Require a contiguous return on both sides. Do not select a bright
    # interior stripe simply because the other edge meets the existing wall.
    quality = outer + 0.65 * support + 0.18 * (left + right) - 0.75 * seam
    valid = (
        (size >= 2.15)
        & (size <= 16)
        & (depth >= 0.8)
        & (size * depth >= 4)
        & (size * depth <= 85)
        & (outer > 0.16)
        & (support > 0.13)
        & (quality > 0.26)
    )
    if not valid.any():
        return
    ranks = np.where(valid, quality, -1)
    # Within a partly obscured return the roof colour is often more stable
    # than brightness. Compare the variance inside the bay with that of a
    # line extended through both shoulders. Exclude the gutter at each end.
    light = im[2:-2, 2:-2].mean(-1, keepdims=True)
    signature = np.concatenate((tint[2:-2, 2:-2], light * 0.22), axis=2)

    def integral(t):
        return t.cumsum(0).cumsum(1)

    inset = np.minimum(3, np.maximum(0, (rgt - lft - 2) // 3))

    def avg(t):
        prefix = integral(t)
        return (prefix[d - 1, rgt - inset] - prefix[d - 1, lft + inset]) / np.maximum(
            1, (rgt - lft - 2 * inset) * d
        )

    variance = avg((signature**2).sum(2))
    for j in range(4):
        variance -= avg(signature[:, :, j]) ** 2
    coherence = np.exp(-np.sqrt(np.maximum(variance, 0)) / 10)
    chromatic = np.where(
        valid & (lft * g > 0.75) & ((n - rgt) * g > 0.75) & (size > 3) & (depth > 1.35),
        0.35 * outer
        + 0.50 * support
        + 1.65 * coherence
        + 0.11 * np.log(size * depth + 1)
        - 0.5 * seam,
        -1,
    )
    # Keep a second family of proposals anchored by persistent colour
    # transitions on both returns. Partial shade can obscure the far end.
    chosen = []
    for rank in (
        chromatic,
        ranks,
        np.where(valid, quality + 1.4 * support + 0.13 * np.log(size * depth + 1), -1),
    ):
        count = min(130, int(valid.sum()))
        best = np.argpartition(rank.ravel(), -count)[-count:]
        taken = 0
        for idx in best[np.argsort(-rank.ravel()[best], kind="stable")]:
            if rank.flat[idx] < 0:
                break
            j = idx // ranks.shape[1]
            x, y = int(lft.flat[idx]), int(rgt.flat[idx])
            if any((abs(x - x0) + abs(y - y0) + abs(j - d0)) * g < 1.0 for x0, y0, d0 in chosen):
                continue
            rect = rectangles(a, u, v, x * span / n, y * span / n, j)
            if np.any(rect < 1.3 / g) or np.any(rect >= np.array(rgb.shape[1::-1]) - 1.3 / g):
                continue
            chosen.append((x, y, j))
            yield (
                rect,
                float(quality.flat[idx]),
                float(support.flat[idx]),
                float(outer.flat[idx]),
                float(seam.flat[idx]),
            )
            taken += 1
            if taken >= 5:
                break


def flare(p, rgb, g):
    """Stop a colour continuation where a diagonal widens into a different bay.
    Project the first supported far corner to the old eave axis. Keep the
    other roof level and the wedge excluded. Never use the end of the crop.
    """
    for item in continuation(p, rgb, g):
        if item["endsAtWindow"] or min(item["sideFractions"]) < 0.6:
            continue
        rect = np.array(item["strip"][:-1])[[0, 3, 2, 1]]
        u = unit(rect[3] - rect[0])
        v = unit(rect[1] - rect[0])
        length = mag(rect[1] - rect[0]) * g
        if length < 4:
            continue
        lines = cv2.createLineSegmentDetector().detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))[0]
        if lines is None:
            continue
        candidates = []
        for corner, sign in [(rect[0], -1), (rect[3], 1)]:
            points = (lines.reshape(-1, 2, 2) - corner) @ np.stack([v, sign * u]).T * g
            points = points[np.arange(len(points))[:, None], points[:, :, 0].argsort(1)]
            (x0, y0), (x1, y1) = points.transpose(1, 2, 0)
            slope = (y1 - y0) / np.maximum(0.01, x1 - x0)
            ok = (
                (abs(x0) < 1.5)
                & (abs(y0) < 1.6)
                & (x1 - x0 > 2.5)
                & (x1 > 2)
                & (x1 < length - 0.6)
                & (slope > 0.3)
                & (slope < 1.8)
                & (y1 > 1.5)
            )
            if not ok.any() or np.ptp(slope[ok]) > 0.22:
                continue
            # Trace the supported diagonal through split line detections.
            # Stop as soon as a run of pixels stops supporting that direction.
            m = np.median(slope[ok])
            intercept = np.median(y0[ok] - m * x0[ok])
            start = max(x1[ok])
            steps = np.arange(start, length, 0.1)
            points = (
                corner + (steps[:, None] * v + (m * steps + intercept)[:, None] * sign * u) / g
            )
            transverse = unit(sign * u - m * v)
            probe = points[:, None] + np.linspace(-0.65, 0.65, 15)[:, None] * transverse / g
            if (probe < 0).any() or (probe >= np.array(rgb.shape[1::-1]) - 1).any():
                continue
            raw = sample(rgb, probe)
            grad = mag(raw[:, 3:] - raw[:, :-3]).max(1)
            if len(grad) < 6:
                continue
            gaps = np.flatnonzero(
                np.convolve((grad < 0.22).astype(int), np.ones(6), "valid") >= 5
            )
            if len(gaps):
                candidates.append(float(steps[gaps[0]]))
        if not candidates or np.ptp(candidates) > 1.5:
            continue
        depth = min(candidates)
        if depth * mag(rect[3] - rect[0]) * g > 95:
            continue
        rect[1:3] = rect[[0, 3]] + depth / g * v
        yield item["edge"], rect


def inputs(p, rgb, g, near):
    if (
        not valid_photo(rgb, g)
        or near is None
        or not isinstance(p, Polygon)
        or not p.is_valid
        or p.is_empty
        or p.interiors
    ):
        return []
    if any(
        x.geom_type not in ("Polygon", "MultiPolygon") or x.is_empty or not x.is_valid
        for x in near
    ):
        return []
    if len(p.exterior.coords) < 5 or len(p.exterior.coords) > 45:
        return []
    xy = np.array(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        xy = xy[::-1]
    if xy.min() < 1 or (xy >= np.array(rgb.shape[1::-1]) - 1).any():
        return []
    blocked = union_all(near) if near else None
    items = []

    def add(i, rect, quality, side, outer, seam, mode):
        area = mag(rect[0] - rect[1]) * mag(rect[0] - rect[3])
        if area > 0.43 * p.area:
            return
        if np.any(rect < 1.3 / g) or np.any(rect >= np.array(rgb.shape[1::-1]) - 1.3 / g):
            return
        pts = np.roll(xy, -i, axis=0)
        start = mag(rect[0] - pts[0]) < 1e-5
        end = mag(rect[3] - pts[1]) < 1e-5
        if start:
            rect[0] = pts[0]
        if end:
            rect[3] = pts[1]
        ring = Polygon([*([pts[0]] if not start else []), *rect, *pts[2 if end else 1 :]])
        if not ring.is_valid or abs(ring.area - p.area - area) > 0.01:
            return
        if blocked is not None:
            patch = Polygon(rect)
            if (
                patch.intersection(blocked).area * g * g > 0.01
                or patch.distance(blocked) * g < 0.25
            ):
                return
        items.append(
            dict(
                rect=rect,
                ring=ring,
                index=int(i),
                mode=mode,
                quality=quality,
                side=side,
                outer=outer,
                seam=seam,
                area=area * g * g,
                full=bool(start and end),
            )
        )

    for i, a in enumerate(xy):
        for v in options(a, xy[(i + 1) % len(xy)], rgb, g):
            add(i, *v, "return")
    for i, rect in flare(Polygon(xy), rgb, g):
        add(i, rect, 0.0, 0.0, 0.0, 0.0, "flare")
    return items


def material(rgb, g, rects):
    # Compare a background annulus along both flanks against the proposed
    # roof. A change in hue on both returns can persist in deep shadow.
    a = np.asarray(rects)
    q = a[:, 0]
    du = a[:, 3] - q
    dv = a[:, 1] - q
    width = mag(du) * g
    depth = mag(dv) * g
    v = unit(dv)
    u = unit(du)
    x = np.linspace(0.05, 0.95, 17)
    pos = q[:, None] + du[:, None] * x[:, None]
    front = sample(rgb, pos[:, None] + dv[:, None, None] * x[:, None, None])
    sides = sample(
        rgb,
        q[:, None, None]
        + dv[:, None, None] * x[:, None, None]
        + np.stack([-u * 0.6 / g, du + u * 0.6 / g], axis=1)[:, None],
    )
    join = sample(
        rgb,
        pos[:, None]
        + v[:, None, None]
        * (np.array([-0.9, -0.55, -0.3, -0.1, 0.12, 0.25, 0.4, 0.65]) / g)[:, None, None],
    )

    def tint(z):
        return z - z.mean(-1, keepdims=True)

    mid = tint(front)
    ref = np.median(mid.reshape(len(mid), -1, 3), axis=1)
    contrast = mag(tint(sides) - ref[:, None, None])
    residual = mag(mid - ref[:, None, None])
    grey = front.mean(-1)
    seam = join.mean(-1)
    section = grey.mean(2)
    centre = front.mean((1, 2))
    change = mag(join[:, :, :] - centre[:, None, None])
    valley = np.minimum(seam[:, :2].mean(1), seam[:, -2:].mean(1)) - seam[:, 2:6].min(1)
    spread = np.percentile(residual, 75, axis=(1, 2))
    stable = (residual < 0.045).mean((1, 2))
    margin = np.median(contrast, axis=1).min(1)
    through = (mag(tint(join[:, 0]) - ref[:, None]) < 0.045).mean(1)
    advance = (front[:, :, :, 1] - np.maximum(front[:, :, :, 0], front[:, :, :, 2]) > 0.016).mean(
        (1, 2)
    )
    return np.column_stack(
        [
            width,
            depth,
            margin,
            spread,
            stable,
            through,
            advance,
            mag(ref),
            margin / np.maximum(0.012, spread),
            np.percentile(contrast, 25, axis=1).min(1),
            np.mean(contrast > 0.05, axis=1).min(1),
            grey.std((1, 2)),
            np.ptp(section, axis=1),
            change.mean(2).max(1),
            np.min(section, axis=1),
            np.mean(valley > 0.10, axis=1),
            np.median(valley, axis=1),
            np.abs(np.diff(section, axis=1)).max(1),
            np.mean(residual > 0.06, axis=2).max(1),
        ]
    )


def details(p, rgb, g, near, heads):
    items = inputs(p, rgb, g, near)
    if not items:
        return [], None
    rects = [a["rect"] for a in items]
    features = describe(rgb, g, rects)
    inside, stop = (expit(logits(features, w)) for w in heads)
    extra = material(rgb, g, rects)
    meta = []
    for a, i, s, e in zip(items, inside, stop, extra, strict=True):
        a["inside"] = float(i)
        a["stop"] = float(s)
        xy = np.array(p.exterior.coords[:-1])
        shoulders = mag(a["rect"][[0, 3], None] - xy).min(1) * g
        meta.append(
            [
                i,
                s,
                a["side"],
                a["outer"],
                a["seam"],
                a["quality"],
                a["area"],
                a["full"],
                shoulders.min(),
                shoulders.max(),
                a["mode"] == "flare",
                *e,
            ]
        )
    return items, np.column_stack([np.array(meta), features]).astype("f4")


def scores(x, rank):
    """The three paths predict the perimeter. Only a wing predicts the same plane.

    Use a strong continuing side for a wing. An inset bay with a rim may be
    a different height. A widening is a lower bound on the footprint length
    and must never be consumed as a confirmed new terminal eave.
    """
    inside, stop, side, outer, seam, quality, _, full, inset, _, widening = x[:, :11].T
    depth, stable, through, green, contrast, gap, rim, jump = x[
        :, [12, 15, 16, 17, 19, 26, 27, 28]
    ].T
    free = (green < 0.05) & (gap < 0.10)
    wing = (
        free
        & (seam < 0.30)
        & (side > 0.50)
        & (outer > 0.50)
        & (depth > 2)
        & (inset < 0.01)
        & (full == 0)
    )
    # A sharp brightness change inside the rectangle can be a footpath
    # or another structure even if both ends have the same tint.
    consistent = free & (through > 0.80) & (stable > 0.90) & (green < 0.025) & (jump <= 0.08)
    bay = consistent & (inset > 0.75) & (contrast >= 3) & (rim < -0.02)
    turn = consistent & (widening > 0)
    body = rank * inside * stop
    return {
        "edges": quality,  # deliberately generous edge-only comparator
        "rank": np.where(rank >= 0.75, rank, -1.0),
        "wing": np.where(wing & (body >= 0.75), body, -1.0),
        "bay": np.where(bay & (inside > 0.65) & (stop > 0.50), inside * stop, -1.0),
        "turn": np.where(turn & (inside > 0.65) & (stop < 0.50), inside, -1.0),
        "shapeOnly": np.where(wing | bay | turn, quality, -1.0),
    }


def decide(x, rank):
    out = {}
    for name, strength in scores(x, rank).items():
        i = int(np.argmax(strength))
        if strength[i] > 0:
            out[name] = i
    # Keep ambiguous explanations out of the footprint.
    chosen = [name for name in ("wing", "bay", "turn") if name in out]
    if len(chosen) == 1:
        out["trial"] = out[chosen[0]]
    return out, chosen


def permit(p, q, g, near):
    """Veto an unsafe winner. Never substitute a second rectangle after veto."""
    if near is None or not isinstance(q, Polygon) or not q.is_valid or q.is_empty or q.interiors:
        return False
    if p.difference(q).area * g * g > 1e-5:
        return False
    delta = q.difference(p)
    if delta.area * g * g < 0.01:
        return False
    return all(
        delta.distance(n) * g >= 0.25 and delta.intersection(n).area * g * g <= 0.01 for n in near
    )


def recover(p, rgb, g, near, heads, selector, protected=False):
    """Opt-in trial. Preserve holes, previous multi-part work and known neighbours."""
    if (
        protected
        or near is None
        or any(
            getattr(n, "geom_type", None) not in ("Polygon", "MultiPolygon")
            or n.is_empty
            or not n.is_valid
            for n in near
        )
    ):
        return "protected", {}, []
    # Screen for neighbours *after* ranking, so the same decision is tested
    # with and without a synthetic blocking neighbour.
    items, x = details(p, rgb, g, [], heads)
    if not items:
        return "no rectangle", {}, []
    rank = expit(logits(x, selector))
    indices, paths = decide(x, rank)
    actions = {
        name: items[i] for name, i in indices.items() if permit(p, items[i]["ring"], g, near)
    }
    if "trial" in actions:
        reason = paths[0]
    elif "trial" in indices:
        reason = "neighbour"
    elif len(paths) > 1:
        reason = "ambiguous"
    else:
        reason = "insufficient evidence"
    return reason, actions, items
