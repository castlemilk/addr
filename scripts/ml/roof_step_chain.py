"""Predict the position of an outer eave across a single side of the roof.

A centred, directed window uses the native aerial and the current outline
only. Image rows run from the outside towards the roof. Coordinates of
neighbouring edges survive in the mask, even if the middle was clipped.
"""

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon

from .roof_association import in_frame
from .roof_canopy import greenery
from .roof_level_support import mag, sample
from .roof_missing_wings import unit

N = 112
M = 16
WIDTH = N - 2 * M
DY = 0.185


def frame(a, g):
    u = unit(a[1] - a[0])
    basis = np.stack([u, u[::-1] * [-1, 1]])
    return (a - a[0]) @ basis.T * g, basis


def pixels(rgb, g, a):
    q, basis = frame(a, g)
    spacing = q[1, 0] / WIDTH
    grid = np.array([spacing, DY])[:, None] * basis / g
    xy = np.column_stack([grid.T, a[0] - np.array([M - 0.5, N / 2 - 0.5]) @ grid])
    chip = cv2.warpAffine(
        rgb,
        xy,
        (N, N),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    mask = np.zeros((N, N), np.uint8)
    vertices = q / [spacing, DY] + [M - 0.5, N / 2 - 0.5]
    cv2.fillPoly(mask, [np.rint(vertices * 16).astype("i4")], 255, shift=4)
    return np.dstack([chip, mask])


def make_net():
    import torch
    from torch import nn

    def conv(c, d, stride=1):
        return nn.Sequential(
            nn.Conv2d(c, d, 3, padding=1, stride=stride, bias=False), nn.BatchNorm2d(d), nn.SiLU()
        )

    def block(c, d, stride=1):
        return nn.Sequential(conv(c, d, stride), conv(d, d))

    class ProfileNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = block(5, 12)
            self.b = block(12, 20, 2)
            self.c = block(20, 32, 2)
            self.d = block(32, 48, 2)
            self.middle = block(48, 64, 2)
            self.e = block(112, 40)
            self.f = block(72, 24)
            self.g = block(44, 16)
            self.output = nn.Sequential(conv(28, 12), nn.Conv2d(12, 1, 1))
            self.register_buffer("row", torch.linspace(-1.0, 1.0, N).reshape(1, 1, N, 1))

        def forward(self, x):
            def join(a, b):
                return torch.cat(
                    [
                        a,
                        nn.functional.interpolate(
                            b, scale_factor=2, mode="bilinear", align_corners=False
                        ),
                    ],
                    1,
                )

            x = torch.cat([(x - 0.45) * 3, self.row.expand(x.size(0), 1, N, N)], 1)
            a = self.a(x)
            b = self.b(a)
            c = self.c(b)
            d = self.d(c)
            e = self.e(join(d, self.middle(d)))
            f = self.f(join(c, e))
            h = self.g(join(b, f))
            return self.output(join(a, h))[:, 0, :, M : N - M]

    return ProfileNet()


def profiles(net, windows, flip=True):
    """Average the two along-edge directions before fitting step positions."""
    import torch

    x = (
        torch.from_numpy(np.stack(windows))
        .permute(0, 3, 1, 2)
        .to(net.row.device, dtype=torch.float32)
        / 255.0
    )
    with torch.inference_mode():
        prob = torch.softmax(net(x), dim=1)
        if flip:
            prob = 0.5 * (prob + net(x.flip(-1)).softmax(1).flip(-1))
        return prob.cpu().numpy()


def summary(prob):
    y = (np.arange(N) + 0.5 - N / 2) * DY
    mu = y @ prob
    sigma = np.sqrt(np.maximum(0.0, (y * y) @ prob - mu * mu))
    return mu, sigma


def join_sides(q, steps):
    """Intersect both new eaves with the original adjacent walls."""
    result = np.array(steps, dtype=float)
    for k, other in [(0, q[-1]), (-1, q[2])]:
        anchor = q[0 if k == 0 else 1]
        diff = other - anchor
        if abs(diff[1]) < 0.3 or abs(diff[0]) > abs(diff[1]) * 0.32:
            return None
        result[k, 0] = anchor[0] + result[k, 1] * diff[0] / diff[1]
    if (np.diff(result[:, 0])[::2] < 0.55).any():
        return None
    return np.vstack([result, q[2:]])


def contact(q, ls, shared):
    """A nearby parcel line can confirm the near edge of an observed seam.

    Both runs must be visible. Never use the mapped division as the predicted
    eave or extend across the second roof.
    """
    width = q[1, 0]
    if width < 6:
        return
    line = LineString(shared)
    best = []
    for segment in ls:
        a, b = sorted(segment, key=lambda p: p[0])
        if b[0] - a[0] < 0.65 * width or abs(b[1] - a[1]) > 0.15 * (b[0] - a[0]):
            continue
        if min(width, b[0]) - max(0, a[0]) < 0.65 * width:
            continue
        if min(-a[1], -b[1]) < 0.32 or max(-a[1], -b[1]) > 2.15:
            continue
        from shapely.geometry import Point

        error = max(line.distance(Point(pt)) for pt in (a, b, (a + b) / 2))
        if error > 0.35:
            continue
        slope = (b[1] - a[1]) / (b[0] - a[0])
        y0 = a[1] - a[0] * slope
        second = ls[:, :, 1] - slope * ls[:, :, 0] - y0
        parallel = (
            (np.ptp(second, axis=1) < 0.23) & (second.mean(1) < -0.25) & (second.mean(1) > -1.5)
        )
        overlap = np.ptp(np.clip(ls[:, :, 0], 0, width), axis=1)
        pair = np.flatnonzero(parallel & (overlap > 0.52 * width))
        if not len(pair):
            continue
        projected = join_sides(q, [[0, y0], [width, y0 + slope * width]])
        if projected is None:
            continue
        best.append(
            (
                error,
                projected,
                dict(
                    route="contact",
                    moveM=float(-(y0 + slope * width / 2)),
                    runM=float(mag(b - a)),
                    mappedResidualM=error,
                    otherEdgeM=float(-second[pair].mean(1).max()),
                ),
            )
        )
    if best:
        return min(best, key=lambda x: x[0])[1:]


def fascia(rgb, g, origin, basis, x, y, m, span, direction):
    """Check the bright trim on each side of a turn at native resolution.

    A line found along the shadow next to the trim can be several pixels
    off. Look near the turn and on the exposed end. If a white edge is
    ambiguous or absent, preserve the geometry estimate.
    """

    def peak(xs):
        dy = np.arange(-3, 4) * g
        grid = xs[:, None, None] * basis[0] + (y + m * xs[:, None, None] + dy[:, None]) * basis[1]
        rgb_strip = sample(rgb, origin + grid / g)
        value = rgb_strip.min(-1)
        trace = np.median(value, axis=0)
        k = (trace - 0.018 * abs(dy) / g).argmax()
        if trace[k] > 0.54 and trace[k] - np.median(trace) > 0.13:
            return dy[k]

    at = peak(x + direction * np.array([0.0, 0.08, 0.16, 0.24]))
    end = peak(np.linspace(*span, 21))
    if at is None:
        return y, m
    anchor = np.mean(span)
    if end is None or abs(x - anchor) < 2:
        end = 0.0
    tilt = (at - end) / (x - anchor) if abs(x - anchor) > 2 else 0.0
    if abs(tilt) > 0.035:
        return y, m
    return y + at - x * tilt, m + tilt


def interrupted_return(q, ls, scores, rgb, g, origin, basis):
    """Find a bright, short return between two offset, parallel eaves.

    Fit both clear ends first. Extrapolate their bearings, then test for
    a continuous transverse edge at either side of the obscured interval.
    """
    width = q[1, 0]
    if width < 7 or min(abs(q[-1, 1]), abs(q[2, 1])) < 0.5:
        return
    d = ls[:, 1] - ls[:, 0]
    near = (
        (abs(d[:, 1]) < 0.14 * abs(d[:, 0]))
        & (abs(ls[:, :, 1].mean(1)) < 0.34)
        & (abs(d[:, 0]) > 1.8)
        & (scores > 0.45)
    )
    spans = np.sort(ls[near, :, 0], 1)
    if len(spans) < 2:
        return
    left = np.flatnonzero((abs(spans[:, 0]) < 0.8) & (spans[:, 1] < width * 0.5))
    right = np.flatnonzero((abs(spans[:, 1] - width) < 0.8) & (spans[:, 0] > width * 0.5))
    if not len(left) or not len(right):
        return
    edges = ls[near]
    slope = d[near, 1] / d[near, 0]
    choices = []
    for i in left:
        for j in right:
            start, end = spans[i, 1], spans[j, 0]
            if end - start < 2.0 or abs(slope[i] - slope[j]) > 0.035:
                continue
            m = (slope[i] + slope[j]) / 2
            y1, y2 = (edges[[i, j], :, 1] - m * edges[[i, j], :, 0]).mean(1)
            if not 0.52 < abs(y1 - y2) < 1.8:
                continue
            # Sample the connector at right angles to the long eaves.
            x = np.linspace(start, end, 51)
            t = np.linspace(0.15, 0.85, 9)
            gap = (y1 + y2) / 2
            scan = x[:, None, None] * basis[0] + (gap + m * x[:, None, None]) * basis[1]
            leaf = sample(
                rgb, origin + (scan + np.linspace(-0.85, 0.85, 11)[:, None] * basis[1]) / g
            )
            foliage = float(greenery(leaf).mean())
            if foliage < 0.1:
                continue
            # Search only close to a measured endpoint. The hidden interior
            # can support continuation but cannot place the step on its own.
            probe = np.r_[start + np.linspace(-0.50, 0.55, 22), end + np.linspace(-0.55, 0.50, 22)]
            y = y1 + t * (y2 - y1)
            u = probe[:, None] - (y - gap) * m
            v = y + u * m
            grid = origin + (u[..., None] * basis[0] + v[..., None] * basis[1]) / g
            delta = sample(rgb, grid + basis[0] * 1.4) - sample(rgb, grid - basis[0] * 1.4)
            # The raised run has roof behind the return, the opposing
            # side has shade. Keep the polarity of this bright fascia.
            contrast = delta.mean(-1) * np.sign(y1 - y2)
            quality = np.quantile(contrast, 0.25, axis=1)
            k = quality.argmax()
            if quality[k] < 0.18 or contrast[k].mean() < 0.25:
                continue
            at = probe[k]
            ya, ma = fascia(rgb, g, origin, basis, u[k, 0], y1, m, spans[i], -1)
            yb, mb = fascia(rgb, g, origin, basis, u[k, -1], y2, m, spans[j], 1)
            xa, xb = u[k, 0], u[k, -1]
            ha, hb = ya + ma * xa, yb + mb * xb
            if np.sign(ha - hb) != np.sign(y1 - y2) or not 0.45 < abs(ha - hb) < 2:
                continue
            step = [[0, ya], [xa, ha], [xb, hb], [width, yb + mb * width]]
            raw = join_sides(q, step)
            if raw is None:
                continue
            evidence = dict(
                route="tree return",
                riseM=float(np.hypot(ha - hb, xa - xb)),
                atM=float(at),
                support=list(map(float, scores[near][[i, j]])),
                green=foliage,
                contrast=float(quality[k]),
            )
            choices.append((quality[k], raw, evidence))
    if choices:
        return max(choices, key=lambda x: x[0])[1:]


def section(width, turns, heights):
    pts = [[0, heights[0]]]
    for i, x in enumerate(turns):
        pts.extend([[x, heights[i]], [x, heights[i + 1]]])
    return np.vstack([pts, [width, heights[-1]]])


def repeating(q):
    """Extrapolate a continuing series of equal bays from the rest of the roof.

    The immediately adjacent risers may be truncated. Only intact pairs
    beyond them can vote on the pitch of the series.
    """
    if len(q) < 8:
        return

    def pattern(points):
        steps = []
        for j in range(2, min(len(points) - 2, 10), 2):
            h, r = np.diff(points[j : j + 3], axis=0)
            if h[0] < 0.65 or abs(r[1]) < 0.38 or abs(h[1]) > 0.24 or abs(r[0]) > 0.24:
                break
            if steps and np.max(abs((np.asarray([h[0], r[1]]) - steps[0]) / steps[0])) > 0.25:
                break
            steps.append(np.array([h[0], r[1]]))
        return steps

    forward = pattern(q)
    backward = pattern(-np.roll(q[::-1], 2, axis=0))
    # At the end of a row a single corner may belong to a different
    # side. It cannot veto a repeated pattern measured on the other side.
    if min(len(forward), len(backward)) == 1 and max(len(forward), len(backward)) >= 2:
        longer, shorter = (
            (forward, backward) if len(forward) > len(backward) else (backward, forward)
        )
        if np.max(abs(shorter[0] / np.median(longer, axis=0) - 1)) > 0.25:
            shorter.clear()
    parts = forward + backward
    if len(parts) < 2:
        return
    stride, rise = np.median(parts, axis=0)
    if abs(rise) < 0.38:
        return
    if np.max(abs(np.array(parts) - [stride, rise]) / np.abs([stride, rise])) > 0.25:
        return
    width = q[1, 0]
    count = int(round(width / stride))
    if not 2 <= count <= 6 or abs(width / count - stride) > 0.11 * stride:
        return
    # Predict the endpoints using the last visible returns on each side.
    estimates = []
    if forward:
        estimates.append(q[2, 1] - count * rise)
    if backward:
        estimates.append(q[-1, 1] + rise)
    if np.ptp(estimates) > 0.4 * abs(rise):
        return
    heights = np.mean(estimates) + np.arange(count) * rise
    if min(heights) > -0.28 or max(heights) < 0.28:
        return
    raw = section(width, np.linspace(0, width, count + 1)[1:-1], heights)
    return raw, dict(
        route="repeating", observed=len(parts), spacing=float(stride), rise=float(rise)
    )


def signal(mu, sigma):
    """Change across the outer tenths relative to location uncertainty."""
    return float(abs(mu[:8].mean() - mu[-8:].mean()) / (sigma.mean() + 0.35))


def staircase(q, prob):
    """Least-squares segmentation of the predicted eave, with a cost per
    return. Do not force three plateaus or assume the old line is centred.
    """
    mu, sigma = summary(prob)
    width = q[1, 0]
    end = max(4, min(12, int(WIDTH * 0.74 / width)))
    contrast = np.mean(mu[:end]) - np.mean(mu[-end:])
    # A recurring bay can be hard to see even in a clear photo. Require
    # an independent image vote on which end projects farther.
    repeated = repeating(q)
    if repeated is not None:
        pts, ev = repeated
        # End pixels can contain an adjacent wall. Check the median over
        # each whole bay and the direction of all the intermediate changes.
        bays = np.array([np.median(c) for c in np.array_split(mu, len(pts) // 2)])
        sign = np.sign(pts[0, 1] - pts[-1, 1])
        trend = float(sign * (bays[0] - bays[-1]))
        if contrast * sign > 0.28 or (trend > 0.65 and (sign * np.diff(bays) < -0.12).all()):
            return pts, dict(ev, contrast=float(contrast), trend=trend)
    if abs(contrast) < 0.48 or width < 4:
        return
    weight = 1 / (sigma + 0.24)
    acc = np.concatenate(
        [np.zeros((3, 1)), np.cumsum([weight, weight * mu, weight * mu * mu], axis=1)], axis=1
    )
    n = np.arange(WIDTH + 1)
    sw, sx, s2 = acc[:, None, :] - acc[:, :, None]
    cost = s2 - sx * sx / np.maximum(sw, 1e-8)
    cost[n[None, :] - n[:, None] < end] = np.inf
    paths = [([], cost[0, -1])]
    c = cost[0].copy()
    parents = []
    for _ in range(3):
        matrix = c[:, None] + cost
        link = matrix.argmin(0)
        parents.append(link)
        c = matrix[link, n]
        k = WIDTH
        turns = []
        for prev in parents[::-1]:
            k = int(prev[k])
            turns.append(k)
        paths.append((turns[::-1], c[-1]))
    turns, loss = min(paths, key=lambda pair: pair[1] + 1.6 * len(pair[0]))
    if not turns:
        return
    heights = []
    for sel in np.split(np.arange(WIDTH), turns):
        z = mu[sel]
        # Use the median to protect the height at a sharp turn from
        # mixed pixels. Correct mild shrinkage towards the original edge
        # with the strongest local mode where the two estimates agree.
        soft = np.median(z)
        peak = (np.argmax(prob[:, sel].mean(1)) + 0.5 - N / 2) * DY
        heights.append(soft + 0.35 * np.clip(peak - soft, -0.5, 0.5))
    steps = np.diff(heights)
    if np.min(abs(steps)) < 0.32 or not (np.all(steps > 0) or np.all(steps < 0)):
        return
    if min(heights) > -0.18 or max(heights) < 0.18:
        return
    pts = section(width, np.array(turns) * width / WIDTH, heights)
    evidence = dict(
        route="profile",
        signal=signal(mu, sigma),
        contrast=float(contrast),
        sigma=float(sigma.mean()),
        gain=float(1 - loss / max(1e-6, acc[2, -1])),
        height=list(map(float, heights)),
        residual=float(np.sqrt(max(loss, 0) / weight.sum())),
    )
    return pts, evidence


def supported(q, ls):
    """Fraction of the original side backed by straight native image segments."""
    runs = ls[(abs(ls[:, :, 1]) < 0.27).all(1)]
    x = (np.arange(64) + 0.5) * q[1, 0] / 64
    spans = np.sort(runs[:, :, 0], axis=1)
    return float(((spans[:, 0, None] < x) & (spans[:, 1, None] > x)).any(0).mean())


def cross_check(steps, ls, ev, limits):
    """A stepped replacement needs independent visible support. Single returns
    are handled by the separate fascia detector, not a soft edge profile."""
    from .roof_level_support import edge_support

    runs = np.asarray(edge_support(ls, steps, 1.0, tolerance_m=0.42)[:-1])
    ends = runs[::2]
    returns = runs[1::2]
    ev.update(runSupport=ends.tolist(), returnSupport=returns.tolist())
    if len(ends) < 3:
        return False
    # A single well-supported L can be a neighbouring shed. Look for
    # another run or a second transverse edge before changing the outline.
    turns = int((returns > 0.45).sum())
    if turns >= 2 and ends.max() > 0.3:
        return ev["signal"] >= limits["two"]
    if ev["signal"] < limits["one"] or (ends > 0.22).sum() < 2:
        return False
    if min(ends[0], ends[-1]) > 0.4:
        return True
    # One return must meet a visible run. Evidence from unrelated ends
    # of an eave cannot be combined to invent a corner.
    return bool(np.any((returns > 0.45) & (np.maximum(ends[:-1], ends[1:]) > 0.5)))


def checked(p, raw, basis, origin, rgb, g, ev):
    pts = raw @ basis / g + origin
    if not in_frame(pts, rgb):
        return
    poly = Polygon(pts)
    if not poly.is_valid or poly.is_empty or poly.interiors:
        return
    add = poly.difference(p).area
    cut = p.difference(poly).area
    if max(add, cut) > 0.38 * p.area or (add + cut) * g * g < 0.8:
        return
    if ev["route"] == "profile":
        # A long, one-directional displacement is more likely another
        # roof level. Both ends must contribute to a stepped replacement.
        if min(add, cut) < 0.40 * max(add, cut) or min(add, cut) * g * g < 0.6:
            return
        if ev["gain"] < 0.93 or ev["sigma"] > 1.6 or ev["residual"] > 0.42:
            return
        if abs(ev["contrast"]) < 1.75 * ev["sigma"]:
            return
    return poly, dict(ev, addedM2=add * g * g, cutM2=cut * g * g)


def side_inputs(p, rgb, g, head, shared=(), lines=None):
    """Visit every plausible side without relying on input order or a seed vertex."""
    from .roof_level_support import segments
    from .roof_wing_edges import support

    if (
        p.geom_type != "Polygon"
        or p.is_empty
        or p.interiors
        or not p.is_valid
        or not np.isfinite(g)
        or g <= 0
    ):
        return
    a = np.asarray(p.exterior.coords[:-1])
    if len(a) < 4 or not in_frame(a, rgb):
        return
    if not p.exterior.is_ccw:
        a = a[::-1]
    if lines is None:
        lines = segments(rgb, g)
    if not len(lines):
        return
    normal = unit(lines[:, 1] - lines[:, 0])[:, ::-1] * [-1, 1]
    normal *= np.sign(((np.array(p.centroid.coords)[0] - lines.mean(1)) * normal).sum(1))[:, None]
    scores = support(rgb, g, lines, normal, head)
    for i, o in enumerate(a):
        r = np.roll(a, -i, axis=0)
        q, basis = frame(r, g)
        if q[1, 0] < 3.6:
            continue
        ls = (lines - o) @ basis.T * g
        for boundary in shared:
            answer = contact(q, ls, (np.asarray(boundary) - o) @ basis.T * g)
            if answer:
                yield answer, None, (q, basis, o)
        answer = interrupted_return(q, ls, scores, rgb, g, o, basis)
        if answer:
            yield answer, None, (q, basis, o)
        # No profile extrapolation across a strong existing eave or
        # without two usable transverse sides to terminate both ends.
        if q[1, 0] > 29 or supported(q, ls) > 0.40:
            continue
        if join_sides(q, q[:2]) is None:
            continue
        yield None, pixels(rgb, g, r), (q, basis, o, ls)


def predict_batch(rows, net, head):
    """Photo and geometric evidence only. A conflicting pair goes to review."""
    choices = [[] for _ in rows]
    pending = []

    def propose(i, answer, context):
        p, rgb, g = rows[i][:3]
        q, basis, o = context[:3]
        raw, ev = answer
        result = checked(p, raw, basis, o, rgb, g, ev)
        if result:
            choices[i].append(result)

    def flush():
        if not pending:
            return
        preds = profiles(net, [v[1] for v in pending])
        for (i, _, context), prob in zip(pending, preds, strict=True):
            q = context[0]
            proposal = staircase(q, prob)
            if proposal:
                pts, ev = proposal
                if ev["route"] == "profile" and not cross_check(pts, context[3], ev, net.limits):
                    continue
                raw = join_sides(q, pts)
                if raw is not None:
                    propose(i, (raw, ev), context)
        pending.clear()

    for i, (p, rgb, g, shared, lines) in enumerate(rows):
        for answer, chip, context in side_inputs(p, rgb, g, head, shared, lines):
            if answer:
                propose(i, answer, context)
            else:
                pending.append((i, chip, context))
                if len(pending) >= 48:
                    flush()
    flush()
    result = []
    for options in choices:
        guided = [item for item in options if item[1]["route"] in ("contact", "tree return")]
        repeated = [item for item in options if item[1]["route"] == "repeating"]
        safe = guided or repeated or options
        result.append(safe[0] if len(safe) == 1 else None)
    return result


def exposed_sides(shape, rgb, g):
    """Independent registration option for a photo with a fitted tree return.

    Keep the four inferred eave vertices as anchors. Allow long, exposed
    edges to follow continuous trim if the image resolves two adjacent
    runs. Do not extend this option to the saved footprint or lower levels.
    """
    from .roof_level_support import segments

    if shape.interiors or not shape.exterior.is_ccw:
        return
    a = np.asarray(shape.exterior.coords[:-1])
    lines = segments(rgb, g)
    fitted = a.copy()
    shifted = np.roll(a, -1, axis=0).copy()
    info = {}
    for j in range(4, len(a) - 1):
        o = a[j]
        q, basis = frame(np.roll(a, -j, axis=0), g)
        length = q[1, 0]
        if length < 6:
            continue
        z = (lines - o) @ basis.T * g
        d = z[:, 1] - z[:, 0]
        take = (abs(d[:, 1]) < 0.07 * abs(d[:, 0])) & (abs(z[:, :, 1]) < 1.25).all(1)
        take &= np.ptp(z[:, :, 0].clip(0, length), axis=1) > 1.0
        runs = z[take]
        xs = np.linspace(0.05, 0.95, 40) * length
        best = None
        for l1, l2 in runs:
            m = (l2[1] - l1[1]) / (l2[0] - l1[0])
            intercept = l1[1] - m * l1[0]
            agree = abs(runs[:, :, 1] - intercept - m * runs[:, :, 0]).max(1) < 0.22
            pairs = np.sort(runs[agree, :, 0], axis=1)
            span = ((pairs[:, 0, None] < xs) & (xs < pairs[:, 1, None])).any(0)
            if span.mean() < 0.6:
                continue
            xy = o + np.column_stack([xs, intercept + m * xs]) @ basis / g
            du = basis[1] * 1.8
            delta = np.mean(sample(rgb, xy + du) - sample(rgb, xy - du), axis=-1)
            clarity = float(np.median(abs(delta[span])))
            if clarity < 0.13:
                continue
            value = span.mean() * clarity
            if best is None or value > best[0]:
                best = value, agree, float(span.mean()), clarity
        if not best:
            continue
        _, idx, share, clarity = best
        data = runs[idx].reshape(-1, 2)
        m, intercept = np.polyfit(data[:, 0], data[:, 1], 1)
        heights = intercept + m * np.array([0, length])
        if min(heights) < 0.23 or max(heights) > 1.22:
            continue
        fitted[j], shifted[j] = a[[j, j + 1]] + heights[:, None] * basis[1] / g
        info[j] = dict(share=share, contrast=clarity, insetM=float(heights.mean()))
    if len(info) < 2 or any(j + 1 not in info and j - 1 not in info for j in info):
        return
    corners = a.copy()
    for i in sorted({k for j in info for k in (j, j + 1)}):
        # Meet the next side at a single point instead of leaving a small gap.
        vec = shifted[i] - fitted[i]
        back = shifted[i - 1] - fitted[i - 1]
        if abs(float(unit(vec) @ unit(back))) > 0.35:
            return
        t = np.linalg.solve(np.stack([vec, -back], axis=1), fitted[i - 1] - fitted[i])[0]
        corners[i] = fitted[i] + t * vec
    trial = Polygon(corners)
    if (
        not trial.is_valid
        or trial.area < 0.85 * shape.area
        or trial.difference(shape).area * g * g > 0.1
    ):
        return
    return dict(wideRing=corners.tolist(), edges=info)
