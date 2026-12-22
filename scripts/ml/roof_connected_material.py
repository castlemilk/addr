"""Local colour evidence, robust eave projection and partitioned levels on one pixel grid."""

import cv2
import numpy as np
from shapely import Polygon

from . import roof_connected_eaves as m
from . import roof_connected_fit as fit


def blur(a, k):
    return cv2.GaussianBlur(a, (0, 0), k)


def likelihood(rgb, prior):
    # Estimate density on both sides with nearby, image-specific colours, including texture.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("f")
    lum, a, b = np.moveaxis(lab, -1, 0)
    std = np.sqrt(np.maximum(0.0, blur(lum**2, 1.5) - blur(lum, 1.5) ** 2))
    inner = cv2.distanceTransform(prior, cv2.DIST_L2, 3)
    outer = cv2.distanceTransform(1 - prior, cv2.DIST_L2, 3)
    core = inner > min(8.0, inner.max() * 0.42)
    yard = (outer >= 3) & (outer < 23)
    if core.sum() < 15 or yard.sum() < 15:
        return prior.astype("f"), std

    # Marginal texture/brightness and chroma. No threshold on one roof material.
    def odds(first, second, k1, k2):
        i = np.clip(np.rint(first / k1), 0, 63).astype(int)
        j = np.clip(np.rint(second / k2), 0, 63).astype(int)

        def density(where):
            v = np.bincount((i * 64 + j)[where], minlength=4096).astype("f").reshape(64, 64)
            return blur(v, 1.3)[i, j] / where.sum()

        return np.log((density(core) + 0.00006) / (density(yard) + 0.00006))

    z = 0.90 * odds(lum, std, 5.0, 2.5) + 0.72 * odds(a - 64, b - 64, 2.0, 2.0)
    return 1.0 / (1.0 + np.exp(-blur(z, 0.78))), std


def anchored_profile(fg, seed, edge, dy, scale, penalty):
    # The far eave pays no cost here. Each search must end inside the same occupied run.
    y = np.arange(fg.shape[0])[:, None]
    start = seed.argmax(0)
    last = len(fg) - 1 - seed[::-1].argmax(0)
    present = seed.any(0)
    near = np.maximum(start - 1.85 / scale, 0)
    anchor = (start + last) / 2
    support = (fg > 0.53) & (y >= near) & (y <= last + 1.85 / scale)
    ai = np.argmin(np.where(support, np.abs(y - anchor), 1000), axis=0)
    center = np.where(support.any(0), ai, anchor)
    center = np.minimum(center, start + 4.7 / scale)
    lo = np.maximum(0, np.minimum(near, center))
    v = 2 * fg - 1
    score = np.cumsum(v, axis=0) - v
    line = cv2.blur(np.ascontiguousarray(dy), (13, 1))
    score -= 0.8 * edge + 1.2 * dy + 6.0 * line**1.4
    # A second patch of similar tiles beyond a dark band is a separate explanation.
    shade = (cv2.blur(np.ascontiguousarray(fg), (5, 3)) < 0.26) & (y < center)
    crossing = np.cumsum(shade[::-1], axis=0)[::-1]
    score += 0.026 * abs(y - start) + 1.1 * crossing
    score -= 8.0 * cv2.blur(np.ascontiguousarray(line), (33, 1)) ** 1.45
    # A matte boundary one cell outside an intact return is still legal.
    score[(y < lo - 0.51) | (y > center + 0.51)] = 1.0e5
    score[:, ~present] = 0
    depth = fit.solve(score, penalty * np.clip(0.17 / scale, 0.55, 1.8))
    columns = np.flatnonzero(present)
    if not len(columns):
        return np.zeros_like(seed, dtype=bool)
    depth = np.interp(np.arange(len(depth)), columns, depth[columns])
    return y >= depth[None, :]


def tidy(p, g):
    # Collapse short drifts to the longest supported coordinate. Keep right-angled junctions.
    if p is None:
        return None
    for _ in range(20):
        a = np.array(p.exterior.coords[:-1])
        if len(a) < 6:
            break
        d = np.roll(a, -1, axis=0) - a
        lengths = np.linalg.norm(d, axis=1)
        candidates = []
        for i in np.argsort(lengths):
            if lengths[i] * g > 0.73:
                break
            left, r = (i - 1) % len(a), (i + 1) % len(a)
            for j, target in [(left, r), (r, i)]:
                if lengths[j] > 1.25 * lengths[(r if j == left else left)]:
                    continue
                coords = a.copy()
                k = abs(d[i]).argmax()
                coords[[j, (j + 1) % len(a)], k] = a[target, k]
                v = Polygon(coords)
                if not v.is_valid or v.area < 0.86 * p.area or v.area > 1.14 * p.area:
                    continue
                v = v.simplify(0.01)
                if len(v.exterior.coords) >= len(p.exterior.coords):
                    continue
                penalty = abs(v.area - p.area) * g * g
                # Prefer retaining the outer corner when both readings are equally likely.
                candidates.append((penalty * (1.35 if v.area < p.area else 1.0), v))
        if not candidates:
            break
        p = min(candidates, key=lambda z: z[0])[1]
    return p


def anchored(fg, seed, edge, grad, scale, penalty):
    bound = np.ones_like(seed, dtype=bool)
    for k in range(4):
        v = [np.rot90(a, k) for a in (fg, seed, edge, grad[k % 2])]
        bound &= np.rot90(anchored_profile(*v, scale, penalty), -k)
    n = int(np.clip(round(0.46 / scale), 2, 4))
    kernel = np.ones((2 * n + 1, 2 * n + 1), "uint8")
    z = cv2.morphologyEx(bound.astype("uint8"), cv2.MORPH_OPEN, kernel)
    z = cv2.morphologyEx(z, cv2.MORPH_CLOSE, kernel)
    return tidy(fit.vector(z > 0), scale)


def matte(rgb, seed, scale):
    cue, std = likelihood(rgb, seed)
    grad = fit.gradients(rgb)
    w = fit.smooth(seed)
    prob = 0.83 * cue + 0.17 * w
    prob *= 1.0 - 0.72 * np.clip((std - 20.0) / 30.0, 0, 1)
    # Near the edge, both roof and grass can be in shade. Look for a straight fascia.
    uncertain = np.abs(prob - 0.5) < 0.11
    prob[uncertain] = 0.55 * prob[uncertain] + 0.45 * w[uncertain]
    field = np.maximum(*grad)
    q = anchored(prob, seed, field, grad, scale, 27.0)
    return q, prob, grad


def rectangles(p, photo, fg, grad, scale):
    # Identify a raised rectangle by requiring a visible supported line *inside* this footprint.
    pts = np.asarray(p.exterior.coords[:-1])
    x = np.unique(np.rint(pts[:, 0]).astype(int))
    y = np.unique(np.rint(pts[:, 1]).astype(int))
    seed = m.mask(p, fg.shape)
    for k in range(2):
        z = grad[k]
        score = cv2.blur(z, (11, 1) if not k else (1, 11))
        likely = (score > 0.37) & (seed > 0)
        hist = (score * likely).sum(axis=1 - k)
        strong = []
        for j in hist.argsort()[::-1]:
            if hist[j] < 4 or len(strong) >= 8:
                break
            if all(abs(j - a) > 3 for a in strong):
                strong.append(j)
        if k:
            x = np.unique(np.r_[x, np.asarray(strong, int)])
        else:
            y = np.unique(np.r_[y, np.asarray(strong, int)])
    if len(x) * len(y) > 450:
        return None, 0.0

    # Score all four sides of aligned rectangles, including possible internal seams.
    def pair(axis):
        u, v = np.triu_indices(len(axis), 1)
        lo, hi = axis[u], axis[v]
        good = (hi - lo) * scale >= 1.95
        return lo[good], hi[good]

    x0, x1 = pair(x)
    y0, y1 = pair(y)
    i, j = np.indices((len(x0), len(y0))).reshape(2, -1)
    a, b, c, d = x0[i], y0[j], x1[i], y1[j]
    area = (c - a) * (d - b)
    valid = (
        (area >= 0.18 * p.area)
        & (area < 0.88 * p.area)
        & (a >= 0)
        & (b >= 0)
        & (c < seed.shape[1])
        & (d < seed.shape[0])
    )
    if not valid.any():
        return None, 0.0
    a, b, c, d, area = (t[valid] for t in (a, b, c, d, area))

    def integral(array):
        ii = cv2.integral(array)
        return (ii[b, a] + ii[d, c] - ii[b, c] - ii[d, a]) / area

    overlap = integral(seed)
    strength = integral(fg)
    sides = []
    internal = []
    for k, positions in enumerate(((b, d), (a, c))):
        lo, hi = (a, c) if not k else (b, d)
        arr = grad[k] if not k else grad[k].T
        z = cv2.dilate(arr, np.ones((5, 1), "uint8"))
        inner = cv2.erode(seed, np.ones((7, 7), "uint8"))
        if k:
            inner = inner.T
        for s in positions:
            for field, output in ((z, sides), (z * inner, internal)):
                col = np.cumsum(field, axis=1)
                output.append((col[s, hi] - col[s, lo]) / (hi - lo))
    evidence = np.vstack(sides)
    seam = np.max(internal, axis=0)
    value = (
        evidence.mean(0)
        + 0.6 * evidence.min(0)
        + 0.36 * seam
        + 0.22 * strength
        + 0.15 * area / p.area
    )
    value[(overlap < 0.965) | (seam < 0.12)] = -1
    winner = value.argmax()
    loc = float(value[winner])
    if loc < 0.95:
        return None, loc
    from shapely import box

    return box(*[float(v[winner]) for v in [a, b, c, d]]), loc


def covers(q, photo, prior, grad, g):
    """A narrow projection needs two sides, a supported outer end and material up to the join."""
    cue, _ = likelihood(photo, prior)
    seed = m.mask(q, prior.shape)
    items = []
    # Distances measured from an axis-aligned eave. Test the first contiguous material.
    for k in range(4):
        a, fg, old, normal = [np.rot90(v, k) for v in (seed, cue, prior, grad[k % 2])]
        y = a.argmax(0)
        depth = int(np.clip(round(5.0 / g), 5, 32))
        u = np.arange(1, depth + 1)[:, None]
        j = np.maximum(y - u, 0)
        x = np.arange(len(y))
        region = fg[j, x]
        high = (region > 0.48).astype("f")
        good = (np.cumsum(high, axis=0) >= 0.69 * u) & (region > 0.47) & (y > u) & (y > 0)
        heights = np.max(np.where(good, u, 0), axis=0)
        active = (heights * g >= 0.88).astype("uint8")
        groups = np.flatnonzero(np.diff(np.r_[0, active, 0])).reshape(-1, 2)
        for lo, hi in groups:
            if (hi - lo) * g < 1.0 or (hi - lo) * g > 11:
                continue
            h = int(round(np.median(heights[lo:hi])))
            base = int(round(np.median(y[lo:hi])))
            if np.ptp(y[lo:hi]) > 3 or base < h + 2:
                continue
            support = float(region[:h, lo:hi].mean())
            backed = old[base - h : base, lo:hi].mean()
            ends = float(np.max(normal[base - h - 2 : base - h + 2, lo:hi].mean(axis=1)))
            # A common roof colour does not prove attachment. The outer return must have independent support.
            witness = old[
                base - h : min(base, base - h + max(1, int(round(0.45 / g)))), lo:hi
            ].mean()
            if support < 0.65 or backed < 0.33 or ends < 0.32 or witness < 0.48:
                continue
            patch = np.zeros_like(a)
            patch[base - h : base + 1, lo:hi] = 1
            region_mask = np.rot90(patch, -k)
            items.append((support * ends, region_mask))
    if not items:
        return q
    result = q
    for _, region_mask in items:
        part = fit.vector(region_mask > 0)
        if part is not None:
            candidate = result.union(part)
            if (
                candidate.geom_type == "Polygon"
                and candidate.is_valid
                and not candidate.interiors
                and candidate.area < 1.28 * q.area
            ):
                result = candidate.simplify(0.001)
    return result


def proposals(p, rgb, g):
    mat, axes = m.scene(p, rgb, g)
    inverse = cv2.invertAffineTransform(mat)
    rot = m.warp(p, mat)
    photo = m.photo(rgb, mat)
    seed = m.mask(rot, photo.shape)
    scale = g / np.linalg.norm(mat[0, :2])
    q, prob, grad = matte(photo, seed, scale)
    if not fit.ok(rot, q) or p.interiors:
        q = rot
    upper, strength = rectangles(q, photo, prob, grad, scale)
    draft = covers(q, photo, seed, grad, scale)
    if not fit.ok(rot, draft) or len(p.interiors):
        draft = q
    main = m.warp(q, inverse) if q is not rot else p
    body = m.warp(draft, inverse) if draft is not rot else p
    layer = m.warp(upper, inverse) if upper is not None else None
    return main, body, layer, strength, (mat, axes, photo, seed, prob, grad)
