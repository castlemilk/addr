"""Fit complete eave runs on the oriented Vicmap grid, with a separate outline for each level."""

import cv2
import numpy as np
from shapely import Polygon

from . import roof_connected_fit as fit
from . import roof_connected_material as material
from .roof_connected_eaves import warp
from .roof_extent_repairs import mask


def count(p):
    return len(p.exterior.coords) - 1


def clean(p, g):
    """Discard numerical knots at joins, without moving surveyed endpoints or deleting short returns."""
    if not np.isfinite(g) or g <= 0 or p.is_empty or not p.is_valid or p.geom_type != "Polygon":
        raise ValueError("Require one valid roof and metric scale")
    if p.interiors:
        return p
    q = p.simplify(1.0e-5 / g)
    return q if count(q) < count(p) and (p ^ q).area * g * g < 0.0001 else p


def remove_pairs(p, unit, cost):
    """Compare the two possible intersections of the outside runs. Never introduce a diagonal."""
    if p is None:
        return None
    while count(p) > 4:
        points = np.asarray(p.exterior.coords)[:-1]
        diff = np.roll(points, -1, 0) - points
        horiz = np.abs(diff[:, 0]) > np.abs(diff[:, 1])
        if np.any(horiz == np.roll(horiz, 1)):
            break
        alternatives = []
        # Erase one short edge and extend its two neighbours to their shared coordinate.
        for i in range(len(points)):
            j = (i + 1) % len(points)
            k = int(not horiz[i])
            width = abs(diff[i, k]) * unit
            for end, direction in ((i, 1), (j, -1)):
                length = np.linalg.norm(diff[(i + direction) % len(points)]) * unit
                area = width * length
                if area > cost:
                    continue
                z = points.copy()
                start = (i + direction) % len(points)
                z[[start, (start + 1) % len(points)], k] = z[end, k]
                q = flush(Polygon(z))
                if (
                    not q.is_valid
                    or q.geom_type != "Polygon"
                    or q.is_empty
                    or count(q) >= len(points)
                ):
                    continue
                if (p ^ q).area * unit * unit > cost + 1.0e-5:
                    continue
                alternatives.append((area, q.length, q))
        if not alternatives:
            break
        p = min(alternatives, key=lambda x: x[:2])[2]
    return p


def straight(prob, edges, grad, unit, price):
    # Penalise each break in the eave. Keep clear long borders through small image gaps.
    body = np.ones_like(prob, dtype=bool)
    for k in range(4):
        a, b, dy = [np.rot90(x, k) for x in (prob, edges, grad[k % 2])]
        y = np.arange(len(a))[:, None]
        strong = a > 0.49
        ok = strong.sum(0) >= 4
        mid = (strong.argmax(0) + len(a) - 1 - strong[::-1].argmax(0)) * 0.5
        v = 2 * a - 1
        line = cv2.blur(np.ascontiguousarray(dy), (13, 1))
        score = v.cumsum(0) - v - 1.1 * b - 3.8 * line
        score += np.maximum(0, y - mid) * 1.4
        score[:, ~ok] = 0
        depth = fit.solve(score, price * np.clip((0.17 / unit) ** 1.45, 0.5, 2.5))
        body &= np.rot90((y >= depth) & ok, -k)
    return remove_pairs(cells(body), unit, price * 0.071)


def bounds(p, g, mat):
    return g / np.linalg.norm(mat[0, :2]), warp(p, mat), cv2.invertAffineTransform(mat)


def regular(p):
    e = np.diff(np.asarray(p.exterior.coords), axis=0)
    v = e[:, 0] + 1j * e[:, 1]
    return abs(np.sum(abs(v) * np.exp(4j * np.angle(v)))) / max(1.0e-8, p.length)


def surfaces(p, g, d, price):
    a = d["matrix"]
    unit, r, back = bounds(p, g, a)
    grad = fit.gradients(d["image"])
    prior = mask(r, d["prior"].shape)
    fg, main, edge, seam, *_ = np.moveaxis(d["field"], -1, 0)
    colour, _ = material.likelihood(d["image"], prior)
    old = fit.smooth(prior)
    # Trust a crisp rectilinear locator more than an edge following tree pixels.
    weight = 0.54 if regular(p) > 0.985 else 0.18
    blend = weight * old + (1 - weight - 0.12) * fg + 0.12 * colour
    full = straight(blend, edge, grad, unit, price)
    if not fit.ok(r, full) or sum(Polygon(z).area for z in p.interiors) * g * g >= 0.025:
        full = r
    elif irregular(p, g) and r.area / r.envelope.area > 0.72:
        proposal = straight(fg, edge, grad, unit, price)
        if proposal is not None and count(proposal) == 4:
            box, quality = rectangle(r, grad, proposal, unit)
            if box is not None and quality > 0.21:
                full = box
    if full is not r and count(full) > 4:
        full = supported_runs(full, r, unit)
    support = mask(full, prior.shape)
    upper = straight(np.minimum(main, fit.smooth(support)), seam, grad, unit, price)
    if upper is None or upper.area < 0.3 * full.area:
        upper = full
    # A level may end inside the envelope. Snap its exterior back to the same fascia.
    if full is not r and upper is not full:
        z = np.asarray(upper.exterior.coords).copy()
        outline = np.asarray(full.exterior.coords)
        for k in [0, 1]:
            ix = np.argmin(np.abs(z[:, None, k] - outline[None, :, k]), axis=1)
            ref = outline[ix, k]
            near = np.abs(z[:, k] - ref) * unit < max(1.5 * unit, 0.27)
            z[near, k] = ref[near]
        candidate = Polygon(z).simplify(0.01)
        if candidate.is_valid and candidate.area > 0.3 * full.area:
            upper = candidate
    if full is not r and count(full) > 4 and count(upper) > 5:
        matte = material.matte(d["image"], prior, unit)[0]
        full = shared_bays(full, upper, matte, unit)
    if not full.covers(upper):
        clipped = full.intersection(upper)
        if clipped.geom_type == "Polygon" and clipped.area > 0.3 * full.area:
            # Simplification across a clipped courtyard can bridge a real slit.
            simplified = clipped.simplify(0.001)
            upper = simplified if full.covers(simplified) else clipped
        else:
            upper = full

    # The cheapest perimeter can erase both lips of a true recess. Keep a finer solution
    # when a second, colour-only reading agrees on most of the area left open.
    if price > 28 and full is not r and count(full) > 4:
        detailed, detail_main = surfaces(p, g, d, 28)
        local = warp(detailed, a)
        if count(full) < count(local) <= count(full) + 6 and local.area > full.area * 0.81:
            cut = full - local
            if cut.area * unit * unit > 0.80:
                matte = material.matte(d["image"], prior, unit)[0]
                if (
                    matte is not None
                    and (cut - matte).area > 0.74 * cut.area
                    and (local - full).area < cut.area
                ):
                    return detailed, detail_main

    def native(s):
        return p if s is r else warp(s, back)

    return native(full), native(upper)


def cells(bits):
    """Trace actual cell edges. OpenCV's centre-to-centre contours bevel every reflex corner."""
    import shapely

    n, ids, stats, _ = cv2.connectedComponentsWithStats(bits.astype("uint8"), connectivity=4)
    if n < 2:
        return None
    hot = ids == (np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1)
    # Union horizontal runs. Adjacent runs share an entire edge or end at the same exact node.
    change = np.diff(np.pad(hot.astype("int8"), ((0, 0), (1, 1))), axis=1)
    y, x = np.nonzero(change == 1)
    yy, z = np.nonzero(change == -1)
    if not np.array_equal(y, yy):
        raise ValueError("Open scanline")
    poly = shapely.union_all(shapely.box(x - 0.5, y - 0.5, z - 0.5, y + 0.5))
    if poly.geom_type != "Polygon" or not poly.is_valid:
        return None
    return flush(Polygon(poly.exterior))


def flush(poly):
    # GEOS can preserve the closing point on a side. Strip that point as well.
    if not poly.is_valid:
        return poly
    simple = poly.simplify(0.001)
    if simple.geom_type != "Polygon" or simple.is_empty:
        return simple
    xy = np.asarray(simple.exterior.coords)[:-1]
    if len(xy) > 4 and (xy[1, 0] == xy[0, 0] == xy[-1, 0] or xy[1, 1] == xy[0, 1] == xy[-1, 1]):
        return Polygon(xy[1:])
    return simple


def shared_bays(full, upper, material_poly, unit):
    """Leave open recesses supported by both the surface and the image. Never drill a hole."""
    from .roof_bounded_returns import openings

    if material_poly is None or upper is None:
        return full
    for domain, throat in openings(upper, unit):
        for outside, colour in openings(material_poly, unit):
            if (throat & colour).area < 0.55 * min(throat.area, colour.area):
                continue
            if (domain & outside).area < 0.34 * min(domain.area, outside.area):
                continue
            q = full - domain
            if (
                q.geom_type == "Polygon"
                and q.is_valid
                and not q.interiors
                and q.area > 0.87 * full.area
                and q.covers(upper.buffer(-0.05))
                and (q ^ full).area * unit * unit > 0.3
            ):
                full = flush(q)
                break
    return full


def supported_runs(full, prior, unit):
    """A long reliable side continues through a brief loss of contrast to its corner."""
    a = np.asarray(prior.exterior.coords)
    z = np.asarray(full.exterior.coords)[:-1].copy()
    for axis in (0, 1):
        b = 1 - axis
        extent = np.ptp(a[:, b])
        for start, end in zip(a[:-1], a[1:], strict=True):
            lo, hi = sorted([start[b], end[b]])
            if hi - lo < 0.47 * extent or abs(start[axis] - end[axis]) > (hi - lo) * 0.022:
                continue
            midpoint = 0.5 * (start[axis] + end[axis])
            candidates = []
            for j, u in enumerate(z):
                v = z[(j + 1) % len(z)]
                if u[axis] != v[axis] or abs(midpoint - u[axis]) * unit > 1.10:
                    continue
                run = abs(u[b] - v[b])
                overlap = min(hi, max(u[b], v[b])) - max(lo, min(u[b], v[b]))
                if overlap >= 0.8 * run:
                    candidates.append((run, u[axis], j))
            if len(candidates) < 2:
                continue
            length, position, _ = max(candidates)
            if length < 0.48 * (hi - lo) or abs(position - midpoint) * unit > 0.32:
                continue
            moved = z.copy()
            for _, _, j in candidates:
                moved[[j, (j + 1) % len(z)], axis] = position
            q = flush(Polygon(moved))
            if q.is_valid and count(q) < len(z) and (q ^ full).area < 0.036 * full.area:
                z = np.asarray(q.exterior.coords)[:-1].copy()
                full = q
    return full


def rectangle(r, grad, guess, unit):
    """Seek coherent contrast on all four sides. A partially obscured end can use its visible half."""
    from shapely import box

    sides = []
    qualities = []
    for i, centre in enumerate(guess.bounds):
        axis = i % 2
        ortho = 1 - axis
        field = grad[ortho] if axis == 1 else grad[ortho].T
        low, high = guess.bounds[ortho::2]
        span = high - low
        band = field[:, int(low + 0.06 * span) : int(high - 0.06 * span)]
        if band.shape[1] < 8:
            return None, 0.0
        near = np.arange(len(field))
        # A tree may cover one end. Require many samples on the same line and direction.
        left, right = np.array_split(band, 2, axis=1)
        whole = band.mean(1)
        side = np.maximum(left.mean(1), right.mean(1))
        strength = 0.54 * whole + 0.46 * side
        margin = abs(near - centre)
        valid = (margin * unit <= 2.2) & (margin <= 17) & (near >= 3) & (near < len(field) - 3)
        if not valid.any():
            return None, 0.0
        ix = np.where(valid, strength - 0.010 * margin, -np.inf).argmax()
        sides.append(ix)
        qualities.append(strength[ix])
    if min(np.array(sides[2:]) - sides[:2]) < 7:
        return None, 0.0
    q = box(*sides)
    if (q & r).area < 0.66 * r.area or not fit.ok(r, q):
        return None, 0.0
    return q, float(min(qualities))


def irregular(p, g):
    return (
        count(p) >= 9
        and regular(p) < 0.94
        and sum(Polygon(z).area for z in p.interiors) * g * g < 0.025
    )


def light_cover(rgb, prior, grad, unit):
    """Check a narrow light roof with four high-contrast sides independently of the locator."""
    from shapely import box

    left, t, r, b = prior.bounds
    if max((r - left) / (b - t), (b - t) / (r - left)) < 1.95:
        return None
    brightness = np.min(rgb, axis=2)
    area = mask(prior, brightness.shape).astype(bool)
    if (brightness[area] > 156).mean() < 0.12:
        return None
    hot = (brightness > 145).astype("uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(hot)
    choices = []
    for i in range(1, n):
        x, y, w, h, size = map(int, stats[i])
        if (
            size < 0.45 * prior.area
            or size > 1.75 * prior.area
            or size < 0.70 * w * h
            or max(h / w, w / h) < 2
        ):
            continue
        q = box(x, y, x + w, y + h)
        if (q & prior).area < 0.27 * prior.area:
            continue
        q, quality = rectangle(q, grad, q, unit)
        if quality > 0.45 and (q & prior).area > 0.27 * prior.area:
            choices.append(q)
    return choices[0] if len(choices) == 1 else None


def predict(p, g, d, price, frame=None):
    """Distinguish the smaller straight-sided overlay from a change in the underlying footprint."""
    base = clean(p, g)
    whole, upper = surfaces(p, g, d, price)
    clipped = (
        frame is not None
        and p.boundary.intersection(frame.boundary.buffer(0.55)).length * g > 1.0
    )
    light = None
    if irregular(p, g):
        unit, r, back = bounds(p, g, d["matrix"])
        light = light_cover(d["image"], r, fit.gradients(d["image"]), unit)
        if light is not None:
            whole = upper = warp(light, back)
    status = "preserve"
    trial = out = base
    if irregular(p, g) and count(whole) < count(base) and regular(whole) > 0.995:
        # Carry real curves and off-axis roofs through. Shorter polygons alone do not establish a fit.
        a = np.array(p.exterior.coords)
        runs = np.linalg.norm(np.diff(a, axis=0), axis=1)
        aligned = warp(p, d["matrix"])
        occupancy = aligned.area / aligned.envelope.area
        overlap = (p & whole).area / (p | whole).area
        # A small return needs two parallel runs. A long flat plate needs sustained image contrast.
        if (
            count(whole) == 4
            and occupancy < 0.84
            and runs.max() < 0.21 * p.length
            and light is None
        ):
            status = "possible curve"
        elif clipped:
            trial = whole
            status = "outside capture"
        elif overlap < 0.74:
            trial = whole
            status = "check placement"
        elif d["axes"][3] < 0.58 or d["axes"][2] < 0.60 or max(p.area, whole.area) * g * g > 360:
            status = "unclear shape"
        elif count(base) - count(whole) >= 6 and runs.max() > 0.135 * p.length:
            trial = whole
            if (
                0.86 <= overlap
                and (p ^ whole).area * g * g < 22
                and whole.boundary.hausdorff_distance(p.boundary) * g < 1.65
                and not p.interiors
            ):
                status = "straight"
                out = whole
            else:
                status = "check returns"
    if out is base and count(p) > count(base):
        status += " · knots"
    return dict(before=p, after=out, trial=trial, full=whole, primary=upper), status
