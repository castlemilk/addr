"""Complete only the obstructed quadrant of a four-sided roof in the map frame."""

import cv2
import numpy as np
from shapely import Polygon

from .eave_bearings import box, lines, scores, spans


def walk(v, i, j):
    return v[(np.arange((j - i) % len(v) + 1) + i) % len(v)]


def norm(z):
    return np.linalg.norm(z, axis=-1)


def openings(v, p, g):
    # Use the minimum-area orientation only to find plausible anchor vertices.
    # New edges terminate at the anchors themselves, not at the enclosing box.
    hull = np.asarray(p.convex_hull.exterior.coords)
    phases = np.arctan2(*np.diff(hull, axis=0).T[::-1])
    basis = np.stack([np.cos(phases), np.sin(phases)])
    sizes = np.ptp(v @ basis, axis=0) * np.ptp(v @ (basis[::-1] * [[-1], [1]]), axis=0)
    ratio = p.area / sizes.min()
    if ratio < 0.60 or ratio > 0.992:
        return
    corners = box(v, phases[sizes.argmin()], g, False)
    ids = norm(corners[:, None] - v).argmin(1)
    if len(set(ids)) != 4:
        return
    for k in range(4):
        i, j, h, _ = np.roll(ids, -k)
        a, b, c = v[[i, j, h]]
        old = walk(v, h, i)
        fixed = walk(v, i, h)
        if not 3 <= len(old) <= len(v) - 1:
            continue
        lengths = norm(np.stack([a - b, c - b]))
        if lengths.min() * g < 1.2:
            continue
        u, w = (np.array([a, c]) - b) / lengths[:, None]
        skew = abs(u @ w)
        if skew > 0.185:
            continue
        # A straight notch or complete extra wing is a hard negative.
        d = c + a - b
        distance = norm(old - d).min() * g
        if distance >= 4.5:
            continue
        xy = (old - b) @ np.stack([u, w]).T / lengths
        leave = np.minimum(abs(xy[:, 0] - 1), abs(xy[:, 1] - 1))
        serration = norm(np.diff(old, axis=0))
        quality = []
        for start, m in [(i, j), (j, h)]:
            part = walk(v, start, m)
            unit = (part[-1] - part[0]) / norm(part[-1] - part[0])
            quality.append(np.max(np.abs((part - part[0]) @ (unit[::-1] * [1, -1]))) * g)
        if max(quality) > 0.52:
            continue
        # Infer one corner from the two opposite edges. A second solution uses
        # a short surviving section at either end to estimate a skewed fascia.
        variants = [("opposite", c, d)]
        for z in [old[1], old[-2]]:
            if min(norm(z - a), norm(z - c)) * g < 0.52:
                continue
            if norm(z - a) < norm(z - c):
                base, direction, axis = a, w, u
            else:
                base, direction, axis = c, u, w
            dev = (z - base) / norm(z - base)
            if dev @ direction < 0.976:
                continue
            normal = axis[::-1] * [1, -1]
            corrected = base + dev * ((d - base) @ normal) / (dev @ normal)
            if 0.1 < norm(corrected - d) * g < 0.95:
                variants.append(("return", c, corrected))
        # A canopy can reach the middle of a run. Lock the opposite eave,
        # carrying the outermost surviving width through the obstruction.
        normal = u[::-1] * [1, -1]
        normal *= np.sign(w @ normal)
        width = np.max((v - b) @ normal)
        if width * g > 1.2 and len(old) >= 5:
            variants.append(("span", b + width * normal, a + width * normal))
        for kind, end, pt in variants:
            if kind != "span" and distance <= 0.28:
                continue
            q = Polygon(
                np.vstack((walk(v, i, j), end, pt)) if kind == "span" else np.vstack((fixed, pt)),
                p.interiors,
            )
            if not q.is_valid or p.hausdorff_distance(q) * g < 0.22:
                continue
            cut = (p - q).area * g * g
            addition = (q - p).area * g * g
            if not 0.18 < addition < 0.48 * p.area * g * g or cut > 0.30 * addition:
                continue
            # Never shave an already drawn corner to make the opposite side straight.
            if cut > 0.008:
                q = p.union(q)
                if q.geom_type != "Polygon" or len(q.interiors) != len(p.interiors):
                    continue
            # A jagged diagonal and an L-shaped gap have different path lengths.
            yield (
                q,
                np.array([a, b, end, pt]),
                old,
                dict(
                    skew=skew,
                    angleChange=norm(pt - d) * g,
                    distance=distance,
                    lengthRatio=sum(serration) / sum(lengths),
                    irregular=serration.max() / sum(serration),
                    known=max(quality),
                    taper=min(quality),
                    core=leave.max(),
                    ratio=ratio,
                    small=lengths.min() * g,
                    large=lengths.max() * g,
                    depth=q.hausdorff_distance(p) * g,
                    cut=cut,
                    add=addition,
                    fraction=addition / (p.area * g * g),
                    aspect=lengths.max() / lengths.min(),
                    chain=len(old),
                    n=len(v),
                    support=len(fixed),
                    middle=norm(np.diff(old, axis=0)).mean() * g,
                    extended=int(kind == "return"),
                    span=int(kind == "span"),
                    endMove=norm(c - end) * g,
                ),
            )


def options(p, frame, g, net):
    v = spans(p)[0]
    if len(v) < 5:
        return []
    outputs = []
    for q, quad, old, x in openings(v, p, g):
        if np.min(quad) < 0 or np.any(quad >= frame.shape[1::-1]):
            continue
        a, b, c, pt = quad
        # Compare unaffected eaves, the new runs, the old chain and the chord through it.
        batch = np.concatenate([lines(quad), lines(old)[:-1], np.array([[c, a]])])
        weights = norm(np.diff(old, axis=0))
        rating = scores(frame, batch, g, net)
        known = rating[:2]
        new = rating[2:4]
        prior = np.average(rating[4:-1], weights=weights)
        # Sample the region behind the proposed corner for canopy and shadow.
        u = np.linspace(0.08, 0.55, 6)
        xy = (pt + (a - pt) * u[:, None, None] + (c - pt) * u[None, :, None]).astype("f")
        image = cv2.remap(frame, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        x.update(
            first=known.min(),
            seen=known.mean(),
            weak=new.min(),
            new=new.mean(),
            old=prior,
            gain=new.mean() - prior,
            better=new.min() - prior,
            through=rating[-1],
            colour=image[:, :, 0].mean(),
            green=image[:, :, 3].mean(),
            contrast=image[:, :, 0].std(),
        )
        outputs.append((q, {k: round(float(value), 7) for k, value in x.items()}))
    return outputs
