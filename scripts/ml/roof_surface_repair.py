"""Use the complete perimeter as a check on displaced patches and distinct lower levels."""

import cv2
import numpy as np
import torch
from shapely import Polygon
from shapely.affinity import affine_transform

from . import roof_whole_eaves as net
from .roof_extent_repairs import mask, parts

SIZE = 144


def prepare(p, rgb, size=SIZE):
    if not p.is_valid or p.is_empty or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Invalid aerial or footprint")
    a = mask(p, rgb.shape)
    m = net.window(a, size)
    locator = cv2.warpAffine(a, m, (size, size), flags=cv2.INTER_NEAREST)
    return net.features(net.warp(rgb, m, size), locator), m


@torch.inference_mode()
def predict(model, examples):
    inputs, maps = zip(*(prepare(p, rgb) for p, rgb in examples), strict=True)
    x = torch.from_numpy(np.stack(inputs)).to(next(model.parameters()).device)
    votes = []
    for k in range(4):
        z = model(torch.rot90(x, k, (-2, -1)))
        votes.append(torch.rot90(z.sigmoid(), -k, (-2, -1)))
    y = torch.stack(votes)
    s = torch.cat((y.mean(0), y.std(0)), dim=1).movedim(1, -1).cpu().numpy()
    return list(zip(s, maps, strict=True))


def transform(p, m):
    return affine_transform(p, [*m[0, :2], *m[1, :2], *m[:, 2]])


def polygon(prob, p, g, level=0.5):
    scale = 2
    z = cv2.resize(prob, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    contours, _ = cv2.findContours(
        (z >= level).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates = []
    for ctr in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        a = cv2.approxPolyDP(ctr, max(1.2, 0.19 * scale / g), True).reshape(-1, 2)
        if len(a) < 3:
            continue
        q = Polygon((a + 0.5) / scale - 0.5)
        if not q.is_valid:
            q = q.buffer(0)
        candidates.extend(parts(q))
    if not candidates:
        return None
    q = max(candidates, key=lambda a: (p & a).area)
    if (q & p).area < 0.35 * p.area or q.area > 2.0 * p.area:
        return None
    return q


def partition(p, upper):
    # Preserve all islands, corners, holes and re-entrant edges, including very small lower roofs.
    if upper is None or upper.is_empty or not upper.is_valid:
        return p, p.difference(p)
    top = p.intersection(upper)
    if top.geom_type != "Polygon" or top.area < 0.36 * p.area:
        return p, p.difference(p)
    return top, p.difference(top)


def split(p, g, field, mat):
    # A gap in the full outline is not evidence of a lower roof. Only divide supported pixels.
    a = transform(p, mat)
    full, top, df, dt = np.moveaxis(field, -1, 0)
    support = np.clip((full - df) - (top + dt), 0, 1)
    keep = np.ones_like(support, dtype="uint8")
    keep[support > 0.34] = 0
    radius = max(1, int(round(0.32 * mat[0, 0] / g)))
    size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    # Where the full mask ends let the top edge run to the perimeter if it already meets it.
    lo = cv2.dilate(1 - keep, kernel)
    hi = cv2.dilate((top > 0.58).astype("uint8"), kernel)
    keep[(lo > 0) & (hi == 0)] = 0
    removed = mask(a, keep.shape) * (1 - keep)
    shapes = []
    for c in cv2.findContours(removed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) * (g / mat[0, 0]) ** 2 < 1.75:
            continue
        r = cv2.approxPolyDP(c, max(0.8, 0.22 * mat[0, 0] / g), True).reshape(-1, 2)
        if len(r) < 3:
            continue
        z = Polygon(r).buffer(0.88, join_style="mitre")
        if z.is_empty or z.disjoint(a.boundary):
            continue
        if support[mask(Polygon(r), support.shape) > 0].mean() < 0.34:
            continue
        shapes.append(transform(z, cv2.invertAffineTransform(mat)))
    main = p
    for q in shapes:
        t = main.difference(q)
        if (
            t.geom_type == "Polygon"
            and t.is_valid
            and t.area > 0.36 * p.area
            and len(t.interiors) == len(p.interiors)
        ):
            main = t
    return partition(p, main)


def propose(p, g, field, mat):
    """One supported overrun per pass. Never fill a gap or move an unrelated side."""
    if not np.isfinite(g) or g <= 0 or not np.isfinite(field).all():
        raise ValueError("Invalid scale or probabilities")
    a = transform(p, mat)
    scale = g / mat[0, 0]
    prob = field[:, :, 0]
    q = polygon(prob, a, scale)
    if q is None:
        return p, p, 0.0, {}
    inv = cv2.invertAffineTransform(mat)
    silhouette = transform(q, inv)
    if (p & silhouette).area < 0.65 * p.area:
        return silhouette, p, 0.0, {}
    inner = silhouette.buffer(0.10 / g, join_style="mitre", mitre_limit=2.0)
    gaps = sorted(parts(p - inner), key=lambda s: -s.area)
    if not gaps or gaps[0].area * g * g < 0.7:
        return silhouette, p, 0.0, {}
    total_missing = (silhouette - p).area
    total_excess = sum(r.area for r in gaps)
    best, repair, stats = 0.0, p, {}
    for r in gaps[:4]:
        if r.area * g * g < 0.7 or r.area > 0.31 * p.area:
            continue
        # A micron of overlap removes floating point splinters on coincident edges.
        cut = p.difference(r.buffer(1e-6, join_style="mitre"))
        if (
            cut.geom_type != "Polygon"
            or not cut.is_valid
            or len(cut.interiors) != len(p.interiors)
        ):
            continue
        # One deep intrusion, unlike a shift, has no equally large gain on the other side.
        share = r.area / max(total_excess, 1.0)
        asym = r.area / max(r.area + total_missing, 1.0)
        support = mask(transform(r, mat), prob.shape).astype(bool)
        if support.sum() < 6:
            continue
        depth = float(
            cv2.distanceTransform(support.astype("uint8"), cv2.DIST_L2, 3).max() * scale * 2
        )
        outside = float((prob[support] + field[:, :, 2][support] < 0.20).mean())
        quality = min(1.0, depth / 1.4) * outside * np.sqrt(share * asym)
        if quality > best:
            best = float(quality)
            repair = cut
            stats = dict(depth=depth, share=share, asym=asym, outside=outside)
    return silhouette, repair, best, stats
