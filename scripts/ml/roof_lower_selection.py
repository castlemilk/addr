"""Select a lower roof section as a distinct review surface. Source pixel coordinates."""

import numpy as np
from shapely.geometry import Polygon

from . import roof_lower_sections as roof
from .roof_level_support import segments
from .training.select_patch_support import infer

HEADS = ("extent", "part", "rank", "surface", "coverage")


def combine(x):
    e, p, r, s, c = x
    return {
        "original": np.cbrt(e * p * r),
        "expanded": np.sqrt(s * c),
        "joint": (e * p * r * s * c) ** 0.2,
        "conservative": np.sqrt(np.minimum(s, p) * np.minimum(e, c)),
        "agreement": (e * p * s * c) ** 0.25,
    }


def rank(x, model):
    return combine([infer(x, model["trees"][k]) for k in HEADS])[model["method"]]


def draw(p, index, q):
    """Splice along the measured contact. A union alone can disconnect on rounding."""
    if p.geom_type != "Polygon" or p.interiors or p.is_empty or not p.is_valid:
        return
    pts = np.asarray(p.exterior.coords[:-1])
    if not p.exterior.is_ccw:
        pts = pts[::-1]
    if not 0 <= index < len(pts):
        return
    z = np.roll(pts, -index, axis=0)
    q = np.asarray(q)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        return
    section = Polygon(q)
    if not section.is_valid or not section.area:
        return
    contact = z[1] - z[0]
    u = contact / np.linalg.norm(contact)
    px = (q - z[0]) @ u
    py = (q - z[0]) @ (u[::-1] * [1, -1])
    if (
        np.max(np.abs(py[[0, -1]])) > 1e-6
        or min(py[1:3]) <= 0
        or px[0] < -1e-6
        or px[-1] > np.linalg.norm(contact) + 1e-6
        or px[0] >= px[-1]
    ):
        return
    path = np.vstack([z[:1], q, z[1:]])
    full = Polygon(path[np.linalg.norm(path - np.roll(path, 1, axis=0), axis=1) > 1e-7])
    if (
        not full.is_valid
        or p.difference(full).area > 1e-5
        or abs(full.area - p.area - section.area) > 1e-5
        or section.difference(full).area > 1e-5
    ):
        return
    return full


def decide(p, edges, rings, z, g, model, *, neighbours=None, seams=()):
    """Require map clearance when supplied. None means unknown, [] means surveyed clear."""
    if len(z) == 0 or not np.isfinite(z).all():
        return
    j = int(z.argmax())
    score = float(z[j])
    info = dict(score=score, index=j)
    threshold = model["aerial"] if neighbours is None else model["mapped"]
    if score <= threshold:
        return
    q = rings[j]
    new = draw(p, edges[j], q)
    if new is None:
        return dict(**info, deferred="invalid contact")
    piece = Polygon(q)
    if any(piece.intersects(line) for line in seams):
        return dict(**info, deferred="shared boundary")
    if neighbours is not None and any(
        piece.distance(other) * g <= model["clearance"] for other in neighbours
    ):
        return dict(**info, deferred="neighbour")
    return dict(
        **info,
        outline=list(new.exterior.coords),
        part=list(piece.exterior.coords),
        review=True,
        level="unverified",
    )


def propose(p, rgb, g, model, *, neighbours=None, seams=(), scope="footprint", protected=False):
    if (
        protected
        or scope != "footprint"
        or not np.isfinite(g)
        or g <= 0
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
    ):
        return
    lines = segments(rgb, g)
    cs = roof.offers(p, rgb, g, lines)
    if not cs:
        return
    z = rank(roof.features(rgb, g, cs, lines), model)
    return decide(
        p,
        [i for i, _, _ in cs],
        [q for _, q, _ in cs],
        z,
        g,
        model,
        neighbours=neighbours,
        seams=seams,
    )
