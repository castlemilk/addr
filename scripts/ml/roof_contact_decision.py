"""Learn when to draw a first choice. Keep evidence and geometry checks separate."""

import numpy as np
from shapely import Polygon

from .roof_lower_selection import draw


def design(x, h=None):
    # Use ranked colour, shape, texture and margin to alternatives. Do not
    # veto an extension just because two older heads prefer different returns.
    return x[..., :31] if h is None else np.concatenate((h, x[..., :31]), axis=-1)


def predict(x, w):
    z = (x - w_array(w, "mean")) / w_array(w, "scale")
    return np.clip(z, -4, 4) @ w_array(w, "coefficient") + w["bias"]


def w_array(w, key):
    return np.asarray(w[key], dtype=float)


def eligible(x, h=None):
    # In the photo-only route require a broad contact. On a surface grid
    # look for elevation away from the building and no intervening trough.
    if h is None:
        return (x[..., 15] >= 20) & (x[..., 16] >= 8) & (x[..., 21] <= 0.72)
    return (
        (x[..., 15] >= 16)
        & (x[..., 21] <= 0.72)
        & (h[..., 3] > 0.60)
        & (h[..., 19] < 0.3)
        & (h[..., 23] > 1.6)
        & (h[..., 36] > 0.5)
        & (h[..., 37] > 0.75)  # the proposed plane sits below the main eave
        & (h[..., 44] >= 0.75)  # coherent surface within 50 cm
        & (h[..., 51] >= 0.65)  # same columns show both a step and an outer drop
    )


def decide(p, edge, ring, j, g, prior, x, h, model, *, clearance, complete, seams=()):
    # A known clearance is a minimum distance to *any other* mapped roof.
    # Incomplete inventories can still show a ranked proposal for review.
    if h is not None and not np.isfinite(h).all():
        h = None
    kind = "surface" if h is not None else "photo"
    w = model[kind]
    score = float(predict(design(x, h), w))
    result = dict(source=kind, score=score, pick=prior, action="retain" if prior else "review")
    if prior:
        # Do not apply the height of a different candidate to an existing roof.
        same = "part" in prior and Polygon(prior["part"]).equals_exact(Polygon(ring), 1e-5)
        if h is not None and same and complete:
            if h[19] > 0.5 or (h[3] < 0.35 and (h[23] < 1.6 or h[8] < 0.5) and score < 1):
                result.update(pick=None, action="gap or ground")
        return result
    if not np.isfinite(score) or not np.isfinite(x).all() or not np.isfinite(g) or g <= 0:
        return dict(result, action="invalid evidence")
    if not complete:
        return dict(result, action="incomplete map")
    if (
        not np.isfinite(clearance)
        or clearance <= 1.25
        or any(Polygon(ring).intersects(s) for s in seams)
    ):
        return dict(result, action="neighbour")
    if not eligible(x, h):
        return dict(result, action="weak contact")
    if x[19] < w["span"] or score < w["threshold"]:
        return result
    shape = draw(p, edge, ring)
    if shape is None:
        return dict(result, action="invalid contact")
    return dict(
        result,
        action="draw",
        pick=dict(
            index=j,
            score=score,
            outline=list(shape.exterior.coords),
            part=list(Polygon(ring).exterior.coords),
            review=True,
            level="unverified",
        ),
    )
