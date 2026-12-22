"""Decide on one whole contour. Keep the full footprint independent of any surface assignment."""

import numpy as np

from .roof_connected_choices import structural
from .roof_surface_repair import partition


def hazard(p, q, g, frame=None, neighbours=()):
    if not np.isfinite(g) or g <= 0:
        raise ValueError("Scale")
    if (
        q is None
        or q.is_empty
        or q.geom_type != "Polygon"
        or not q.is_valid
        or len(p.interiors) != len(q.interiors)
    ):
        return "invalid topology"
    new = q - p
    if any((new & n).area * g * g > 0.01 for n in neighbours):
        return "neighbour"
    if frame is not None and (new - frame).area * g * g > 0.02:
        return "wider view"
    return ""


def coupled(p, q, native, g, axes):
    """Only replace a highly angular chain when the photo and the mask both locate the return."""
    if native is None or q is None or p.interiors or axes[3] < 0.55:
        return False
    old = structural(p, g)
    new = structural(q, g)
    # Demand substantial drift along several long edges and a multi-return replacement.
    if old[10] < 3 or old[5] < old[1] / 3 or old[3] > 0.90 or new[2] < 8 or new[3] < 0.995:
        return False
    if not 0.70 < q.area / p.area < 1.25 or (p & q).area / (p | q).area < 0.68:
        return False
    common = (native & q).area / (native | q).area
    if common < 0.75:
        return False
    # A new line across an existing square wing is a removal, even if its net area is small.
    removed = p - q
    if removed.area * g * g < 1.0 or (removed - native).area < 0.30 * removed.area:
        return False
    # Reject an apparent corner gain obtained simply by flattening curved fabric or an arc.
    return bool(new[7] > 0.45 and (q - p).area < 0.12 * p.area)


def route(r, b, pair, config, frame=None, neighbours=()):
    p, g = r["p"], r["g"]

    def valid(q):
        return not hazard(p, q, g, frame, neighbours)

    whole, levels = pair
    candidates = {k: q for k, q, _ in r["options"] + b["choices"]}
    keep = ("hold", p, 0.0)
    winner = next((item for item in whole if valid(item[1])), keep)
    name, top, rating = winner

    def accepted(cfg, offer, setting="chosen"):
        return offer[1] if offer[2] >= cfg[setting]["cutoff"] else p

    calibrated = accepted(config["full"], winner)
    review = accepted(config["full"], winner, "review")
    q = candidates.get("cover")
    native = candidates.get("native")
    use = coupled(p, q, native, g, r["info"]["axes"]) and valid(q)
    result = q if use else calibrated
    tag = "linked eaves" if use else name if calibrated is not p else "hold"
    best = levels[0] if levels else keep
    high = accepted(config["upper"], best)
    highReview = accepted(config["upper"], best, "review")
    main, lower = partition(result, high if high is not p else None)
    # Unordered seam for inspection. A rectangle in the picture can be a lower wing.
    rect = b["rectangle"]
    if rect is not None:
        rect = rect.intersection(result)
    if (
        rect is None
        or rect.geom_type != "Polygon"
        or not rect.is_valid
        or not 0.12 * result.area < rect.area < 0.88 * result.area
    ):
        rect = result
    shapes = dict(
        before=p,
        calibrated=calibrated,
        review=review,
        first=top,
        after=result,
        **{
            k: candidates.get(k, p)
            for k in ["registered", "native", "joint", "cover", "geometry"]
        },
    )
    return dict(
        shapes=shapes,
        upper=dict(before=p, after=high, review=highReview, first=best[1]),
        main=main,
        lower=lower,
        seam=rect,
        status=tag,
        first=name,
        firstScore=rating,
        levelScore=best[2],
        levelChoice=best[0],
        caution=hazard(p, q, g, frame, neighbours) if q is not None else "no proposal",
    )
