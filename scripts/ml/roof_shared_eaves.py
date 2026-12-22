"""Compare a pair of touching map parts against one visible roof, for display only.

IDs and the internal mapped boundary remain separate. This is deliberately not
a footprint proposal. A photo cannot establish ownership or a shared roof level.
"""

import numpy as np
from shapely import LineString, Polygon

from . import roof_eave_routing as alignment


def joined_side(p, q, g):
    if not 0.70 <= q.area / p.area <= 1 / 0.70:
        return None
    if p.distance(q) * g > 0.10 or p.intersection(q).area * g * g > 0.20:
        return None

    # Touch over a whole side of both parts. Reject corner contacts, staggered
    # buildings and infill across a real setback.
    def side(a, b):
        xy = np.asarray(a.simplify(0.075 / g).exterior.coords)
        if len(xy) != 5:
            return None
        edges = [LineString([x, y]) for x, y in zip(xy[:-1], xy[1:], strict=True)]
        return next(
            (
                e
                for e in edges
                if e.length * g >= 3
                and e.difference(b.boundary.buffer(0.15 / g)).length * g <= 0.22
            ),
            None,
        )

    left = side(p, q)
    right = side(q, p)
    if left is None or right is None or left.hausdorff_distance(right) * g > 0.22:
        return None
    return left


def compare(p, near, rgb, g):
    """Return a candidate *view*, never a merged geometry for the map."""

    def hold(reason):
        return dict(status="separate", reason=reason, envelope=None)

    if near is None or not alignment.valid_photo(rgb, g):
        return hold("missing context")
    near = list(near)
    if (
        not isinstance(p, Polygon)
        or p.interiors
        or any(
            x is None
            or x.is_empty
            or not x.is_valid
            or x.geom_type not in ("Polygon", "MultiPolygon")
            for x in [p, *near]
        )
    ):
        return hold("invalid map")
    options = []
    for idx, q in enumerate(near):
        if q.geom_type != "Polygon" or q.interiors:
            continue
        seam = joined_side(p, q, g)
        if seam is None:
            continue
        both = p.union(q)
        rect = both.minimum_rotated_rectangle
        if both.area < 0.98 * rect.area or rect.difference(both).area * g * g > 0.5:
            continue
        options.append((idx, seam, rect, both))
    if len(options) != 1:
        return hold("ambiguous contacts" if options else "no paired returns")
    i, seam, rect, both = options[0]
    # Only assess the perimeter here. Retain the exact outlines of both parts
    # separately for review, even when the simplified roof has four clean edges.
    gap = rect.difference(both)
    if any(q.intersection(gap).area * g * g > 0.01 for j, q in enumerate(near) if j != i):
        return hold("other mapped roof in gap")
    frame = alignment.photo.outline(rect, g)
    xy = frame[0]
    if (np.minimum(xy, np.array(rgb.shape[1::-1]) - 1 - xy) * g < 0.6).any():
        return hold("clipped perimeter")
    fit = alignment.assess_at(frame, rgb, g, np.zeros(2))
    if fit["sides"] < 3 or fit["support"] < 0.35:
        return hold("weak outer edges")
    return dict(
        status="compare",
        reason="check visible roof across two records",
        envelope=xy.tolist(),
        partner=i,
        seam=list(map(list, seam.coords)),
        support=round(float(fit["support"]), 4),
        sides=int(fit["sides"]),
    )
