"""Identify existing and newly introduced mapped overlap on the submitted grid.

This check has no authority to trim, approve or join an outline. Some records
are distinct roof levels. Area newly occupied is measured before any subtraction
of area relinquished on another side.
"""

import math
from collections import defaultdict

from shapely import Polygon, get_parts, union_all


def related(drawings):
    """Keep unit boundaries separate when multiple targets share a larger map record.

    A candidate merits a joint review only. This does not infer legal boundaries.
    Multiple drawings of one building are one vote. A shared line has zero area.
    """
    groups = defaultdict(set)
    for uid, footprint, others in drawings:
        for other_id, other in others:
            if uid != other_id and other.intersection(footprint).area > 0.5 * footprint.area:
                groups[other_id].add(uid)
    return {k: sorted(v) for k, v in groups.items() if len(v) > 1}


def inspect(outline, proposed, neighbours, g):
    if not math.isfinite(g) or g <= 0:
        raise ValueError("Invalid ground scale")
    if neighbours is None:
        return {"status": "unknown", "before": None, "after": None, "added": None, "rings": []}
    p = Polygon(outline)
    q = p if proposed is None else Polygon(proposed)
    if not all(x.is_valid and x.area > 0 for x in (p, q)):
        raise ValueError("Invalid proposed or starting footprint")
    # Union first. A stack of roof levels is still only one disputed area.
    nearby = union_all([b for b in neighbours if b.intersects(p) or b.intersects(q)])
    original = p.intersection(nearby)
    final = q.intersection(nearby)
    # Compute on polygons first. A contact can also contain points and lines.
    added = q.difference(p).intersection(nearby)
    if added.area * g * g > 0.01:
        status = "new overlap"
    elif original.area * g * g > 1:
        status = "existing overlap"
    else:
        status = "no substantial conflict"
    rings = []
    for poly in get_parts(p.union(q).intersection(nearby)):
        if poly.geom_type == "Polygon" and poly.area * g * g > 0.01:
            rings.append([list(r.coords) for r in (poly.exterior, *poly.interiors)])
    return {
        "status": status,
        "before": round(original.area * g * g, 4),
        "after": round(final.area * g * g, 4),
        "added": round(added.area * g * g, 4),
        "rings": rings,
    }
