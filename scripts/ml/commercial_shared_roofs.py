"""Match registered lots to independently traced commercial roofs in one image frame."""

from itertools import combinations

from shapely.geometry import box
from shapely.ops import unary_union


def allocate_portions(roofs, lots, width, height):
    """Return each unambiguous lot intersection and the unallocated part of each roof.

    Inputs are keyed by physical roof and registered lot. Coordinates are native pixels.
    A lot touching an edge has no area on that roof. A lot spanning multiple roofs needs
    an explicit review. Exclusive use of canopies and internal leases are separate questions.
    """
    frame = box(0, 0, width, height)
    tolerance = 1e-6  # square source pixels, for numerical seams only
    if not roofs or not lots:
        raise ValueError("Expected both physical roofs and registered lots")
    for key, outline in [*roofs.items(), *lots.items()]:
        if (
            outline.geom_type not in ("Polygon", "MultiPolygon")
            or outline.is_empty
            or not outline.is_valid
            or outline.area <= tolerance
            or not frame.covers(outline)
        ):
            raise ValueError(f"Incomplete or invalid source polygon for {key}")
    for layer in (roofs, lots):
        for (left_id, left), (right_id, right) in combinations(layer.items(), 2):
            if left.intersection(right).area > tolerance:
                raise ValueError(f"Overlapping source polygons {left_id} and {right_id}")
    assigned, unresolved = {}, {}
    for lot_id, lot in lots.items():
        hits = {key: roof.intersection(lot) for key, roof in roofs.items()}
        hits = {key: geom for key, geom in hits.items() if geom.area > tolerance}
        if len(hits) != 1:
            unresolved[lot_id] = sorted(hits)
            continue
        roof_id, portion = next(iter(hits.items()))
        if portion.geom_type not in ("Polygon", "MultiPolygon") or not portion.is_valid:
            raise ValueError(f"Invalid roof portion for {lot_id}")
        assigned[lot_id] = roof_id, portion
    remainder = {}
    for key, roof in roofs.items():
        parts = [p for group, p in assigned.values() if group == key]
        remainder[key] = roof.difference(unary_union(parts))
        if abs(roof.area - remainder[key].area - sum(p.area for p in parts)) > tolerance:
            raise ValueError(f"Allocated and unallocated areas do not add up for {key}")
    return assigned, unresolved, remainder
