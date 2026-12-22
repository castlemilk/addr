"""Experimental same-lot roof assembly corroborated by two independent detectors."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .roof_surface import _pixels
from .scene_evaluation import polygon


def supported_attachments(primary, buildings, dino, lot, image, frame):
    """Join only sections directly attached to the primary. Keep both exterior outlines and original holes."""
    if primary is None:
        return None, []
    main = polygon(primary)
    frame = np.asarray(frame)
    mpp = np.linalg.svd(frame[:2], compute_uv=False).max()
    area_px = abs(np.linalg.det(frame[:2]))
    witnesses = [polygon(obj) for obj in dino]
    witnesses = [p for p in witnesses if p is not None and p.intersection(main).area >= .8 * main.area]
    if not witnesses:
        return primary, [{'decision': 'no_independent_whole_roof'}]
    pieces, audit = [main], []
    openings = [Polygon(h) for h in main.interiors]
    for obj in buildings:
        part = polygon(obj)
        if obj['id'] == primary['id'] or part is None or part.intersection(lot).area < .85 * part.area:
            continue
        if (part.area * area_px < 6 or part.area > .5 * main.area or
                part.intersection(main).area > .35 * part.area or part.distance(main) * mpp > .35):
            continue
        # A real opening is occupied by neither the existing roof nor a new wing.
        part_openings = [Polygon(h) for h in part.interiors]
        if (any(h.intersection(part).area > 1e-6 for h in openings)
                or any(h.intersection(p).area > 1e-6 for h in part_openings for p in pieces)):
            audit.append({'part_id': obj['id'], 'decision': 'opening_conflict'})
            continue
        witness = max(witnesses, key=lambda w: w.intersection(part).area)
        support = witness.intersection(part).area / part.area
        near = .50 / mpp
        adjacent = min(main.boundary.intersection(part.buffer(near)).length,
                       part.boundary.intersection(main.buffer(near)).length) * mpp
        evidence = {'part_id': obj['id'], 'main_support': witness.intersection(main).area / main.area,
                    'part_support': support, 'contact_m': float(adjacent), 'gap_m': float(part.distance(main) * mpp)}
        if support < .80 or adjacent < 1.5:
            audit.append({**evidence, 'decision': 'insufficient_joint_support'})
            continue
        seam = main.buffer(near).intersection(part.buffer(near))
        samples = [_pixels(p.intersection(seam.buffer(.6 / mpp)), image) for p in (main, part)]
        if min(map(len, samples)) < 8:
            audit.append({**evidence, 'decision': 'insufficient_material_pixels'})
            continue
        a, b = (np.median(p, axis=0) for p in samples)
        chroma = float(np.linalg.norm((a-a.mean()) - (b-b.mean())))
        light = float(abs(a.mean() - b.mean()))
        evidence.update(chroma_difference=chroma, brightness_difference=light)
        # Same material tolerances as the production overlap-only roof assembler.
        if chroma > 16 or light > 45:
            audit.append({**evidence, 'decision': 'different_material'})
            continue
        adjacent_pieces = main.union(part)
        closing = adjacent_pieces.buffer(near / 2, join_style='mitre').buffer(-near / 2, join_style='mitre')
        bridge = closing.difference(adjacent_pieces).intersection(seam).intersection(witness).intersection(lot)
        for opening in [*openings, *part_openings]:
            bridge = bridge.difference(opening)
        evidence['bridge_m2'] = float(bridge.area * area_px)
        joined = adjacent_pieces.union(bridge)
        if joined.geom_type != 'Polygon' or not joined.is_valid or evidence['bridge_m2'] > 1.25:
            audit.append({**evidence, 'decision': 'no_bounded_continuous_join'})
            continue
        pieces.extend([part, bridge])
        openings.extend(part_openings)
        audit.append({**evidence, 'decision': 'joined'})
    if len(pieces) == 1:
        return primary, audit
    result = unary_union(pieces)
    if result.geom_type != 'Polygon' or not result.is_valid:
        return primary, [*audit, {'decision': 'invalid_assembly'}]
    return {**primary, 'ring': list(result.exterior.coords)[:-1],
            'holes': [list(h.coords)[:-1] for h in result.interiors]}, audit
