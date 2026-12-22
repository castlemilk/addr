"""Resolve repeated observations before the occupancy check. Never infer identity from shape."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Observation:
    scene: str
    image: str
    objects: tuple[str, ...]

    def matches(self, other):
        return (
            bool(self.scene and self.image)
            and len(self.objects) == 1
            and bool(self.objects[0])
            and self == other
        )


def occupancy(uid, polygon, observations, registered):
    """An unresolved or multi-object overlap is a real obstacle to automatic growth."""
    kept = []
    aliases = []
    here = observations[uid]
    for key, shape in registered:
        if (
            here.matches(observations.get(key))
            and shape.is_valid
            and not shape.is_empty
            and min(polygon.area, shape.area) > 0
            and shape.intersection(polygon).area >= 0.90 * min(polygon.area, shape.area)
        ):
            aliases.append(key)
        else:
            kept.append(shape)
    return kept, aliases


def corroborate(p, q, g, trace, guide=None, assembly=False):
    """Only extend a projected footprint. A surface boundary is never reassigned."""
    if assembly or p.interiors or q.interiors or not q.is_valid:
        return False, "protected"
    added = q.difference(p)
    if (
        not (np.isfinite(g) and g > 0 and added.area * g * g > 0.01)
        or p.difference(q).area * g * g > 0.01
    ):
        return False, "would cut"
    if (
        guide is not None
        and guide.is_valid
        and guide.intersection(added).area >= 0.8 * added.area
    ):
        return True, "original detector"
    support = trace.get("support", [])
    if (
        len(support) == 7
        and np.isfinite(support).all()
        and support[0] < 0.15
        and min(support[-3:]) >= 0.75
    ):
        return True, "both ends and middle"
    return False, "needs more evidence"
