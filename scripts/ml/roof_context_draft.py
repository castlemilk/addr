"""Wider-view proposals, always separate from the input outline. No storage writes."""

from dataclasses import dataclass

import numpy as np
from shapely import Polygon

from . import roof_eave_completion as rays
from . import roof_extent_repairs as repair


@dataclass
class Proposal:
    source: Polygon
    wider: Polygon
    reason: str


def protect(p, proposal, neighbours=()):
    if proposal.equals(p):
        return Proposal(p, p, "no supported extension")
    # Restore any existing points lost when straightening the proposed outer edge.
    q = p.union(proposal)
    if q.geom_type != "Polygon" or not q.is_valid or len(q.interiors) != len(p.interiors):
        return Proposal(p, p, "disconnected or changed opening")
    if (p - q).area > 1e-7:
        return Proposal(p, p, "would cut existing roof")
    extra = q - p
    if any(extra.intersection(other).area > 1e-6 for other in neighbours):
        return Proposal(p, p, "neighbour overlap")
    return Proposal(p, q, "review extension")


def draft(p, frame, rgb, g, field, neighbours=()):
    if (
        not p.is_valid
        or not frame.is_valid
        or p.is_empty
        or frame.is_empty
        or not np.isfinite(g)
        or g <= 0
        or field.shape[:2] != rgb.shape[:2]
        or not np.isfinite(field).all()
    ):
        raise ValueError("Incomplete photo evidence")
    q, _ = rays.complete(p, frame, rgb, g, field)
    return protect(p, q, neighbours)


def predict(network, p, frame, rgb, g, neighbours=()):
    """Native pixel coordinates. Pass the original projected review frame and a wider RGB capture."""
    field = repair.segment(network, [(p, rgb)])[0]
    return draft(p, frame, rgb, g, field, neighbours)
