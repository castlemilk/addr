"""Use the unaffected eaves and the aerial to check tilt in a selected step."""

import numpy as np
from shapely.geometry import Polygon

from .roof_association import in_frame
from .roof_level_support import axes, mag
from .roof_step_chain import frame


def drift(q, lines, g):
    # Exclude the starting line and both partially edited adjacent walls.
    edges = np.diff(q[2:], axis=0)
    lengths = mag(edges)
    if len(edges) < 2 or min(lengths) < 1.0e-6:
        return
    angles = np.angle((edges[:, 0] + 1j * edges[:, 1]) ** 4) / 4
    order = np.argsort(angles)
    angle = angles[order[np.searchsorted(lengths[order].cumsum(), lengths.sum() / 2)]]
    close = abs(angles - angle) < 0.018
    if close.sum() < 2 or lengths[close].sum() < 0.66 * lengths.sum():
        return
    slope = np.tan(angle)
    if abs(slope) > 0.065 or abs(slope * q[1, 0]) < g:
        return
    visual = axes(lines, Polygon(q).bounds)
    if visual is None or abs(visual[0, 1] - np.sin(angle)) > 0.018 or slope * visual[0, 1] <= 0:
        return
    return float(slope)


def tilt_options(ring, poly, lines, g, rgb, evidence):
    """Compute one displacement field for a three-run replacement.

    Project the two changed endpoints along their original walls. Project
    the new eave corners onto the dominant axis with a bounded uncertainty
    allowance. All other vertices must stay identical.
    """
    # Consecutive measured fascia segments take precedence over a prior
    # inferred from the rest of the roof. The wing can have another bearing.
    if evidence.get("continuous"):
        return
    pts = np.array(poly.exterior.coords[:-1])
    if len(pts) != len(ring) + 4:
        return
    for i in range(len(ring)):
        a = np.roll(ring, -i, axis=0)
        if np.allclose(a[2:], pts[6:], rtol=0, atol=1.0e-5):
            break
    else:
        return
    q, basis = frame(a, g)
    slope = drift(q, (lines - a[0]) @ basis.T * g, g)
    if slope is None:
        return
    local = (pts[:6] - a[0]) @ basis.T * g
    if np.max(abs(np.diff(local, axis=0)[::2, 1])) > 0.06:
        return
    width = q[1, 0]
    side = q[[-1, 2]] - q[[0, 1]]
    if min(abs(side[:, 1])) < 0.5:
        return
    # Bound the movement to three image pixels, even on long commercial eaves.
    allowance = min(3 * g, 0.45)
    slope = np.clip(slope, -allowance / width, allowance / width)
    # Correct only a tilt that cuts deeper towards the recessed end. The
    # opposite sign would extend a new wing into unverified space.
    if (local[5, 1] - local[0, 1]) * slope >= 0:
        return
    for factor in (0.0, 0.5, 1.0):
        candidate = pts.copy()
        new = local.copy()
        delta = slope * (local[:, 0] - width / 2) - factor * abs(slope * width / 2)
        # Keep extensions at their measured extent. Adjust only cuts.
        delta = np.clip(delta, -np.maximum(0, local[:, 1]), 0)
        new[:, 1] += delta
        if np.min(np.sign(np.diff(local[:, 1])[1::2]) * np.diff(new[:, 1])[1::2]) < 0.22:
            continue
        new[[0, 5], 0] += delta[[0, 5]] * side[:, 0] / side[:, 1]
        if min(np.diff(new[:, 0])[::2]) < 0.55:
            continue
        if (np.sign(side[:, 1]) * (q[[-1, 2], 1] - new[[0, 5], 1]) < max(0.3, 2 * g)).any():
            continue
        candidate[:6] = new @ basis / g + a[0]
        proposal = Polygon(candidate)
        if not (proposal.is_valid and in_frame(candidate, rgb)) or proposal.interiors:
            continue
        if proposal.symmetric_difference(poly).area > poly.area * 0.04:
            continue
        yield (
            factor,
            proposal,
            dict(driftM=float(width * slope), allowanceM=float(factor * abs(width * slope / 2))),
        )
