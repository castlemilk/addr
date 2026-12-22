"""Review a rectangular lower section on both RGB and registered laser returns."""

import numpy as np
from shapely import Polygon

from . import roof_return_fit as ends
from .roof_eave_profiles import profiles
from .roof_section_relief import relief


def evidence(p, index, ring, rgb, g, surface, origin, spacing, trees, others, seams=()):
    """Measure on the final geometry. Reject any incursion by either version of the roof."""
    if others is None or surface is None or not np.isfinite(spacing) or spacing <= 0:
        return
    q = np.asarray(ring, dtype=float)
    if q.shape != (4, 2) or not np.isfinite(q).all() or ends.draw(p, index, q) is None:
        return

    def safe(z):
        shape = Polygon(z)
        return all(shape.distance(o) * g > 1.25 for o in others) and not any(
            shape.intersects(s) for s in seams
        )

    if not safe(q):
        return
    data = ends.profiles(rgb, surface, origin, spacing, q, g)
    if data is None:
        return
    x, valid = data
    if not valid[:, len(ends.SHIFTS) // 2].all() or not np.isfinite(x).all():
        return
    pred = ends.tree_predict(x.reshape(-1, x.shape[2]), trees).reshape(valid.shape)
    fit = ends.fit(p, index, q, g, x, valid, pred)
    if not fit or not safe(fit["ring"]):
        return
    z = fit["ring"]
    h = relief(surface, p, z, g, origin, spacing)
    s = profiles(surface, z, g, origin, spacing)
    if h is None or s is None or not np.isfinite(np.r_[h, s, fit["support"]]).all():
        return
    return dict(
        fit,
        seedClearance=min((p.distance(o) * g for o in others), default=1000.0),
        support=fit["support"].tolist(),
        h=h.tolist(),
        s=s.tolist(),
        clearance=min((Polygon(z).distance(o) * g for o in others), default=1000.0),
    )
