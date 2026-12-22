"""Safe local preview of the frozen cover experiment. Never promote a proposal."""

import numpy as np

from .. import roof_cover_contact as trial


def propose(p, rgb, g, models, **kw):
    """Require an explicit raster transform. An unknown origin is not grid (0, 0)."""
    origin = kw.get("origin")
    step = kw.get("spacing", 0.5)
    try:
        offset = np.asarray(origin, dtype=float)
        spacing = float(step)
        registered = (
            offset.shape == (2,)
            and np.isfinite(offset).all()
            and np.isfinite(spacing)
            and spacing > 0
        )
    except (ValueError, TypeError, OverflowError):
        registered = False
    if kw.get("surface") is None or not registered:
        for name in ("surface", "origin", "spacing", "mode"):
            kw.pop(name, None)
        return trial.parent.propose(p, rgb, g, models[0], **kw)
    return trial.propose(p, rgb, g, models, **dict(kw, origin=tuple(offset), spacing=spacing))
