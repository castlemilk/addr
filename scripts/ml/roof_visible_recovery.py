"""Photo-supported continuation, with independent saved-frame and whole-roof outputs."""

from dataclasses import dataclass

import numpy as np
from shapely import Polygon, box

from . import roof_eave_gaps as gaps
from . import roof_visible_eaves as lines


@dataclass
class Recovery:
    inside: Polygon
    trial: Polygon
    wide: Polygon
    geometry: Polygon
    fitted: Polygon
    review: dict


def overlap(p, q, others):
    added = q - p
    return any(added.intersection(s).area > 1e-6 for s in others)


def recover(p, original, rgb, g, pixels, bridge, *, frame=None, neighbours=()):
    """Native pixel space. Original is the prior, protected whole-roof draft.
    A new outer shell is for photo review only. Never clip it into the saved result.
    """
    if (
        not np.isfinite(g)
        or g <= 0
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or any(u.is_empty or not u.is_valid for u in (p, original))
        or (frame is not None and (frame.is_empty or not frame.is_valid))
        or (p - original).area > 1e-5
    ):
        raise ValueError("Invalid local frame or unsupported parent")
    neighbours = list(neighbours)
    regressor, cutoff = bridge
    choices = gaps.proposals(p, g)
    feats = gaps.evidence(choices, rgb, g, pixels)
    ratings = regressor.predict(feats) if choices else []
    trial, i = gaps.select(p, choices, ratings, cutoff, frame)
    report = dict(
        options=len(choices),
        score=None if i is None else float(ratings[i]),
        status="unchanged",
        view="original",
    )
    inside = p
    if i is not None:
        c = choices[i]
        # Keep clean square returns and reject bridges skew to the long axis.
        if c.support[10] or c.support[3] > np.deg2rad(10):
            report["status"] = "possible step"
        elif overlap(p, trial, neighbours):
            report["status"] = "other outline"
        else:
            inside = trial
            report["status"] = "continued"
    wide = geometry = fitted = original
    fit = lines.fit(original, rgb, g, pixels)
    if fit:
        geometry, fitted = fit.geometry, fit.photo
        report.update(
            rotation=fit.rotation,
            shifts=fit.shifts,
            strength=fit.strength,
            samples=fit.samples,
            obstruction=fit.occultation,
        )
        # Do not replace an intact or unresolved crop with an unconstrained box.
        if (original - p).area * g * g > 0.01:
            report["view"] = "insufficient support"
            if (
                box(1, 1, rgb.shape[1] - 1, rgb.shape[0] - 1).covers(fitted)
                and min(fit.strength) >= 0.33
                and np.mean(fit.strength) >= 0.48
                and not overlap(p, fitted, neighbours)
            ):
                wide = fitted
                report["view"] = "fitted extension"
    return Recovery(inside, trial, wide, geometry, fitted, report)
