"""Reject implausible height jumps and check partial-width covers using their own span."""

from . import roof_contact_decision as gate


def compatible(x, h, limits):
    return h[..., 37] <= x[..., 17] * limits["dropPerMetre"]


def partial(x, h, limits):
    return (
        gate.eligible(x, h)
        & compatible(x, h, limits)
        & (x[..., 19] >= 0.5)
        & (x[..., 17] >= limits["depth"])
        & (x[..., 18] >= limits["aspect"])
        & (h[..., 51] >= 0.75)
    )


def decide(p, edge, ring, j, g, prior, x, h, model, *, clearance, complete, seams=()):
    args = (p, edge, ring, j, g, prior, x, h)
    keys = dict(clearance=clearance, complete=complete, seams=seams)
    old = gate.decide(*args, model, **keys)
    if (
        prior
        or old["source"] != "surface"
        or "limits" not in model
        or old["action"] not in ("draw", "review")
    ):
        return old
    limits = model["limits"]
    if not compatible(x, h, limits):
        return dict(old, pick=None, action="unsupported height change")
    if old["pick"] or not partial(x, h, limits):
        return old
    # Repeat all clearance, seam and topology checks on the selected rectangle.
    extra = dict(model, surface=dict(model["surface"], span=0.5, threshold=limits["threshold"]))
    return gate.decide(*args, extra, **keys)
