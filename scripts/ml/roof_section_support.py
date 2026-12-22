"""Check the scale of a proposed new wing against known attached roofs."""

import numpy as np
from shapely.geometry import Polygon


def spans(rings, g):
    q = np.asarray(rings)
    width = np.linalg.norm(q[:, 3] - q[:, 0], axis=1) * g
    depth = np.linalg.norm(q[:, 1] - q[:, 0], axis=1) * g
    return np.column_stack((width, depth))


def scale(p, rings, g):
    size = spans(rings, g).prod(1)
    return np.column_stack([size, size / (p.area * g * g)])


def review(p, choice, a, others, g, policy, *, seams=()):
    """A small canopy is still a proposal. Never attach a new one solely on colour."""
    trial = choice.get("accepted")
    if not trial:
        return choice
    q = Polygon(trial["outline"])
    add = q.difference(p)
    if (
        not q.is_valid
        or p.difference(q).area > 1e-5
        or any(add.intersects(line) for line in seams)
        or any(add.intersection(b).area * g * g > 1e-6 for b in others)
    ):
        return dict(choice, accepted=None, decision="protected geometry")
    if "part" not in trial:
        return choice
    part = Polygon(trial["part"])
    # The existing stage may trim a side slightly. Re-check the actual drawn part.
    if not part.is_valid or any(part.distance(n) * g <= policy["margin"] for n in others):
        return dict(choice, accepted=None, decision="neighbour")
    j = trial["index"]
    _, _, confidence, appearance = a[j]
    sz = scale(p, [trial["part"][:4]], g)[0]

    def wait(reason):
        return dict(choice, accepted=None, decision=reason, held=trial)

    # Do not let one weak texture vote erase a previously verified large span.
    # This exception never selects a new extension. Retained proposals already
    # passed the preceding map, join and minimum independent vote checks.
    if choice["decision"] == "retained" and np.all(
        spans([trial["part"][:4]], g)[0] >= policy["large"]
    ):
        return choice
    if confidence < policy["rank"] or appearance < policy["appearance"]:
        return wait("weak independent vote")
    if choice["decision"] == "retained":
        if np.all(sz < policy["small"]):
            return wait("small cover")
    elif any(part.distance(n) * g <= 1.25 for n in others):
        # The 1.25 m colour strips must not be reading another mapped roof.
        return wait("neighbour in colour sample")
    elif np.any(sz < policy["supported"]):
        return wait("small relative to confirmed extensions")
    return choice
