"""Check a newly drawn valley against nearby surviving valleys on the native aerial."""

import json

import numpy as np

from . import roof_line_continuity as continuity
from . import valley_endpoint_policy as policy

VERSION = "valley-endpoint-junctions-v34.2"
CARD = policy.CARD.with_name(VERSION + ".json")
digest = policy.field.parent.trial.digest


def registration():
    return dict(
        version=VERSION,
        parent=digest(policy.CARD),
        geometry=digest(__file__),
        evidence=digest(continuity.__file__),
    )


def registered():
    if json.loads(CARD.read_bytes()) != registration():
        raise ValueError("Valley junction model changed")
    return digest(CARD)


def shared_band(first, second, g):
    """Compare the two creases only where both are present, in metres."""
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    u, la = continuity.unit(a)
    v, lb = continuity.unit(b)
    dot = float(u @ v)
    if abs(dot) < np.cos(np.deg2rad(32)) or min(la, lb) * g < 1.5:
        return None
    if dot < 0:
        b, v = b[::-1], -v
    axis = (u + v) / np.linalg.norm(u + v)
    normal = continuity.perpendicular(axis)
    ax, bx = (a - a[0]) @ axis, (b - a[0]) @ axis
    left, right = max(ax.min(), bx.min()), min(ax.max(), bx.max())
    if (right - left) * g < max(1.2, 0.42 * g * min(la, lb)):
        return None
    along = left + (right - left) * np.array([0.12, 0.32, 0.5, 0.68, 0.88])
    aa = a[0] + ((along - ax[0]) / (ax[1] - ax[0]))[:, None] * (a[1] - a[0])
    bb = b[0] + ((along - bx[0]) / (bx[1] - bx[0]))[:, None] * (b[1] - b[0])
    gap = abs((aa - bb) @ normal) * g
    if gap.min() > 1 or gap[2] > 1.5 or gap.max() > 2.25:
        return None
    return aa, bb, normal


def conflict(image, roof, g, graph):
    valleys = [q for q in graph["lines"] if q["kind"] == "valley"]
    aerial = None
    for new in (q for q in valleys if q.get("source") == policy.field.VERSION):
        for prior in (q for q in valleys if q.get("source") != policy.field.VERSION):
            band = shared_band(new["points"], prior["points"], g)
            if band is None:
                continue
            if aerial is None:
                aerial = continuity.Aerial(image, roof, g)
            if not continuity.separated(aerial, band, graph["lines"], "valley"):
                a, b, n = band
                return dict(
                    proposal=new["id"],
                    neighbour=prior["id"],
                    points=new["points"],
                    separationM=round(float(abs((a[2] - b[2]) @ n) * g), 3),
                )
    return None


def finish(graph, check, checkpoint):
    return {
        **graph,
        "version": VERSION,
        "checkpointSha256": checkpoint,
        "endpointChecks": [check] if check else [],
    }


def predict(image, roof, g):
    checkpoint = registered()
    candidate = policy.predict(image, roof, g)
    check = conflict(image, roof, g, candidate)
    # Only one endpoint change is allowed per roof. Restore its entire preceding
    # graph, including the replaced valley and every face incident to that valley.
    graph = policy.field.parent.predict(image, roof, g) if check else candidate
    return finish(graph, check, checkpoint)
