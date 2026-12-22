"""Optional angular correction for lower roofs. Never create an attachment."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import roof_oblique_eaves as edges
from . import roof_return_detector as previous
from .training.reserve_oblique_roofs import DEST, OUT, digest, read


def features(items):
    z = np.array([r["stats"] for r in items])
    spread = np.array([r["dev"] for r in items])
    signal = z[:, :, 0] - 0.12 * spread
    return np.column_stack(
        [
            signal.mean(1),
            signal.min(1),
            signal[:, 2],
            z[:, :, 1:4].mean(1),
            1 - z[:, :, 4].mean(1),
            z[:, :, 5:].mean(1),
            z[:, :, 1].min(1),
            z[:, 2, 5],
            z[:, :2, 5].max(1),
            z[:, :, 6].min(1),
            1 - spread.mean(1),
        ]
    )


def rank(items, w):
    # Evaluate both return lines and the common front as one geometry.
    x = features(items)
    z = np.array([a["stats"] for a in items])
    ok = np.array([a["ok"] for a in items])
    angles = np.abs([a["angle"] for a in items])
    support = x @ np.array(w["weights"])
    parallel = np.flatnonzero(angles == 0)
    if len(parallel) != 2:
        return
    j = parallel[1]
    allowed = (
        ok
        & (z[:, :, 0].min(1) >= 0.25)
        & (z[:, :, 4].max(1) < 0.30)
        & (z[:, :2, 5].max(1) > 0.27)
        & (z[:, 2, 5] > 0.35)
        & (z[:, :, 6].mean(1) > 0.42)
    )
    # Small apparent skews may be pixel registration. Keep the original in a tie.
    allowed[0] = False
    alt = np.where((angles >= 6) & allowed, support, -10.0)
    k = int(np.argmax(alt))
    if alt[k] <= max(support[j], support[0]) + w["rotate"]:
        return
    if not allowed[k] or support[k] - support[0] < w["gain"] or support[k] < w["min"]:
        return
    improves = z[k, :, 0] - z[0, :, 0]
    if min(improves) < -0.14 or (improves > 0.04).sum() < 2:
        return
    return k


def uncertain_front(observation):
    """A green, reversed material edge with weak relief can be a shadow.
    Only quarantine a new automatic completion. A prior reviewed attachment
    and a surface with a clear height drop always keep their existing status.
    """
    front = observation["stats"][2]
    return front[4] > 1 / 3 and front[7] < 0 and front[5] < 0.65 and front[0] < 0.35


def correct(p, edge, before, obs, weights):
    """Use exactly the same final check in frozen replay and live inference."""
    if not obs:
        return before
    slot = "pick" if before.get("pick") else "separate"
    item = before.get(slot)
    if not item or before.get("source") != "measured" or before.get("endScore") is None:
        return before
    if not np.allclose(np.asarray(item["part"])[:4], obs[0]["ring"], atol=1e-5, rtol=0):
        raise ValueError("Different garage")
    k = rank(obs, weights)
    if k is None:
        if slot == "pick" and before.get("action") == "complete" and uncertain_front(obs[0]):
            return dict(
                before,
                pick=None,
                action="review cover",
                separate=dict(part=item["part"], level="unverified", review=True),
                draft=item,
                hold="unconfirmed outer eave",
            )
        return before
    row = obs[k]
    q = np.array(row["ring"])
    full = edges.draw(p, edge, q)
    if full is None:
        return before
    part = Polygon(q)
    change = dict(item, part=list(part.exterior.coords), eaveAngle=row["angle"], review=True)
    if slot == "pick":
        change.update(outline=list(full.exterior.coords))
    updated = dict(before, **{slot: change})
    if "shift" in updated:
        updated["previousShift"] = updated.pop("shift")
    return updated


def versions():
    return {
        k.name: digest(k)
        for k in (
            Path(__file__),
            Path(edges.__file__),
            DEST / "model.json",
            Path(previous.__file__),
        )
    }


def load(device="cpu"):
    w = read(OUT / "model.json")
    if w["versions"] != versions():
        raise ValueError("Stale angular correction")
    return previous.load(device), w


def propose(p, rgb, g, models, **context):
    parent, w = models
    if context.get("neighbours") is not None:
        context["neighbours"] = tuple(context["neighbours"])
    context["seams"] = tuple(context.get("seams", ()))
    result = previous.propose(p, rgb, g, parent, **context)
    if (
        not result
        or result.get("source") != "measured"
        or context.get("surface") is None
        or context.get("neighbours") is None
        or context.get("incomplete")
        or context.get("protected")
        or context.get("scope", "footprint") != "footprint"
    ):
        return result
    if result.get("endScore") is None:
        return result
    item = result.get("accepted") or result.get("separate")
    if not item or "part" not in item:
        return result
    q = np.asarray(item["part"][:4])
    edge = next(
        (i for i in range(len(p.exterior.coords) - 1) if edges.draw(p, i, q) is not None), None
    )
    if edge is None:
        return result
    obs = edges.observe(
        p,
        edge,
        q,
        rgb,
        g,
        **{
            k: context[k]
            for k in ("surface", "neighbours", "origin", "spacing", "seams")
            if k in context
        },
    )
    old = dict(result, action=result["decision"], pick=result.get("accepted"))
    new = correct(p, edge, old, obs, w)
    if new is old:
        return result
    new["accepted"] = new.pop("pick")
    new["decision"] = new.pop("action")
    return new
