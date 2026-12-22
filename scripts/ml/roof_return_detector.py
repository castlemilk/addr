"""Optional footprint detector. Require a connected lower plane and clear space at both ends."""

from pathlib import Path

import numpy as np

from . import roof_return_evidence as ev
from . import roof_return_fit as ends
from . import roof_student_guard as previous
from .training.reserve_lower_ends import DEST, PREVIOUS, digest, read


def features(p, g, f):
    # Simultaneous closure under the three eaves, not three independent votes for attachment.
    h, z = (np.asarray(f[k]) for k in ("h", "support"))
    width, depth, ratio, size = z[-4:]
    u = np.asarray(f["ring"][3]) - np.asarray(f["ring"][0])
    whole = np.ptp(np.asarray(p.exterior.coords) @ (u / np.linalg.norm(u))) * g
    # Convex hulls with parallel sides can have zero terms during GEOS rotation.
    with np.errstate(invalid="ignore", divide="ignore"):
        envelope = p.minimum_rotated_rectangle.area
    compact = p.area / envelope if np.isfinite(envelope) and envelope > 0 else 0.0
    span = width / whole
    rel = size / (p.area * g * g)
    return np.r_[
        span,
        rel,
        width,
        depth,
        width / depth,
        ratio,
        compact,
        min(span, 0.8),
        min(width, 8),
        min(depth, 4),
        min(size, 36),
        abs(rel - 0.27),
        max(rel - 0.52, 0),
        abs(h[23] - 3.0),
        abs(h[37] - 2.5),
    ].astype("f4")


def connected(f):
    h, s = f["h"], f["s"]
    return bool(
        h[16] >= 0.55
        and h[18] < 0.2
        and h[19] < 0.13
        and h[23] >= 1.55
        and h[37] > 0.1
        and h[1] > 0.4
        and h[44] >= 0.5
        and s[0] >= 0.45
        and s[18] >= 0.35
        and s[27] < 0.15
        and s[28] < 0.35
    )


def closure(f):
    z = f["support"]
    # A house wall can hide one return. Require its colour edge as well as
    # a measured step at the far end and on at least one of the two sides.
    return connected(f) and z[17] >= 0.50 and z[10] >= 0.50 and (z[3] >= 0.4 or z[1] >= 0.42)


def probability(p, g, f, weights):
    z = (features(p, g, f) - weights["mean"]) / weights["scale"]
    return float(1 / (1 + np.exp(-np.clip(z @ weights["coef"] + weights["bias"], -40, 40))))


def isolated(f):
    return np.isfinite(f["seedClearance"]) and f["seedClearance"] > 1.25


def clear_ends(f):
    # For a deep partial-width garage, direct measurements can outweigh
    # a weak size prior. All three exposed edges must have independent support.
    z, h, s = f["support"], f["h"], f["s"]
    return (
        min(z[3], z[10], z[17]) >= 0.65
        and min(z[10], z[17]) >= 0.90
        and min(z[1], z[15]) >= 0.6
        and min(s[0], s[18]) >= 0.75
        and h[1] >= 0.8
        and h[37] >= 0.7
    )


def choose(p, g, old, f, band, weights):
    if (
        not f
        or old.get("source") != "measured"
        or old["action"] not in ("draw", "retain", "check", "prior draft")
    ):
        return old
    item = old["pick"] or old["draft"]
    if not item or not closure(f) or not np.isfinite(band) or band > weights["dark"]:
        return old
    if weights.get("isolated", True) and not isolated(f):
        return old
    prob = probability(p, g, f, weights)
    if old["pick"] is not None:
        # Do not jump a depth edge to the next roof, or shrink a narrow canopy.
        if (
            max(map(abs, f["shift"])) < 0.5
            or abs(f["shift"][2]) > 0.8
            or (f["position"][2] < 2.5 and min(f["shift"]) < 0)
        ):
            return old
        action = "refit"
    else:
        limit = weights["limit"]
        if (
            weights.get("strong")
            and clear_ends(f)
            and old.get("score") is not None
            and old["score"] >= 0
        ):
            limit = min(limit, weights["strong"])
        if not np.isfinite(prob):
            return old
        if prob < limit or (
            weights.get("checkArea")
            and (weights["minArea"] is None or f["support"][-1] < weights["minArea"])
        ):
            if not weights.get("checkArea"):
                return old
            # Draw an unlinked surface with its own geometry, never enlarge the building
            # just because both eaves are detectable. Preserve the original queue entry.
            return dict(
                old,
                separate=dict(part=f["part"], review=True, level="unverified"),
                endScore=prob,
                shift=f["shift"],
                hold="small cover" if prob >= limit else "below acceptance",
            )
        action = "complete"
    pick = dict(item, part=f["part"], outline=f["outline"], review=True, level="unverified")
    return dict(
        old,
        action=action,
        score=old.get("score"),
        endScore=prob,
        pick=pick,
        draft=None,
        shift=f["shift"],
    )


def load(device="cpu"):
    w = read(DEST / "selector.json")
    if w["versions"] != versions():
        raise ValueError("Stale lower roof detector")
    config = read(DEST / "model.json")
    if config["selector"] != digest(DEST / "selector.json"):
        raise ValueError("Changed selector")
    return (
        previous.load(device),
        dict(np.load(DEST / "returns.npz")),
        dict(w, limit=config["expanded"], strong=config["strong"], checkArea=True),
    )


def versions():
    return {
        p.name: digest(p)
        for p in (
            PREVIOUS / "contrast.json",
            DEST / "returns.npz",
            Path(ends.__file__),
            Path(ev.__file__),
            Path(__file__),
        )
    }


def propose(p, rgb, g, models, **context):
    prior, trees, weights = models
    context = dict(context)
    if context.get("neighbours") is not None:
        context["neighbours"] = tuple(context["neighbours"])
    context["seams"] = tuple(context.get("seams", ()))
    out = previous.propose(p, rgb, g, prior, **context)
    if (
        not out
        or context.get("surface") is None
        or context.get("incomplete")
        or context.get("neighbours") is None
        or out.get("source") != "measured"
        or out.get("decision") not in ("draw", "retain", "check", "prior draft")
        or not out.get("proposals")
    ):
        return out
    item = out["accepted"] or out["draft"]
    ring = np.asarray(out["proposals"][0]["ring"])
    if (
        not item
        or "part" not in item
        or not np.allclose(np.asarray(item["part"])[:4], ring, rtol=0, atol=1e-5)
    ):
        return out
    edge = next(
        (i for i in range(len(p.exterior.coords) - 1) if ends.draw(p, i, ring) is not None), None
    )
    if edge is None:
        return out
    fit = ev.evidence(
        p,
        edge,
        ring,
        rgb,
        g,
        context["surface"],
        context.get("origin", (0.0, 0.0)),
        context.get("spacing", 0.5),
        trees,
        context["neighbours"],
        context["seams"],
    )
    if not fit:
        return out
    chip = previous.live.base.pixels.pixels.chips(rgb, [ring], g)[0]
    v = previous.appearance(chip).astype("f4")
    old = dict(
        pick=out["accepted"],
        draft=out["draft"],
        action=out["decision"],
        source=out["source"],
        score=out.get("score"),
    )
    a = choose(p, g, old, fit, previous.darkness(v[17], v[18]), weights)
    if a is not old:
        if "separate" in a:
            out.update(separate=a["separate"], hold=a["hold"])
        out.update(
            accepted=a["pick"],
            draft=a["draft"],
            decision=a["action"],
            endScore=a["endScore"],
            shift=a["shift"],
        )
    return out
