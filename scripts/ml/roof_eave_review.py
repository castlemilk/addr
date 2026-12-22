"""Optional eave review. A learned preference cannot override a mapped gap or a human edit."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import roof_cover_layers as previous
from . import roof_eave_runs as runs
from .roof_return_fit import tree_predict


def features(p, q, g):
    """Describe the new outline, its contact with the house and local competing steps."""
    full = Polygon(q["outline"])
    patch = Polygon(q["part"])

    def corners(geom):
        v = np.array(geom.simplify(0.22 / g).exterior.coords)
        a = np.diff(v, axis=0) * g
        return len(a), np.sum(np.linalg.norm(a, axis=1) < 1.2)

    v, w = corners(full)
    m, n = corners(p)
    common = patch.intersection(p).area / patch.area
    return [
        *q["x"],
        v - m,
        w - n,
        common,
        (full.length - p.length) * g,
        full.area / p.area,
        (full.area / full.convex_hull.area) - (p.area / p.convex_hull.area),
    ]


def classify(p, rows, g, weights):
    if not rows:
        return []
    x = np.array([features(p, q, g) for q in rows], dtype="f4")
    value = tree_predict(x, weights)
    return [
        dict(**q, score=float(s), corners=int(f[-6]), returns=int(f[-5]))
        for q, s, f in zip(rows, value, x, strict=True)
    ]


def allowed(q):
    f = q["x"]
    return (
        f[2] >= 0.53
        and f[17] >= 0.60
        and f[60] <= 0.14
        and f[64] >= 0.50
        and f[65] < 0.38
        and f[66] > 1.5
        and f[47] >= 0.55
        and f[76] >= 14
        and f[127] >= 0.33
        and f[133] >= 0.35
        and q["returns"] <= 1
    )


def priority(q):
    # Prefer a continuous main eave over an artificial slit between two roof levels.
    return q["score"] - 0.025 * max(-1, min(3, q["corners"])) - 0.03 * max(0, q["returns"])


def corroborated(q, others):
    """Two adjacent walls may independently explain the same lower plane."""
    if q["run"] < 0.6:
        return False
    first = Polygon(q["part"])
    for other in others:
        if other["edge"] == q["edge"] or not allowed(other):
            continue
        second = Polygon(other["part"])
        if abs(other["x"][66] - q["x"][66]) < 0.32 and first.intersection(second).area > 0.70 * max(
            first.area, second.area
        ):
            return True
    return False


def sound(q, others):
    f = q["x"]
    # A possible low garden cover needs more evidence than a height plateau.
    # Require two supported side edges and an aligned house wall.
    if not allowed(q) or f[32] < 0.53 or min(f[127], f[133]) < 0.73 or f[60] > 0.06:
        return False
    if q["corners"] > 2 or f[64] < 0.76 or f[65] > 0.25 or f[66] < 2.60:
        return False
    if q["run"] >= 0.6:
        return corroborated(q, others) or (
            q["returns"] <= 0 and f[200] > 0.72 and f[198] > 0.80 and f[74] >= 3.5
        )
    return True


def choose(candidates, threshold):
    valid = [q for q in candidates if q["score"] >= threshold and sound(q, candidates)]
    if not valid:
        return
    top = max(valid, key=priority)
    return dict(
        edge=top["edge"],
        part=top["part"],
        outline=top["outline"],
        review=True,
        level="unverified",
        source="continuous eave",
        agreed=corroborated(top, candidates),
        extendedMetres=top["run"],
        score=top["score"],
    )


def continuation(p, candidates, threshold, prior=None, separate=()):
    """A standalone plateau is not proof of attachment. Require an independent anchor."""
    if prior and (
        not prior.get("review")
        or prior.get("level") != "unverified"
        or prior.get("parts")
        or not prior.get("part")
    ):
        return
    valid = []
    for q in candidates:
        if q["score"] < threshold or q["run"] < 0.60 or not allowed(q):
            continue
        f = q["x"]
        if f[60] > 0.06 or f[2] < 0.75 or f[17] < 0.75 or f[47] < 0.70 or f[66] < 2.4 or f[74] < 3:
            continue
        full = Polygon(q["outline"])
        part = full.difference(p)
        if part.geom_type != "Polygon" or part.interiors or not part.is_valid:
            continue
        if prior:
            # Only refit a short draft when most of it is supported by the new outline.
            old = Polygon(prior["outline"]).difference(p)
            if (
                old.area <= 0
                or part.area < 1.05 * old.area
                or part.intersection(old).area < 0.90 * old.area
                or not min(f[32], f[127], f[133], f[198]) > 0.70
            ):
                continue
            support = "continued draft"
        elif corroborated(q, candidates):
            support = "two walls"
        elif (
            q["corners"] <= 0
            and f[32] > 0.70
            and any(
                part.intersection(b).area >= 0.80 * b.area and part.area > 1.1 * b.area
                for b in (Polygon(s["part"]) for s in separate)
            )
        ):
            support = "continued cover"
        else:
            continue
        valid.append((q, part, support))
    if not valid:
        return
    top, section, support = max(valid, key=lambda t: priority(t[0]))
    if any(t[1].intersection(section).area < 0.60 * min(t[1].area, section.area) for t in valid):
        return
    return dict(
        source="continuous eave",
        support=support,
        score=top["score"],
        level="unverified",
        review=True,
        edge=top["edge"],
        outline=top["outline"],
        part=list(section.exterior.coords),
        extendedMetres=top["run"],
    )


def load(device="cpu"):
    from .training.collect_eave_runs import source
    from .training.reserve_contact_check import digest, read
    from .training.reserve_eave_runs import OUT

    meta = read(OUT / "fit.json")
    file = OUT / "selector.npz"
    if (
        meta["source"] != source()
        or meta["policy"] != digest(Path(__file__))
        or meta["model"] != digest(file)
    ):
        raise ValueError("Stale eave weights")
    with np.load(file) as f:
        return previous.load(device), dict(f), meta["chosen"]["threshold"]


def propose(p, rgb, g, models, **context):
    """Use the same geometry for review and scoring. Preserve pre-existing decisions."""
    base, weights, threshold = models
    for key in ("neighbours", "seams"):
        if context.get(key) is not None:
            context[key] = tuple(context[key])
    result = previous.propose(p, rgb, g, base, **context)
    if (
        not result
        or result.get("accepted")
        or result.get("footprintReview")
        or context.get("protected")
        or context.get("incomplete")
        or context.get("scope", "footprint") != "footprint"
        or context.get("neighbours") is None
        or context.get("surface") is None
    ):
        return result
    z = runs.wall.grid(
        rgb, g, context["surface"], context.get("origin", (0.0, 0.0)), context.get("spacing", 0.5)
    )
    rows = runs.candidates(p, rgb, g, z, context["neighbours"], context.get("seams") or ())
    draft = continuation(
        p,
        classify(p, rows, g, weights),
        threshold,
        result.get("wallReview"),
        result.get("separateCovers", []),
    )
    if not draft:
        return result
    out = dict(result, footprintReview=draft)
    if out.get("separateCovers"):
        # A review surface explained by the new plane must not be drawn twice.
        keep = [
            q
            for q in out["separateCovers"]
            if Polygon(q["part"]).intersection(Polygon(draft["part"])).area < 1e-6
        ]
        if keep:
            out["separateCovers"] = keep
        else:
            out.pop("separateCovers")
    return out
