"""Optional attachment drafts and full-span checks. Keep verified geometry unchanged."""

from pathlib import Path

import numpy as np
from shapely import Polygon

from . import roof_span_search as search
from . import roof_surface_edges as parent

SOURCE = "wall span"
MODES = ("before", "gap", "spans", "combined")


def footprint(out):
    if out:
        return out.get("accepted") or out.get("footprintReview") or out.get("wallReview")


def available(result):
    if not result or footprint(result) or result.get("separateCovers"):
        return False
    prior = result.get("sectionReview")
    return not prior or (
        prior.get("review")
        and prior.get("confirmed") is False
        and prior.get("source") == "filtered surface"
        and prior.get("reason") in ("low step", "shallow")
    )


def eligible(q):
    x = q["x"]
    return (
        q["clearance"] in ("remote", "clear")
        and x[15] > 1.25
        and x[11] >= 1.6
        and x[12] > 0.22
        and not search.gap(x)
    )


def predict(rows, trees):
    if not rows:
        return np.empty(0)
    x = np.asarray([r["x"] for r in rows], "f4")
    scores = parent.tree_predict(x, trees)
    return 1 / (1 + np.exp(-scores)) if "logistic" in trees else scores


def supported(q):
    # Avoid interpreting a narrow balcony on an upper floor as a garage.
    # Require a coherent lower level, a visible drop in front and support at both ends.
    x = q["x"]
    depth, width, area = x[7:10]
    height = x[121]
    if min(depth, width) < 2.1 or depth > 11 or area < 12 or not 1.4 <= height <= 4.5:
        return False
    if x[19] < 0.50 or x[64] < 0.58 or x[98] > 0.24 or x[0] > 0.9:
        return False
    # One sheltered side is allowed where the join carries on past the corner.
    return (x[66] > 0.42 or (x[67] > 0.73 and x[14] > 0.60)) and x[52] < 0.55


def agrees(q, prior):
    if not prior:
        return True
    a, b = Polygon(q["part"]), Polygon(prior["part"])
    return a.intersection(b).area >= 0.70 * max(a.area, b.area)


def choose(opts, scores, cut, prior=None):
    ranked = sorted(
        (
            (float(v), i)
            for i, (q, v) in enumerate(zip(opts, scores, strict=True))
            if np.isfinite(v) and v >= cut and eligible(q) and supported(q) and agrees(q, prior)
        ),
        reverse=True,
    )
    if not ranked:
        return
    top, i = ranked[0]
    shape = Polygon(opts[i]["part"])
    for value, k in ranked[1:]:
        if top - value > 0.05:
            break
        other = Polygon(opts[k]["part"])
        if shape.intersection(other).area < 0.65 * max(shape.area, other.area):
            return
    return i


def route(out, options, values, cut, section, mode):
    if mode not in MODES:
        raise ValueError("Unknown span comparison")
    q = footprint(out)
    if mode in ("gap", "combined") and q and section is not None and search.gap(section):
        if q.get("confirmed") or not q.get("review"):
            return out
        # Suppress the new join only. The main polygon stays untouched.
        revised = dict(out)
        for key in ("accepted", "wallReview", "footprintReview"):
            if revised.get(key) is q:
                revised[key] = None
        revised["spanReview"] = dict(
            review=True,
            confirmed=False,
            source=SOURCE,
            reason="interrupted span",
            part=q["part"],
            profile=section,
        )
        return revised
    if mode not in ("spans", "combined") or not available(out):
        return out
    i = choose(options, values, cut, out.get("sectionReview"))
    if i is None:
        return out
    pick = options[i]
    revised = dict(
        out,
        footprintReview=dict(
            review=True,
            confirmed=False,
            level="unverified",
            source=SOURCE,
            score=float(values[i]),
            part=pick["part"],
            outline=pick["outline"],
            edge=pick["edge"],
        ),
    )
    revised.pop("sectionReview", None)
    return revised


def load():
    from .training.reserve_cover_spans import OUT, PIN, digest, read

    spec = read(OUT / "fit.json")
    file = OUT / "spans.npz"
    if (
        spec["parent"] != PIN
        or spec["weights"] != digest(file)
        or spec["policy"] != digest(Path(__file__))
        or spec["search"] != digest(Path(search.__file__))
    ):
        raise ValueError("Different cover model")
    with np.load(file, allow_pickle=False) as weights:
        return parent.load(), dict(weights), spec["operating"]["cut"]


def propose(p, rgb, g, models, *, mode="combined", **kw):
    base, weights, cut = models
    for name in ("neighbours", "seams"):
        if kw.get(name) is not None:
            kw[name] = tuple(kw[name])
    try:
        origin = np.asarray(kw.get("origin"), float)
        spacing = float(kw.get("spacing", 0.5))
        ok = (
            origin.shape == (2,)
            and np.isfinite(origin).all()
            and np.isfinite(spacing)
            and spacing > 0
        )
    except (ValueError, TypeError, OverflowError):
        ok = False
    if not ok or kw.get("surface") is None:
        for key in ("surface", "spacing", "origin"):
            kw.pop(key, None)
        return parent.propose(p, rgb, g, base, **kw)
    kw.update(origin=tuple(origin), spacing=spacing)
    out = parent.propose(p, rgb, g, base, **kw)
    if (
        mode == "before"
        or not out
        or kw.get("protected")
        or kw.get("incomplete")
        or kw.get("scope", "footprint") != "footprint"
        or kw.get("neighbours") is None
    ):
        return out
    z = search.grid(p, rgb, g, kw)
    if z is None:
        return out
    section = search.barrier(p, z, g, footprint(out))
    opts = (
        search.proposed(p, rgb, g, z, kw["neighbours"], kw.get("seams") or ())
        if available(out)
        else []
    )
    for q in opts:
        q["x"] = np.round(q["x"].astype(float), 6).tolist()
    return route(out, opts, predict(opts, weights), cut, section, mode)
