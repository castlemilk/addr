"""Restore a genuine change of level in shade and keep the outer eaves independent."""

import numpy as np
from shapely import Polygon

from .. import roof_eave_layers as geom
from .. import roof_eave_shade as model
from . import train_eave_shade as fit
from .reserve_eave_shade import archive, prev


def load():
    global heads
    prev.trial.first.rank.init()
    heads = fit.load()


def scores(x, name):
    return fit.expit(fit.logits(x, heads[name]))


def evidence(p, rgb, g, top):
    shape = archive.prior.visible_shell(p)
    if shape is None or "line" not in top:
        return None
    for obj in geom.splits(shape, g):
        if not np.allclose(obj.arc[[0, -1]], top["line"], rtol=0, atol=1e-5):
            continue
        if obj.patch.symmetric_difference(Polygon(top["cover"])).area * g * g > 0.05:
            continue
        data = model.sections(rgb, g, [obj])
        a = data[0]
        return dict(
            level=float(scores(data, "level")[0]),
            colour=float(scores(data[:, 11:], "colour")[0]),
            shape=float(scores(data[:, :11], "shape")[0]),
            span=float(a[5]),
            depth=float(a[4] / a[1]),
            shade=float(a[22]),
        )
    return None


def supported(ev):
    return ev["span"] <= 1.25 and ev["depth"] <= 1.5


def choose(initial, current, ev):
    # A previously withheld partition must still be the same physical cover.
    top = initial["after"]
    old = initial["before"]
    if current.get("route") == "split" or top.get("route") != "dark" or not ev:
        return current
    stable = old.get("status") == "split" and old.get("cover") == top["cover"]
    credible = top["base"] >= 0.70 and top["roof"] >= 0.80 and top["repeat"] >= 0.25
    if not credible or not supported(ev) or ev["level"] < 0.70 or ev["shade"] < 0.40:
        return current
    if not stable and (top["weak"] < 0.25 or top["score"] < 0.65):
        return current
    return dict(route="split", cover=top["cover"], proposed=top["proposed"], restored=stable)


def survey(inp, initial):
    if initial is None:
        initial = prev.trial.first.batch.task((inp, None))
    if (
        initial["code"] != inp["id"]
        or initial["sha"] != inp["image"]["sha256"]
        or initial["g"] != inp["metresPerPixel"]
    ):
        raise ValueError("Input mismatch")
    current = prev.trial.decide(initial["before"], initial["after"])
    p = Polygon(inp["eave"]["ring"], inp["eave"]["holes"])
    simple = current
    ev = None
    if initial["after"]["route"] == "dark":
        if current["route"] == "dark review":
            old = initial["before"]
            simple = dict(route="split", cover=old["cover"], proposed=old["proposed"])
        ev = evidence(p, np.asarray(archive.bank.image(inp)), initial["g"], initial["after"])
    final = choose(initial, current, ev)
    for outline in [final, simple]:
        if outline.get("route") == "split":
            archive.prior.pieces(p, dict(**outline, status="split"))
    return dict(
        code=inp["id"],
        sha=initial["sha"],
        g=initial["g"],
        before=current,
        simple=simple,
        after=final,
        probe=ev,
        dark=initial["after"].get("dark", 0) >= 0.40,
        offered=initial["after"].get("options", 0),
        stage=initial["after"]["route"],
    )


def corner_features(rgb, g, boxes):
    features = model.corners(rgb, g, boxes)[:, 2:]
    probs = scores(features, "corner")
    for a, score in zip(features, probs, strict=True):
        # Both side vectors end with (old, variation, new, variation, difference).
        old = float(a[-37] + a[-5])
        new = float(a[-35] + a[-3])
        yield dict(score=float(score), new=new, old=old, minimum=float(a[-33]))


def passes(detail):
    return (
        detail["score"] >= 0.70 and detail["new"] > 1.30 * detail["old"] and detail["minimum"] > 0
    )


def restore(p, guide, rgb, g):
    if (
        not isinstance(p, Polygon)
        or p.is_empty
        or not p.is_valid
        or guide is None
        or guide.is_empty
        or not guide.is_valid
        or p.interiors
        or guide.interiors
    ):
        return []
    # Project a single tapered transition onto the perpendicular return.
    # The unaltered SAM polygon must still support the removed area.
    original = geom.ccw(guide)
    adjusted = original.copy()
    for c, d, e, convex in model.inward(p, g):
        if not convex or min(geom.mag(original - c)) * g < 0.55:
            continue
        uv = np.stack([geom.unit(d), geom.unit(e)])
        coord = (original - c) @ np.linalg.inv(uv) * g
        for j, (x, y) in enumerate(coord):
            if not (0.65 < x < 3.6 and 0.65 < y < 3.6):
                continue
            for k in (1, -1):
                a, b = coord[(j + k) % len(coord)], coord[(j - k) % len(coord)]
                if abs(a[1]) > 0.22 or abs(b[0]) > 0.22:
                    continue
                if 0.72 <= a[0] - x < y and abs(b[1] - y) < 0.22:
                    adjusted[(j + k) % len(coord)] = c + uv[0] * x / g
                if 0.72 <= b[1] - y < x and abs(a[0] - x) < 0.22:
                    adjusted[(j - k) % len(coord)] = c + uv[1] * y / g
    options = []
    for box, q in model.recesses(p, Polygon(adjusted), g):
        cut = Polygon(box)
        if (
            cut.intersection(guide).area > 0.05 * cut.area
            or p.difference(guide).area > 3 * cut.area
        ):
            continue
        if box.min() < 1 / g or (box > np.array(rgb.shape[1::-1]) - 1 / g).any():
            continue
        options.append((box, q))
    return options


def perimeter(row, p, guide, rgb):
    baseline = archive.prior.engine.coords(p)
    result = dict(
        code=row["code"],
        sha=row["sha"],
        g=row["g"],
        pad=row["pad"],
        before=baseline,
        holes=row["holes"],
        after=baseline,
        route="unchanged",
        levels=row["levels"],
        frame=row["frame"],
    )
    if (
        row["frame"] != "local"
        or row["route"] == "protected"
        or "full" in row
        or row["levels"]["route"] == "split"
    ):
        return dict(result, route="protected")
    options = restore(p, guide, rgb, row["g"])
    if len(options) != 1:
        return dict(result, route="no unique recess")
    box, q = options[0]
    detail = next(corner_features(rgb, row["g"], [box]))
    draft = archive.prior.engine.coords(q)
    # Only remove a small, supported outside area. A level change never cuts a hole.
    if p.difference(q).area > p.area * 0.06 or not passes(detail):
        return dict(result, route="review", draft=draft, evidence=detail)
    layer = prev.trial.first.rank.choose(q, rgb, row["g"], {}, True)
    if layer.get("route") == "split":
        return dict(result, route="level review", draft=draft, evidence=detail)
    return dict(result, route="open return", after=draft, evidence=detail, levels=layer)
