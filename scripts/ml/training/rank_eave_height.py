"""Score a possible lower section. No change to the exterior is made by this stage."""

import numpy as np
from shapely import Polygon

from .. import roof_eave_height as model
from .. import roof_eave_layers as geom
from . import train_eave_height as train
from .reserve_eave_height import prior


def init():
    global heads
    prior.init()
    heads = train.load()


def shortlist(p, rgb, g):
    shell = prior.visible_shell(p)
    if shell is None or not shell.is_valid or shell.is_empty:
        return []
    items = geom.splits(shell, g)
    if not items:
        return []
    x = geom.describe(rgb, g, items)
    base = prior.engine.probability(prior.heads, "lower", x)
    roof = prior.engine.probability(prior.heads, "roof", x)
    edges = np.array([[s.arc[0], s.arc[-1]] for s in items])
    # Verify both ends and the middle, without moving the returned geometry.
    diff = edges[:, 1] - edges[:, 0]
    halves = np.stack([edges[:, 0], edges.mean(1)], axis=1)
    ends = np.stack([edges.mean(1), edges[:, 1]], axis=1)
    shift = model.unit(diff)[:, ::-1] * [1, -1]
    beams = np.concatenate([edges, halves, ends, edges + shift[:, None], edges - shift[:, None]])
    f = model.signals(rgb, beams, g)
    probs = model.probabilities(f, heads).reshape(5, len(items), 3)
    pts, v = model.rays(edges, g)
    window = (
        pts[:, :, None, :]
        + v[:, None, None, :] * np.array([0.35, 0.7, 1.0, 1.3])[None, None, :, None]
    )
    light = model.sample(rgb, window).mean(-1)
    rows = []
    for i, item in enumerate(items):
        pair = prior.engine.projection(shell, item)
        if pair is None:
            continue
        high, low = pair
        up, down = probs[1:3, i, 0]
        step, rim, inside = probs[0, i]
        repeat = float(np.median(probs[[0, 3, 4], i, 0]))
        dark = float((light[i] < 0.16).mean())
        slow = float(min(up, down))
        score = float(base[i] ** 0.60 * repeat**0.25 * slow**0.15)
        rows.append(
            dict(
                score=score,
                base=float(base[i]),
                roof=float(roof[i]),
                step=float(step),
                weak=float(slow),
                repeat=repeat,
                dark=dark,
                rim=float(rim),
                inside=float(inside),
                proposed=prior.engine.coords(high),
                cover=prior.engine.coords(low),
                line=edges[i].tolist(),
            )
        )
    return sorted(rows, key=lambda a: a["score"], reverse=True)


def calibrate(row):
    r = row["input"]
    p = Polygon(r["eave"]["ring"], r["eave"]["holes"])
    items = shortlist(p, np.asarray(train.bank.image(r)), r["metresPerPixel"])
    if not items:
        return []
    top, full = prior.score.fit.truth(row)
    true = full.difference(top)
    out = []
    for item in items:
        patch = Polygon(item["cover"])
        right = patch.intersection(true).area >= 0.65 * patch.area
        out.append(
            {**{k: v for k, v in item.items() if not isinstance(v, list)}, "correct": bool(right)}
        )
    return out


def accept(z, cut=0.65):
    supported = z["score"] >= cut and z["weak"] > 0.25 and z["base"] > 0.70
    confirm = z["base"] > 0.90 and z["weak"] > 0.10 and z["repeat"] > 0.25
    return z["dark"] < 0.40 and z["roof"] >= 0.8 and (supported or confirm)


def choose(p, rgb, g, old, eligible):
    if not eligible:
        return dict(route="protected")
    ranked = shortlist(p, rgb, g)
    if not ranked:
        return dict(route="no split")
    top = ranked[0]
    action = accept(top)
    if action:
        prior.pieces(p, dict(status="split", proposed=top["proposed"], cover=top["cover"]))
    return dict(
        route="split" if action else "dark" if top["dark"] >= 0.4 else "uncertain",
        old=old.get("status") == "split",
        options=len(ranked),
        **top,
    )


def validation():
    init()
    records = [calibrate(r) for r in train.data("calibration")]
    results = {}
    for cut in (0.55, 0.60, 0.65, 0.675, 0.70):
        picked = [v[0]["correct"] for v in records if v and accept(v[0], cut)]
        results[str(cut)] = [int(sum(picked)), len(picked) - int(sum(picked))]
    train.save(
        train.OUT / "calibration-check.json",
        dict(
            rows=len(records),
            eligible=sum(bool(v) for v in records),
            thresholds=results,
            selected=0.65,
            source=train.digest(train.Path(__file__)),
        ),
    )
    print(results)


if __name__ == "__main__":
    validation()
