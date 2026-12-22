"""Freeze every option without reading any evaluation targets. Preserve earlier accepted decisions."""

from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from shapely import from_wkt

from .. import (
    roof_shadow_front as front,
)
from .. import (
    roof_shadow_step as step,
)
from .. import (
    roof_wall_agreement as previous,
)
from .. import (
    roof_wall_detector as earlier,
)
from .. import (
    roof_wall_sections as geo,
)
from .blind_student_inputs import inputs
from .calibrate_contact_profiles import model, scores, src, weights
from .collect_wall_sections import CHIPS, raster
from .freeze_wall_agreement import baseline
from .reserve_contact_check import (
    CACHE,
    DEST,
    GROUPS,
    OUT,
    allocation,
    digest,
    parent,
    read,
    write,
)

G = 0.125
SETS = (*GROUPS, *src.KNOWN)


@contextmanager
def active(g):
    if g in GROUPS:
        with allocation(g), parent.register():
            yield
    else:
        with parent.register():
            yield


def base(g):
    with active(g):
        return baseline(g)


def old_suggestions(g):
    if g in GROUPS:
        return None
    files = read(parent.OUT / "review-lock.json")["waves"][g]
    path = parent.OUT / (g + "-review.json")
    if digest(path) != files["review"]:
        raise ValueError("Changed historical proposals")
    return read(path)


def last_picks(job, w):
    rows = src.collected(job)
    x = [a["x"] for r in rows for a in r["bank"]]
    return np.split(
        earlier.score(x, w) if x else [], np.cumsum([len(r["bank"]) for r in rows])[:-1]
    )


def shadow_check(p, near, r, j, vals, pick, surface):
    # A paired geometry audit. Isolate the most promising step on each building,
    # even if it wasn't approved. No change to the decision to include a roof.
    bank = r["bank"]
    if surface is None or not len(j):
        return
    scores = np.sqrt(vals[:, 0] * vals[:, 1])
    order = np.argsort(-scores)
    alt = next((int(j[t]) for t in order if bank[j[t]]["source"] == "step"), None)
    dark = next(
        (
            int(j[t])
            for t in order
            if bank[j[t]]["source"] in ("height", "laser")
            and bank[j[t]]["x"][27] < 85
            and bank[j[t]]["x"][74] >= 3.5
        ),
        None,
    )
    if pick and pick["source"] == "step":
        alt = pick["index"]
    if alt is None and dark is None:
        return
    local = earlier.context(p, bank, G, near)
    if local is None:
        return
    results = []
    rgb = None
    for k, mode in ((alt, "step"), (dark, "front")):
        if k is None:
            continue
        a = bank[k]
        q = a["ring"]
        if geo.clearance(p, q, G, local) not in ("clear", "remote"):
            continue
        poly = geo.join(p, a["edge"], q)
        if poly is None:
            continue
        if rgb is None:
            rgb = cv2.imread(str(CHIPS / (r["uid"] + ".png")))[:, :, ::-1].copy()
        initial = dict(source=a["source"], part=q, outline=list(poly.exterior.coords), index=k)
        if mode == "step":
            new = step.simpler(p, rgb, G, bank, initial, near)
        else:
            z = geo.grid(rgb, G, surface, r["origin"], 0.5)
            new = front.fit(p, a["edge"], q, G, rgb, z)
        if new and geo.clearance(p, new["part"], G, local) not in ("clear", "remote"):
            new = None
        results.append(
            dict(mode=mode, before=initial, after=new, applied=bool(pick and k == pick["index"]))
        )
    return results


def run(g, model_weights, cfg, train):
    before = base(g)
    prev = old_suggestions(g)
    earlier_rule = read(parent.OUT / "agreement.json")["reviewRule"]
    parent_weights = dict(np.load(parent.OUT / "walls.npz"))
    out = {}
    details = {}
    shadows = {}
    i = 0
    for job, (tile, items, other, _) in zip(src.jobs(g), inputs(DEST / g), strict=True):
        if job[1] != tile:
            raise ValueError("Different tiles")
        if tile in train["tiles"]:
            raise ValueError("Reused training tile")
        grid = raster(job[-1]) if "path" in job[-1] else None
        old_scores = last_picks(job, parent_weights) if prev is None else [None] * len(items)
        for entry, (r, j, x, v), old_scores_i in zip(
            items, scores(job, model_weights), old_scores, strict=True
        ):
            uid = entry["uid"]
            k = str(i)
            if uid != r["uid"] or uid in train["roofs"]:
                raise ValueError("Duplicate or reordered example")
            p = from_wkt(entry["p"])
            near = other[uid]
            a = before[i]
            if prev is None:
                plan = previous.match(p, r["bank"], G, near, old_scores_i, a)
                last = previous.select(plan, earlier_rule, a).get("wallReview")
            else:
                last = prev.get(k)
            proposals = model.candidates(p, r["bank"], G, near, x, j, v, a)
            if last and last["clearance"] == "remote":
                pick = wide = last
            else:
                pick = model.choose(proposals, dict(cfg["rule"], alternatives=True))
                wide = model.choose(proposals, cfg["wide"])
            if last or pick or wide:
                if a.get("pick"):
                    raise ValueError("Changed automatic footprint")
                out[k] = dict(uid=uid, earlier=last, proposed=pick, wide=wide)
            if g in (*GROUPS, "wall", "outer", "oblique"):
                details[k] = dict(
                    uid=uid,
                    top=proposals[0] if proposals else None,
                    order=[s["index"] for s in proposals],
                    scores=[
                        [int(idx), float(m), float(n)] for idx, (m, n) in zip(j, v, strict=True)
                    ],
                )
            diagnostics = shadow_check(p, near, r, j, v, pick, grid)
            if diagnostics:
                shadows[k] = diagnostics
            i += 1
    if i != len(before):
        raise ValueError("Incomplete run")
    stamp = {}
    for key, data, file in [
        ("drawings", out, OUT),
        ("rank", details, CACHE),
        ("shadow", shadows, CACHE),
    ]:
        path = file / (g + "-" + key + ".json")
        write(path, data)
        stamp[key] = digest(path)
    print(
        g,
        i,
        [(m, sum(bool(r[m]) for r in out.values())) for m in ("earlier", "proposed", "wide")],
        len(shadows),
        flush=True,
    )
    return stamp


def signature():
    return dict(
        policy=digest(OUT / "policy.json"),
        runner=digest(Path(__file__)),
        shadow=[digest(Path(f.__file__)) for f in [step, front]],
        parent=digest(parent.OUT / "review-lock.json"),
        reserved=[digest(DEST / g / "baseline.json") for g in GROUPS],
    )


def freeze():
    cv2.setNumThreads(1)
    cfg = read(OUT / "policy.json")
    if cfg["version"] != model.versions() or cfg["validation"] != digest(OUT / "validation.json"):
        raise ValueError("Changed model")
    sig = signature()
    if (OUT / "sealed.json").exists() and sig != read(OUT / "sealed.json")["lock"]:
        raise ValueError("Use new photos after changing this run")
    w = weights()
    train = read(OUT / "fit.json")
    train["roofs"] = set(train["roofs"])
    old = parent.OUT / "predictions.json"
    write(OUT / "model.json", cfg)
    write(
        OUT / "predictions.json",
        dict(read(old), base=digest(old), model=digest(OUT / "model.json")),
    )
    results = {g: run(g, w, cfg, train) for g in SETS}
    write(
        OUT / "sealed.json", dict(lock=sig, results=results, local=digest(OUT / "predictions.json"))
    )


if __name__ == "__main__":
    freeze()
