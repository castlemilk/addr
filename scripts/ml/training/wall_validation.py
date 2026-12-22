"""Reconstruct measured development decisions. Use validation labels only to set thresholds."""

import numpy as np
from shapely import Polygon

from .. import roof_return_detector as ancestor
from .collect_return_profiles import DEST, load, read, relief_bank
from .student_edge_cache import sides
from .train_return_selector import bank
from .train_wall_sections import OUT, dataset, digest, live, write


def current(g):
    rows, x = load(g)
    h, s = relief_bank(g), sides(g)
    student = ancestor.previous.live
    old, w = student.previous.refined(), student.weights()
    fits = {v["index"]: v for v in bank(g)}
    cfg = read(DEST / "model.json")
    model = dict(
        read(DEST / "selector.json"), limit=cfg["expanded"], strong=cfg["strong"], checkArea=True
    )
    for i, r in enumerate(rows):
        j = r.get("position")
        if j is None:
            yield r, None, None
            continue
        from shapely import from_wkt

        p = from_wkt(r["p"])
        _, a = student.apply(
            p,
            r["edge"],
            r["ring"],
            r["j"],
            r["g"],
            r["prior"],
            x[j],
            old,
            w,
            complete=True,
            clearance=r["clearance"],
            h=h[j],
            sides=s[j],
        )
        band = ancestor.previous.darkness(x[j, 62], x[j, 63])
        if ancestor.previous.hold(a["action"], a.get("source"), band, model["dark"]):
            a.update(draft=a["pick"], pick=None, action="dark join")
        f = fits.get(i)
        b = ancestor.choose(p, r["g"], a, f, band, model)
        yield r, b, band


def collect():
    w = dict(np.load(OUT / "walls.npz"))
    val = list(dataset("validation"))
    parent = list(current("validation"))
    vx = np.array([r["x"] for a in val for r in a["bank"]], "f4")
    scores = np.split(live.score(vx, w), np.cumsum([len(a["bank"]) for a in val])[:-1])
    results = []
    for (r, old, _band), a, s in zip(parent, val, scores, strict=True):
        assert r["uid"] == a["uid"] and r["tile"] == a["tile"]
        if old and old.get("pick"):
            continue

        plan = live.options(a["p"], a["bank"], 0.125, a["near"], s, old or {})
        if plan:
            q = Polygon(plan["pick"]["part"])
            k = next(j for j, x in enumerate(a["bank"]) if q.equals(Polygon(x["ring"])))
            quality = a["labels"][k]
            results.append(
                dict(
                    **plan,
                    uid=a["uid"],
                    kind=a["kind"],
                    match=bool(min(quality) >= 0.65),
                    wrong=bool(quality[0] < 0.65),
                )
            )
    grid = []
    for area in [30, 35, 40, 45, 50]:
        for depth in [4.0, 4.5, 5.0]:
            for score in [0.15, 0.2, 0.25, 0.3, 0.35]:
                rule = dict(score=score, area=area, depth=depth)
                selected = [r for r in results if live.passes(r, rule)]
                grid.append(
                    dict(
                        **rule,
                        count=len(selected),
                        hits=sum(r["match"] for r in selected),
                        bad=sum(r["wrong"] for r in selected),
                        remote=sum(r["pick"]["clearance"] == "remote" for r in selected),
                    )
                )
    valid = [r for r in grid if r["count"] >= 5 and r["hits"] >= 0.75 * r["count"]]
    rule = max(
        valid,
        key=lambda r: (r["hits"] - 2 * r["bad"], r["hits"], r["area"], r["depth"], r["score"]),
        default=None,
    )
    print("Calibration", len(results), rule)
    write(
        OUT / "dev.json", dict(model=digest(OUT / "walls.npz"), rows=results, grid=grid, rule=rule)
    )


if __name__ == "__main__":
    collect()
