"""Learn a compact acceptance score and set its operating point on different tiles."""

from pathlib import Path

import numpy as np
from shapely import from_wkt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .. import roof_return_detector as live
from . import collect_return_profiles as collect
from .collect_return_profiles import (
    DEST,
    DEV,
    PREVIOUS,
    WORK,
    digest,
    load,
    prev,
    read,
    relief_bank,
    write,
)
from .score_lower_sections import measure
from .student_edge_cache import sides
from .train_lower_returns import target


def bank(g):
    doc = read(WORK / (g + "-fit.json"))
    if (
        doc["reader"] != digest(Path(collect.__file__))
        or doc["decoder"] != digest(DEST / "returns.npz")
        or doc["code"] != digest(Path(live.ev.__file__))
    ):
        raise ValueError("Changed inputs")
    return doc["rows"]


def examples(g):
    if g not in DEV:
        raise ValueError("Not development data")
    rows, x = load(g)
    labels = {t: prev.labels(t, v) for t, v, *_ in prev.manifest(g)}
    if g == "validation":
        h, s = relief_bank(g), sides(g)
        student = live.previous.live
        old, w = student.previous.refined(), student.weights()
    for f in bank(g):
        r = rows[f["index"]]
        t = labels[r["tile"]][r["key"]]
        if r["uid"] != t["uid"] or r["uid"] != f["uid"]:
            raise ValueError("Bad pairing")
        j = r["position"]
        p, ref = from_wkt(r["p"]), from_wkt(t["reference"])
        q = r["ring"]
        m = measure(p, ref, f, r["g"], [])
        record = dict(
            uid=r["uid"],
            tile=r["tile"],
            x=live.features(p, r["g"], f),
            y=m["recovered"],
            bad=m["false"],
        )
        if g == "validation":
            _, a = student.apply(
                p,
                r["edge"],
                q,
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
            truth = (
                target(p, r["edge"], np.asarray(q), r["g"], ref.difference(p))
                if t["kind"] == "level"
                else None
            )
            record.update(
                p=p,
                f=f,
                g=r["g"],
                a=a,
                band=float(live.previous.darkness(x[j, 62], x[j, 63])),
                truth=truth,
            )
        yield record


def candidate(r, model, limit):
    return live.choose(
        r["p"], r["g"], r["a"], r["f"], r["band"], dict(model, limit=limit, isolated=False)
    )


def train():
    items, cal = [list(examples(g)) for g in DEV]
    for key in ("uid", "tile"):
        if {r[key] for r in items} & {r[key] for r in cal}:
            raise ValueError("Non-independent calibration")
    x = np.vstack([e["x"] for e in items])
    scale = StandardScaler().fit(x)
    fit = LogisticRegression(C=0.02).fit(scale.transform(x), [e["y"] for e in items])
    model = dict(
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        coef=fit.coef_[0].tolist(),
        bias=float(fit.intercept_[0]),
        dark=read(PREVIOUS / "contrast.json")["limit"],
        versions=live.versions(),
        exampleSets={g: digest(WORK / (g + "-fit.json")) for g in DEV},
        counts={
            k: dict(
                examples=len(v),
                unique=len(set(r["uid"] for r in v)),
                positive=sum(r["y"] for r in v),
            )
            for k, v in zip(DEV, [items, cal], strict=True)
        },
    )
    np.testing.assert_allclose(
        [live.probability(r["p"], r["g"], r["f"], model) for r in cal],
        fit.predict_proba(scale.transform(np.stack([r["x"] for r in cal])))[:, 1],
    )
    # Calibrate the size score before the separate shared-wall veto. Penalise
    # every incorrect addition, including those on the missed-section inputs.
    curve = []
    for limit in range(15, 41, 2):
        a = [r for r in cal if candidate(r, model, limit / 100)["action"] == "complete"]
        hits = sum(r["y"] for r in a)
        errors = sum(r["bad"] for r in a)
        curve.append(dict(limit=limit / 100, added=len(a), hits=hits, false=errors))
    point = max(
        curve, key=lambda row: (row["hits"] - 1.5 * row["false"], row["hits"], row["limit"])
    )
    # Estimate where isolated returns become reliable enough to treat a cover as
    # part of a footprint. Smaller shapes can remain separately outlined.
    eligible = [
        r for r in cal if live.isolated(r["f"]) and candidate(r, model, 0)["action"] == "complete"
    ]
    sizes = []
    for area in range(0, 49, 8):
        sub = [r for r in eligible if r["f"]["support"][-1] >= area]
        sizes.append(
            dict(
                area=area,
                n=len(sub),
                hits=sum(a["y"] for a in sub),
                false=sum(a["bad"] for a in sub),
            )
        )
    reliable = [
        a
        for a in sizes
        if 2 * a["hits"] >= a["n"] and 2 * a["hits"] >= sizes[0]["hits"] and a["n"] >= 5
    ]
    model.update(
        calibration=curve,
        limit=point["limit"],
        sizeCheck=sizes,
        minArea=reliable[0]["area"] if reliable else None,
    )
    err = []
    for r in cal:
        t = r["truth"]
        if t is not None:
            v = candidate(r, model, model["limit"])
            err.append(
                [np.abs(t), np.abs(t - r["f"]["shift"]), np.abs(t - v.get("shift", np.zeros(3)))]
            )
    model["validationEdges"] = dict(count=len(err) * 3, mean=np.mean(err, axis=(0, 2)).tolist())
    print(model["counts"], model["validationEdges"], curve, point)
    write(DEST / "selector.json", model)


if __name__ == "__main__":
    train()
