"""Fit a surface check on actual detector output. A canopy can hide material while leaving the geometry constrained."""

import pickle

from shapely import Point, Polygon
from sklearn.ensemble import ExtraTreesRegressor

from . import rank_eave_intersections as rank
from . import real_eave_intersections as native
from . import train_eave_intersections as fit
from .reserve_eave_intersections import OUT, ROOT, digest, read, seal

MODEL = ROOT / "visible.pkl"
RULES = OUT / "verification.json"


def stability(p, q, g, f):
    """At least two vertices disagree, and a material core survives the allowed boundary error."""
    width = 0.35 / g
    if p.hausdorff_distance(q) <= 2 * width:
        return "within uncertainty band"
    if sum(q.boundary.distance(Point(u)) > width for u in p.exterior.coords[:-1]) < 2:
        return "single vertex"
    if (q - p).buffer(-width).is_empty:
        return "narrow addition"
    if f["fitError"] > 0.35:
        return "unstable fit"
    return ""


def visible_inputs(o):
    f = o["f"]
    return rank.inputs(o, True) + [
        f["newcontrast"] - f["oldcontrast"],
        f["newfall"] - f["oldfall"],
        f["newinside"] - f["oldinside"],
        f["support"] + f["tree"],
        f["newminEdge"] - f["oldminEdge"],
    ]


def classify(rows, rules, models, model):
    scores = fit.predict(rows, models)
    features = [visible_inputs(o) for r in rows for o in r["opts"]]
    estimates = iter(model.predict(features)) if features else iter([])
    result = []
    for r, v in zip(rows, scores, strict=True):
        raw, all_choices = rank.select(r, v, rules)
        options = []
        for a in all_choices:
            i = a["idx"]
            o = r["opts"][i]
            f = o["f"]
            prob, uncertain = next(estimates)
            veto = a["reason"]
            if not veto:
                veto = stability(Polygon(*r["start"]), Polygon(*o["shape"]), r["g"], f)
            hidden = f["tree"] >= 0.50
            # No contrast is required under a canopy. On an exposed surface require independent edge evidence.
            if (
                not veto
                and not hidden
                and (f["newcontrast"] < f["oldcontrast"] or f["newfall"] < f["oldfall"])
            ):
                veto = "weaker visible edge"
            options.append(
                dict(
                    i=i,
                    reason=veto,
                    hidden=bool(hidden),
                    visible=float(prob - uncertain),
                    score=a["score"],
                )
            )
        result.append(dict(key=r.get("key", r["id"]), initial=raw["after"], checks=options))
    return result


def choose(row, t):
    # Verify only the selected extension. Rejecting one does not license a lower-ranked move.
    if row["initial"] is None:
        return None, "no accepted extension"
    v = row["checks"][row["initial"]]
    if v["reason"]:
        return None, v["reason"]
    if v["hidden"]:
        return v["i"], "occluded"
    if v["visible"] < t:
        return None, "unsupported surface"
    return v["i"], "visible"


def train(rows):
    x = []
    y = []
    weights = []
    for r in rows:
        if r["role"] != "train":
            continue
        for o in r["opts"]:
            correct = o["precision"] > 0.9 and not o["cut"] and o["improvement"] > 0
            harm = o["precision"] < 0.65 or o["cut"] or o["improvement"] < -0.0001
            x.append(visible_inputs(o))
            y.append([int(correct), int(harm)])
            weights.append((1 + min(4, abs(o["improvement"]) * 50)) / max(4, len(r["opts"])) ** 0.5)
    m = ExtraTreesRegressor(
        n_estimators=192, random_state=45110, max_features=0.62, min_samples_leaf=4, n_jobs=2
    )
    m.fit(x, y, sample_weight=weights)
    m.n_jobs = 1
    return m, len(x), sum(v[0] for v in y)


def main():
    arr = read(native.REAL)
    for k, h in arr["files"].items():
        if digest(k) != h:
            raise ValueError("Cache changed")
    rows = arr["rows"]
    models, rules = fit.load()
    model, n, npos = train(rows)
    calib = [r for r in rows if r["role"] == "calibration"]
    predicted = classify(calib, rules, models, model)
    sweep = []
    for cut in (None, -1.0, -0.2, 0.0, 0.15, 0.25, 0.4, 0.55, 0.75, 1.01):
        live = []
        for r, p in zip(calib, predicted, strict=True):
            j = p["initial"] if cut is None else choose(p, cut)[0]
            if j is not None:
                live.append(r["opts"][j])
        sweep.append(
            dict(
                threshold=cut,
                n=len(live),
                improved=sum(s["improvement"] > 0 for s in live),
                gain=sum(s["improvement"] for s in live) / len(calib),
                harm=sum(s["improvement"] < 0 or s["cut"] or s["precision"] < 0.65 for s in live),
            )
        )
    eligible = [v for v in sweep[1:] if v["harm"] == 0 and v["threshold"] >= 0]
    best = (
        max(eligible, key=lambda z: (z["gain"], -abs(z["threshold"] - 0.25)))
        if eligible
        else sweep[-1]
    )
    if not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(model, protocol=5))
    if RULES.exists() and read(RULES)["files"][str(MODEL)] != digest(MODEL):
        raise ValueError("Drift")
    if classify(calib, rules, models, pickle.loads(MODEL.read_bytes())) != predicted:
        raise ValueError("Reload failed")
    print("Fit", n, npos, "actual", sweep[0], best)
    seal(
        RULES,
        dict(
            fit=n,
            positive=npos,
            trainRoofs=len({r["id"] for r in rows if r["role"] == "train"}),
            calibrationRoofs=len({r["id"] for r in calib}),
            thresholds=sweep,
            rule=best,
            files={
                str(k): digest(k)
                for k in [
                    __file__,
                    native.REAL,
                    native.__file__,
                    fit.FIT,
                    MODEL,
                    OUT / "predictions-lock.json",
                    OUT / "verification-plan.md",
                ]
            },
        ),
    )


def load():
    meta = read(RULES)
    for f, h in meta["files"].items():
        if digest(f) != h:
            raise ValueError(f)
    return pickle.loads(MODEL.read_bytes()), meta["rule"]["threshold"]


if __name__ == "__main__":
    main()
