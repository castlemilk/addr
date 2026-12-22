"""Label-only audit. A geometric lower bound on errors that registration alone cannot fix."""

import numpy as np
from scipy.optimize import linprog
from shapely import Point

from . import judge_corner_anchors as judge
from . import run_corner_anchors as run
from .run_corner_anchors import OUT, digest, io, read, save


def lower_bound(p, y, g):
    # Projection onto a unit vector cannot increase the Hausdorff distance.
    # A common translation contributes the same dot product to every point.
    angle = np.arange(360) * np.pi / 180
    directions = np.column_stack([np.cos(angle), np.sin(angle)])

    def support(s):
        return (directions @ np.array(s.exterior.coords).T).max(1) * g

    dist = support(y) - support(p)
    matrix = np.vstack([directions, -directions])
    fit = linprog(
        [0.0, 0.0, 1.0],
        A_ub=np.column_stack([matrix, -np.ones(len(matrix))]),
        b_ub=np.r_[dist, -dist],
        bounds=[(None, None), (None, None), (0, None)],
        method="highs",
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return float(fit.fun)


def report():
    if read(run.LOCK)["output"] != digest(run.PRED):
        raise ValueError("Prediction drift")
    pred = {r["code"]: r for r in read(run.PRED) if r["kind"] == "local"}
    cases = []
    for r in read(judge.DETAIL)["edited"]:
        if r["values"]["before"]["maxM"] <= 0.35:
            continue
        z = pred[r["code"]]
        p, y = io.poly(z["shapes"]["before"]), io.poly(r["truth"])
        g = z["g"]
        bound = lower_bound(p, y, g)
        a = np.array(p.exterior.coords)[:-1]
        far = np.array([Point(x).distance(y.boundary) * g > 0.35005 for x in a])
        single = any(not np.delete(far, [i, (i + 1) % len(a)]).any() for i in range(len(a)))
        cases.append(
            dict(
                number=r["number"],
                code=r["code"],
                maxM=r["values"]["before"]["maxM"],
                minGapM=round(bound, 5),
                translationRuledOut=bound > 0.35005,
                farVertices=int(far.sum()),
                oneSideInsufficient=not single,
                anySavedPass=any(v["maxM"] <= 0.35 for v in r["values"].values()),
                fusedOffer=r["audit"]["arms"]["fused"]["count"] > 0,
            )
        )
    return dict(
        labelOnly=True,
        n=len(cases),
        summary={
            k: sum(int(r[k]) for r in cases)
            for k in ["translationRuledOut", "oneSideInsufficient", "anySavedPass", "fusedOffer"]
        },
        cases=cases,
    )


if __name__ == "__main__":
    result = report()
    path = OUT / "scope.json"
    if not path.exists():
        save(path, result)
    if read(path) != result:
        raise ValueError("Diagnosis drift")
    print(result["summary"])
    for r in result["cases"]:
        if r["number"] in [250, 224, 248]:
            print(r)
