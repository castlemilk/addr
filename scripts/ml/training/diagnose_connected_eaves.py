"""How much can any translation explain? Reference access is confined to post-score diagnosis."""

import json

import numpy as np
from scipy.optimize import linprog
from shapely.affinity import translate

from . import final_connected_eaves as audit
from .reserve_connected_eaves import OUT, digest, read, save

source = audit.run.source
REPORT = OUT / "endpoint-alignment.json"


def support(p, n):
    return (n @ np.asarray(p.exterior.coords).T).max(axis=1)


def bound(p, y, g):
    # If two translated boundaries are within t, every support line must be within t.
    # These inequalities are necessary and do not assume the roof is convex.
    angle = np.arange(96) * np.pi / 48
    n = np.column_stack([np.cos(angle), np.sin(angle)])
    d = g * (support(y, n) - support(p, n))
    matrix = np.column_stack([np.r_[n, -n], -np.ones(2 * len(n))])
    lp = linprog(
        [0.0, 0.0, 1.0],
        A_ub=matrix,
        b_ub=np.r_[d, -d],
        bounds=[(None, None), (None, None), (0, None)],
        method="highs",
    )
    if not lp.success:
        raise ValueError("Invalid projection")
    # For an illustration pick the least-squares displacement from these same lines.
    delta = np.linalg.lstsq(n, d, rcond=None)[0]
    q = translate(p, *(delta / g))
    measured = audit.score.grade.measure(p, q, y, g)
    return dict(
        minimum=float(lp.x[-1]), shiftM=delta.tolist(), maxM=measured["maxM"], iou=measured["iou"]
    )


def report():
    if digest(audit.DETAIL) != read(audit.REPORT)["files"][str(audit.DETAIL)]:
        raise ValueError("Bad judge")
    rows = read(audit.DETAIL)["edited"]
    runs = {r["code"]: r for r in audit.run.merge()["local"]}
    result = {}
    for r in rows:
        item = runs[r["code"]]
        shapes = item["shapes"]
        y = source.poly(r["truth"])
        result[str(r["number"])] = {
            k: bound(source.poly(shapes[k]), y, item["g"]) for k in ("before", "after", "cover")
        }
    failed = [str(r["number"]) for r in rows if r["values"]["after"]["maxM"] > 0.35]
    choices = [
        "calibrated",
        "native",
        "joint",
        "geometry",
        "registered",
        "cover",
        "after",
        "first",
        "unrestricted",
        "partial",
    ]
    return dict(
        assessmentOnly=True,
        misses=len(failed),
        cannotTranslate=sum(result[n]["after"]["minimum"] > 0.350001 for n in failed),
        fitWithin=sum(result[n]["after"]["maxM"] <= 0.35 for n in failed),
        noPassingOption=sum(
            min(r["values"][k]["maxM"] for k in choices) > 0.35
            for r in rows
            if str(r["number"]) in failed
        ),
        records=result,
    )


if __name__ == "__main__":
    out = report()
    save(REPORT, out)
    print(json.dumps({k: v for k, v in out.items() if k != "records"}))
    for n in ("236", "250", "231", "243"):
        print(n, out["records"][n]["after"])
