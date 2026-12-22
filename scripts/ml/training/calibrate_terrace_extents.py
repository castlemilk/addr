"""Calibrate two independent endpoints agreeing on one structural boundary."""

import numpy as np

from .. import roof_local_terraces as model
from .. import roof_terrace_extents as ext
from .. import roof_terrace_relief as relief
from ..experiments.roof_benchmark.reviews import line_match_pairs
from .fit_local_terraces import roster
from .local_terrace_trial import WORK
from .small_eave_returns import write


def run():
    laser = dict(np.load(WORK / "relief-weights.npz"))
    span = dict(np.load(WORK / "extent-weights.npz"))
    cases = []
    for _, _, r in roster("validation"):
        uid = r["id"] + ".npz"
        with (
            np.load(WORK / "relief-features/validation" / uid) as a,
            np.load(WORK / "extent-features/validation" / uid) as b,
        ):
            keep = (a["s"] == 1) | (a["s"] == 2)
            if not len(b["p"]) or not keep.any():
                continue
            p = a["p"][keep]
            v, flat = relief.scores(a["x"][keep], laser)
            scores = ext.corroboration(
                p, v, b["p"], model.predict_head(b["x"], span, "extent"), 1.0
            )
            scores[flat < 0.5] = 0
            cases.append((p, scores, a["ref"].tolist(), str(a["family"])))
    checks = []
    for cut in np.arange(0.325, 0.981, 0.025):
        total = fp = roofs = pitched = 0
        for p, v, ref, family in cases:
            ii = np.flatnonzero(v >= cut)
            if not len(ii):
                continue
            keep = model.select(p[ii], np.zeros(len(ii), int), v[ii], np.ones(len(ii)), [cut], 1.0)
            hits = len(line_match_pairs(ref, p[ii[keep]].tolist()))
            total += hits
            roofs += hits > 0
            fp += len(keep) - hits
            pitched += len(keep) - hits if family == "pitched" else 0
        checks.append(
            dict(
                cut=round(float(cut), 3), matched=total, false=fp, roofs=roofs, pitchedFalse=pitched
            )
        )
    eligible = [
        v
        for v in checks
        if v["roofs"] >= 5 and v["matched"] >= 4 * v["false"] and v["pitchedFalse"] <= 3
    ]
    best = (
        max(eligible, key=lambda v: (v["matched"] - v["false"], -v["false"], v["cut"]))
        if eligible
        else None
    )
    write(WORK / "span-agreement.json", dict(selected=best, sweep=checks))
    print(best, flush=True)


if __name__ == "__main__":
    run()
