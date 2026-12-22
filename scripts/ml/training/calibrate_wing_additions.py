"""Select admission of new branches against false additions from the same, fixed parent."""

import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from .. import wing_junction_choice as model
from . import calibrate_wing_junction_choice as prior
from .small_eave_returns import read, write
from .train_wing_junction_choice import WORK


def main():
    card = read(WORK / "selected.json")
    region = card["policy"]["multiple"]
    if "newBranchAudit" in card:
        region = card["newBranchAudit"]["initialMultiple"]
    opts = [
        {**region, "add": float(a), "keep": float(k), "visualFloor": float(v)}
        for a in (0.40, 0.52, 0.66, 0.82)
        for k in (0.18, 0.25, 0.32, 0.42)
        for v in (0, 0.24, 0.42, 0.58)
    ]
    opts.extend([region, dict(**region, visualFloor=0.76)])
    roofs = [r for r in prior.rows() if r["views"] > 1]
    with ProcessPoolExecutor(7) as pool:
        samples = [
            q for q in pool.map(partial(prior.eval_policy, options=opts), roofs, chunksize=2) if q
        ]
    data = np.asarray([q["values"] for q in samples])
    raw = data.sum(0)
    prevalence = card["calibration"]["populationWeights"]
    adj = (data * np.array([prevalence[str(q["positive"])] for q in samples])[:, None, None]).sum(0)
    # False additions cannot be offset by retiring other strokes. Among policies
    # meeting that budget, select for true branches, their endpoints and covered metres.
    permitted = [
        i
        for i in range(len(opts))
        if all(v[i, 8] <= 0.001 and v[i, 2] <= 0.001 for v in (raw, adj))
    ]
    if not permitted:
        raise ValueError("No policy met the false-addition budget on independent roofs")
    safe = [
        i
        for i in permitted
        if raw[i, 1] <= raw[i, 0] and adj[i, 1] <= adj[i, 0] and raw[i, 3] >= -0.1
    ]
    valid = safe or permitted

    def utility(i):
        won, lost, fp, metres, ends, _, _, whole, false_new, correct_new = adj[i]
        return (
            5 * won
            - 7 * lost
            + 0.42 * metres
            + 0.65 * ends
            + 0.5 * whole
            - 0.52 * false_new
            + correct_new
            - 0.08 * fp
        )

    k = max(valid, key=utility)
    card["policy"]["multiple"] = opts[k]
    card["newBranchAudit"] = dict(
        initialMultiple=region,
        regions=sorted({q["region"] for q in samples}),
        roofs=len(roofs),
        activeRoofs=len(samples),
        policyIndex=k,
        options=opts,
        beforeAfterMetrics=card["calibration"]["metrics"]
        + ["extraFalseAgainstCommonParent", "extraTrueAgainstCommonParent"],
        raw=raw.round(3).tolist(),
        weighted=adj.round(3).tolist(),
        metAll=bool(safe),
    )
    write(WORK / "selected.json", card)
    shutil.copyfile(WORK / "selected.json", model.MODEL.with_suffix(".json"))
    print(
        "Development roofs",
        len(roofs),
        "policy",
        opts[k],
        "raw",
        raw[k],
        "population-adjusted",
        adj[k],
        flush=True,
    )


if __name__ == "__main__":
    main()
