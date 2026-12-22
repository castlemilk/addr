"""Directly edit final geometric weights and check both models on disjoint calibration roofs."""

import numpy as np
from shapely.geometry import Polygon

from .. import roof_interior_valleys as model
from .edit_crest_weights import write_atomic_npz
from .evaluate_interior_valleys import BANK
from .terrace_rim_learning import reference_pairs
from .train_wing_valley_spans import survey_lines
from .validate_valley_geographies import digest, read, write
from .valley_outlet_sources import OUT, WORK, rosters

# Log-odds contributions. A convex corner alone supplies strong contrary evidence.
EDITS = {
    "inwardBisector": 0.78,
    "insideCorner": 0.44,
    "outwardBisector": -1.45,
    "internalJunctions": 0.44,
    "bothEndsOnRim": -0.82,
    "shortFragment": -0.68,
    "noVisibleSupport": -0.85,
}


BRANCH = {
    "repeatCorner": -0.75,
    "convexHip": -1.1,
    "localTrough": 0.55,
    "consistentDepth": 0.65,
    "shortSupport": -0.95,
    "noBrightCap": 0.55,
    "bothOnRim": -0.7,
    "veryLong": -0.9,
    "observedEnd": 0.32,
    "bothObserved": 0.38,
    "sustainedRun": 0.48,
    "transverseSeams": 0.65,
    "extrapolatedRim": -0.67,
    "unbrokenWithoutNode": 0.72,
}

JOINT = {
    "strongArm": 0.64,
    "weakerArm": 0.45,
    "squareReturn": 0.42,
    "bothSupported": 0.35,
    "extrapolation": -0.42,
    "unbalanced": -0.30,
}


def edit():
    with np.load(WORK / "fit.npz") as w:
        original = {
            **dict(w),
            "geometry": np.zeros(len(EDITS)),
            "continuation": np.zeros(len(BRANCH)),
        }
    with np.load(WORK / "pair.npz") as w:
        original.update({"pair_" + k: v for k, v in w.items()})
    original["joint"] = np.zeros(len(JOINT))
    edited = {
        **original,
        "joint": np.asarray(list(JOINT.values())),
        "geometry": np.asarray(list(EDITS.values())),
        "continuation": np.asarray(list(BRANCH.values())),
    }
    file = model.MODEL.with_suffix(".npz")
    targets = {r["id"]: survey_lines(r, "valley") for r in rosters()["calibration"]}
    groups = []
    for uid, sig in read(BANK / "calibration.json").items():
        base = BANK / "calibration" / uid
        if [digest(base.with_suffix(z)) for z in (".json", ".npz")] != sig:
            raise ValueError("Calibration record changed")
        case = read(base.with_suffix(".json"))
        with np.load(base.with_suffix(".npz")) as a:
            if not len(a["p"]):
                continue
            groups.append((case, a["p"], a["x"], int(a["n"]), a["hit"], targets[uid]))
    thresholds = 1 / (1 + np.exp(-np.arange(0.0, 2.51, 0.25)))
    policy = dict(reviewOpen=0.12, review=0.008, jointMinimum=0.80)
    stats = {}
    for name, weights in (("trained", original), ("edited", edited)):
        events = []
        survivors = []
        pairs = []
        for r, p, x, n, hit, ref in groups:
            # Score once, keep exact per-roof ordering and check final structural conflicts.
            roof = Polygon(r["shape"]["ring"], r["shape"]["holes"])
            before = r["graph"]
            result = model.selection(
                before, roof, r["g"], (p, x, n), {**policy, "minimum": 0.23}, weights
            )
            if not result.get("interiorValleys"):
                continue
            rec = result["interiorValleys"]
            old = model.previous(before)
            for j, q in enumerate(old):
                if q["id"] in rec["review"]:
                    events.append((-1, hit[n + j]))
            for q in rec["added"]:
                k = np.linalg.norm(p[:n] - np.asarray(q["points"]) * r["g"], axis=(1, 2)).argmin()
                if q.get("joint"):
                    paired = reference_pairs([np.array(q["points"]) * r["g"]], ref).any()
                    pairs.append(bool(paired))
                    continue
                events.append((q["score"], hit[k]))
                survivors.append(np.r_[q["score"], hit[k], len(before.get("roofFaces", [])), x[k]])
        scores, hit = np.asarray(events).T
        np.save(WORK / (name + "-offers.npy"), survivors)
        grid = []
        for threshold in thresholds:
            take = scores >= threshold
            grid.append(
                dict(
                    minimum=round(float(threshold), 6),
                    correct=int(hit[take].sum()),
                    extra=int((1 - hit[take]).sum()),
                )
            )
        stats[name] = dict(
            grid=grid,
            joinedMatches=sum(pairs),
            joinedExtra=len(pairs) - sum(pairs),
            demoted=int((scores < 0).sum()),
            demotedMatches=int(hit[scores < 0].sum()),
        )
        print(name, stats[name], flush=True)
    # Spend at most half the false-line reduction from the layout review.
    saved = stats["edited"]["demoted"] - stats["edited"]["demotedMatches"]
    viable = [
        q
        for q in stats["edited"]["grid"]
        if q["correct"]
        and q["extra"]
        <= min(1.4 * (q["correct"] + stats["edited"]["joinedMatches"]), saved * 0.5)
        - stats["edited"]["joinedExtra"]
    ]
    if not viable:
        raise ValueError("No positive calibration point")
    # Prefer recovery within the budget, with fewer false lines breaking ties.
    chosen = max(viable, key=lambda q: (q["correct"], -q["extra"]))
    policy["minimum"] = chosen["minimum"]
    write_atomic_npz(file, edited)
    report = dict(
        pairTraining=read(OUT / "branch-development.json"),
        version=model.VERSION,
        sha256=digest(file),
        training=read(OUT / "development.json"),
        edits=dict(existing=EDITS, continuation=BRANCH, joint=JOINT),
        policy=policy,
        calibration=stats,
    )
    write(model.MODEL.with_suffix(".json"), report)
    write(OUT / "weights.json", report)
    print(policy)


if __name__ == "__main__":
    edit()
