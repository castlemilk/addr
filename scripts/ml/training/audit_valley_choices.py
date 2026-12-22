"""Audit only sealed predictions. No surveyed line enters the model."""

import csv
from collections import Counter

import numpy as np
from shapely.geometry import LineString, Polygon

from .. import roof_valley_choices as model
from . import evaluate_valley_choices as trial
from .audit_valley_outlets import verified
from .terrace_rim_learning import reference_pairs
from .validate_valley_geographies import digest, read

BASE = "http://127.0.0.1:3008/scenes/photo-review/wider-roof-validation?model=valleychoices#"


def reasons(case, indices):
    uid = case["id"]
    path = trial.RECORDS / "test" / uid
    graph = read(path.with_suffix(".json"))
    r, roof, bank = trial.load(trial.prior.BANK / "test" / uid)
    g = r["g"]
    p, x, n = bank
    policy = model.registered()[0]["policy"]
    confidence = np.load(path.with_suffix(".npy"))
    eligible = {i for i, _, _ in model.alternatives(bank, confidence, policy, graph, g)}
    relaxed = {**policy, "minimum": 0, "corroboration": 0}
    shape_checks = {i for i, _, _ in model.alternatives(bank, confidence, relaxed, graph, g)}
    hit = reference_pairs(p[:n], np.asarray(case["reference"]) * g)
    for j in sorted(indices):
        candidates = set(map(int, np.flatnonzero(hit[:, j])))
        if not candidates:
            raise ValueError("Missing original candidate")
        passed = candidates & eligible
        if j in case["recovered"]:
            resolution = "recovered"
        elif any(model.attach(graph, p[i], roof, g, 0.5) is not None for i in passed):
            resolution = "another choice or mixed roof"
        elif passed:
            resolution = "placement conflict or different endpoint"
        elif candidates & shape_checks:
            resolution = "below selection threshold"
        elif not any(model.attach(graph, p[i], roof, g, 0.5) is not None for i in candidates):
            resolution = "no clear path through existing layout"
        elif all(x[i, 0] < policy["minSpan"] for i in candidates):
            resolution = "short return without a supported ridge stop"
        elif all(x[i, 1] <= 0.89 for i in candidates):
            resolution = "off the expected diagonal"
        else:
            resolution = "endpoint or repeat support insufficient"
        yield dict(
            roof=case["name"],
            id=uid,
            reference=j + 1,
            lengthMetres=round(LineString(case["reference"][j]).length * g, 3),
            candidates=len(candidates),
            shortlisted=len(passed),
            strongestContextScore=round(float(max(confidence[i, 1] for i in candidates)), 4),
            family=case["before"]["family"],
            result=resolution,
            review=BASE + uid,
        )


def audit():
    report = read(trial.OUT / "comparison.json")
    if (
        digest(trial.FROZEN / "seal.json") != report["seal"]
        or report["model"] != trial.fingerprint()
    ):
        raise ValueError("Stale scores")
    rows = verified(trial.OUT / "cases.jsonl.gz", report["casesSha256"])
    old = trial.prior.OUT
    original = {
        c["id"]: c
        for c in verified(old / "cases.jsonl.gz", read(old / "comparison.json")["casesSha256"])
    }
    reserved = [(c["id"], c["sha"], c["tile"]) for c in rows]
    reserved.extend(
        (r["id"], r["image"]["sha256"], r["tile"])
        for r in read(trial.prior.data.WORK / "confirmation/roster.json")
    )
    sets = [set(group) for group in zip(*reserved, strict=True)]
    for split in ["train", "calibration"]:
        labels = verified(
            old / (split + "-annotations.jsonl.gz"),
            model.registered()[0]["training"][split]["sha256"],
        )
        for seen, key in zip(sets, ("id", "sha", "tile"), strict=True):
            keys = {c[key] for c in labels}
            if keys & seen:
                raise ValueError("Split overlap " + key)
            seen.update(keys)
    register = []
    corners = []
    for c in rows:
        parent = original[c["id"]]
        if (
            c["before"] != parent["after"]
            or c["reference"] != parent["reference"]
            or c["sha"] != parent["sha"]
        ):
            raise ValueError("Baseline or marks changed")
        if c["lost"]:
            raise ValueError("Dropped a matched valley " + c["id"])
        if c["group"] == "survey":
            idx = set(parent["newCandidates"]) - set(parent["recovered"])
            if idx:
                register.extend(reasons(c, idx))
        border = c.get("boundary") or {}
        fit = border.get("cornerFit")
        if not fit:
            continue
        ring = Polygon(border["ring"], border["holes"])
        hip = fit["hip"]
        if (
            not ring.is_valid
            or fit["point"] not in border["ring"]
            or any(t in border["ring"] for t in fit["oldCut"])
        ):
            raise ValueError("Corner still cut")
        if (
            border["returnFit"] != parent["boundary"]["returnFit"]
            or border["apex"] != parent["boundary"]["apex"]
        ):
            raise ValueError("Changed the earlier front or canopy corner")
        for arm in ("before", "after"):
            lines = {q["id"]: q for q in c[arm]["lines"]}
            line = lines.pop(hip)
            if arm == "before":
                previous = lines
            elif lines != previous or fit["point"] not in line["points"]:
                raise ValueError("Unexpected change to a fold")
        if not all(
            ring.buffer(0.001 / c["g"]).covers(LineString(q["points"])) for q in c["after"]["lines"]
        ):
            raise ValueError("Line outside roof")
        corners.append(c["id"])
    if trial.common.GREEN not in corners or len(register) != 38:
        raise ValueError("Missing test case")
    register.sort(key=lambda r: (r["result"] == "recovered", -r["lengthMetres"], r["id"]))
    with (trial.OUT / "skipped-valleys.csv").open("w", newline="") as f:
        output = csv.DictWriter(f, fieldnames=register[0].keys())
        output.writeheader()
        output.writerows(register)
    print(len(reserved), "held drawings checked", Counter(d["result"] for d in register), corners)


if __name__ == "__main__":
    audit()
