"""Verify original hashes, reproduce scores, and explicitly withhold a regressing model."""

import json
from pathlib import Path

from . import assess_eave_height as levels
from . import judge_eave_height as judge
from . import score_eave_height as score
from .reserve_eave_height import OUT, PRIOR, digest, gate, read, save

PIN = "c3a8e38a724e2da713eef111e251ff31bc6207ba3f3e5ee93652bfeaa3498541"
RESULT = OUT / "decision.json"


def verify():
    if digest(judge.REPORT) != PIN or digest(gate.judge.REPORT) != gate.PIN:
        raise ValueError("Changed report")
    for split in ("train", "calibration"):
        meta = read(OUT / (split + ".json"))
        if any(digest(Path(f)) != h for f, h in meta["files"].items()):
            raise ValueError("Training mesh changed")
    # A fresh geometry emits coordinate tuples. Compare the exact persisted representation.
    for source in (judge.trial.first, judge.trial):
        if json.loads(json.dumps(list(source.local()), allow_nan=False)) != read(source.LOCAL):
            raise ValueError(f"Local prediction replay failed for {source.LOCAL}")
    for module in [levels, score, judge]:
        metrics, items = module.evaluate()
        if module == levels:
            path = levels.CASES
            record = dict(
                predictions=digest(levels.run.LOCK), metrics=metrics, records=digest(path)
            )
        else:
            path = module.DETAIL
            record = dict(**metrics, details=digest(path))
        if json.loads(json.dumps(record, allow_nan=False)) != read(module.REPORT) or json.loads(
            json.dumps(items, allow_nan=False)
        ) != read(path):
            raise ValueError(f"Scores or saved rows changed for {module.REPORT}")
    local = read(score.REPORT)["metrics"]
    keep = {
        a["code"]
        for a in read(PRIOR / "extent.json")["audit"]
        if a["number"] in (226, 227, 238, 243)
    }
    if len(keep) != 4 or any("full" in v for v in read(judge.trial.LOCAL) if v["code"] in keep):
        raise ValueError("Protected footprint changed")
    a = local["edited"]
    reasons = []
    if local["accepted"]["changes"] or a["after"]["falseAdd"] or a["lost"] or a["worse"]:
        reasons.append("Local regression")
    if a["after"]["misses"] >= a["before"]["misses"] or a["after"]["iou"] <= a["before"]["iou"]:
        reasons.append("No improvement on edits")
    if a["extraDelta"] > 0:
        reasons.append("More area outside human edits")
    for name, s in read(judge.REPORT)["results"].items():
        if name == "citiesFirst":
            continue
        if s["intact"]["after"]["wrong"] or s["separate"]["after"]["wrong"]:
            reasons.append("Wrong level assignment in " + name)
        if "clean" in s and s["clean"]["after"]["falseAdd"]:
            reasons.append("False extension in " + name)
    return reasons


if __name__ == "__main__":
    issues = verify()
    save(
        RESULT,
        dict(
            report=PIN,
            code=digest(Path(__file__)),
            reasons=issues,
            decision="hold" if issues else "review",
        ),
    )
    print(issues)
