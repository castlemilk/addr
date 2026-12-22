"""Validate the paired outputs and exact archive before recording a review decision."""

import csv
import math
import sys
from collections import Counter
from pathlib import Path

from shapely import Polygon

from . import canopy_eave_intersections as run
from . import judge_eave_intersections as judge
from .reserve_eave_intersections import OUT, PARENT_SHA, WORK, digest, read, seal, verify

DECISION = OUT / "decision.json"


def check():
    verify()
    stage = run.stage
    first = stage.first
    if (
        read(first.LOCK)["files"] != first.signatures()
        or read(stage.LOCK)["files"] != stage.frozen_files()
        or read(run.LOCK)["files"] != run.signature()
    ):
        raise ValueError("Prediction lock drift")
    for path in [first.fit.FIT, stage.checker.RULES]:
        for k, h in read(path)["files"].items():
            if digest(k) != h:
                raise ValueError(k)
    for name in ("before", "after"):
        guard = read(WORK / (name + ".log"))
        if not guard["ok"] or not all(r["ok"] for r in guard["checks"]):
            raise ValueError(name)
    if not all(
        t in (WORK / "checks.log").read_text()
        for t in ("248 passed", "Ran 24 tests", "All checks passed!")
    ):
        raise ValueError("Tests")
    if "Passed. All 27" not in (WORK / "viewer.log").read_text():
        raise ValueError("Photo review")
    score = read(run.SCORE)
    assert score["lock"] == digest(run.LOCK) and score["items"] == digest(run.ITEMS)
    reach = read(OUT / "reach.json")
    assert reach["scores"] == digest(run.SCORE)
    records = read(run.ITEMS)
    answers = read(run.PRED)
    assert records.keys() == answers.keys()
    assert Counter(v["group"] for v in records.values()) == dict(
        edited=56, accepted=134, previous=14, challenge=21, external=11, intact=22, damaged=132
    )
    with (OUT / "items.csv").open() as f:
        table = {v["id"]: v for v in csv.DictReader(f)}
    assert len(table) == 236
    checks = Counter()
    for k, r in records.items():
        p = Polygon(*r["drawings"]["before"])
        y = Polygon(*r["truth"])
        final = answers[k]["shape"]
        if final != r["drawings"]["final"]:
            raise ValueError((k, "rendering drift"))
        q = Polygon(*final)
        if not q.is_valid or q.is_empty or not all(map(math.isfinite, q.bounds)):
            raise ValueError((k, "bad shape"))
        metric = judge.original.measure(p, q, y, r["g"])
        v = r["values"]["final"]
        if any(v[t] != u for t, u in metric.items()):
            raise ValueError((k, "score drift"))
        if k not in table:
            assert r["group"] in ("damaged", "intact")
            continue
        assert v["iou"] == float(table[k]["finalIoU"])
        if r["group"] in ("edited", "accepted"):
            checks["withMappedPeer"] += int(int(table[k]["mappedNearby"]) > 0)
            checks["withScoredPeer"] += int(r["near"] > 0)
            if k != "219" and final != r["drawings"]["before"]:
                raise ValueError((k, "local change"))
            assert not (v["falseAdd"] or v["falseCut"] or v["contact"])
    assert round(float(table["219"]["newClearanceM"]), 2) == 0.46
    assert answers["H22b"]["chosen"] is None and records["H22b"]["values"]["verified"]["falseAdd"]
    assert len(records["208"]["passing"]) == 3 and not records["208"]["values"]["final"]["changed"]
    assert score["changed"]["target"] == ["219"] and score["changed"]["edited"] == ["219"]
    assert reach["remaining"] == dict(both=12, inward=9, outward=5)
    assert checks == dict(withMappedPeer=83, withScoredPeer=53)
    return score, reach, checks


def main():
    score, reach, checks = check()
    files = [
        Path("scripts/ml/eave_intersections.py"),
        Path("scripts/ml/tests/test_eave_intersections.py"),
        *Path("scripts/ml/training").glob("*_eave_intersections.*"),
        *[p for p in OUT.iterdir() if p.is_file() and not p.name.startswith(".") and p != DECISION],
        *[
            WORK / (tag + ".log")
            for tag in ("before", "after", "checks", "replay", "empty-check", "viewer")
        ],
        *[
            WORK / name
            for name in (
                "checked-original.py",
                "canopy-original.py",
                "narrow.png",
                "origin.png",
                "verify-cases.png",
                "impact.png",
                "altimpact.png",
            )
        ],
        run.ITEMS,
        run.PRED,
        run.stage.PRED,
        run.stage.first.PRED,
        run.stage.first.fit.MODEL,
        run.stage.checker.MODEL,
    ]
    result = dict(
        run="eave-intersections",
        parent=PARENT_SHA,
        release=False,
        status="hold",
        active="Archived original (before). Candidate available as final in the offline replay.",
        reason="One new passing edit. Existing controls unchanged. Repeated diagnostic replay. No untouched local confirmation.",
        retained={"edited": 56, "accepted": 134},
        neighbourEvidence=dict(checks),
        decisions={
            k: {s: score["stats"][k][s] for s in ("before", "final")}
            for k in ("edited", "accepted", "target", "damaged")
        },
        remaining=reach["remaining"],
        next="Propose paired inward and outward offsets at each level, first on 231, with 219, 224 and H22b protected. Require new independent spatial blocks and evaluate both full and per-level outlines.",
        files={str(k): digest(k) for k in sorted(files)},
    )
    if "--seal" in sys.argv:
        seal(DECISION, result)
    if DECISION.exists():
        if result != read(DECISION):
            raise ValueError("Decision mismatch")
        print(digest(DECISION))
    print("Verified", result["retained"], checks, reach["remaining"])


if __name__ == "__main__":
    main()
