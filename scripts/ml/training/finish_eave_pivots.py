"""Verify retained geometry and all score paths, including rejected post-review alternatives."""

import csv
import sys
from collections import Counter
from pathlib import Path

from shapely import Polygon

from .reserve_eave_pivots import (
    INPUT,
    OUT,
    PIN,
    ROOT,
    WORK,
    base,
    confirm,
    digest,
    read,
    seal,
    verify,
)

DECISION = OUT / "decision.json"


def check():
    verify()
    for f in (
        "lines",
        "training",
        "selection",
        "offers",
        "predictions-lock",
        "revised-lock",
        "tilt",
        "joint-stable-lock",
    ):
        confirm(read(OUT / (f + ".json"))["files"])
    assert read(OUT / "lines.json")["profile_sha"] == digest("scripts/ml/eave_pivots.py")
    for scores, items, lock in [
        ("results", "review", "predictions-lock"),
        ("final", "checked", "revised-lock"),
        ("comparison-stable", "comparison", "joint-stable-lock"),
    ]:
        r = read(OUT / (scores + ".json"))
        assert (
            digest(OUT / (lock + ".json")) == r["lock"]
            and digest(WORK / (items + ".json")) == r["items"]
        )
    # Preserve the failed unrounded replay and the stable replacement as separate artefacts.
    old = read(WORK / "joint.json")
    for z in old.values():
        if "angleScore" in z:
            z["angleScore"] = round(z["angleScore"], 7)
    assert old == read(WORK / "joint-stable.json")
    early = read(OUT / "comparison.json")
    assert early["items"] == r["items"] and early["stats"] == r["stats"]
    assert (
        digest(WORK / "first-joint.py")
        == read(OUT / "joint-lock.json")["files"][
            str(Path("scripts/ml/training/joint_eave_pivots.py").resolve())
        ]
    )
    assert all(read(WORK / (tag + ".log"))["ok"] for tag in ("before", "after"))
    assert "Reproduced" in (WORK / "replay.log").read_text()
    assert "All checks passed!" in (WORK / "tests.log").read_text()
    assert "Verified all groups" in (WORK / "viewer.log").read_text()
    source = read(INPUT)
    parent = read(base.WORK / "review.json")
    protected = read(WORK / "revised.json")
    records = read(WORK / "checked.json")
    split = read(OUT / "split.json")
    assert Counter(split["roles"].values()) == dict(check=252, calibration=11, train=73)
    assert len(records) == 623 and records.keys() == protected.keys()
    with (OUT / "items.csv").open() as f:
        table = {r["key"]: r for r in csv.DictReader(f) if r["view"] == "final"}
    assert records.keys() == table.keys()
    changed = []
    for k, z in records.items():
        pred = z["drawings"]["final"]
        b = z["values"]["final"]
        p, y = Polygon(*pred), Polygon(*z["truth"])
        assert p.is_valid and not p.is_empty
        assert pred == protected[k]["final"]
        assert float(table[k]["iou"]) == b["iou"]
        assert abs((p & y).area / (p | y).area - b["iou"]) < 1e-6
        assert not (b["falseAdd"] or b["falseCut"] or b["contact"])
        assert split["roles"][z["source"]] == "check"
        if k in parent:
            assert z["truth"] == parent[k]["truth"]
            assert (
                z["drawings"]["before"]
                == parent[k]["drawings"]["final"]
                == source["rows"][k]["start"]
            )
            if pred != z["drawings"]["before"]:
                changed.append(k)
    assert sorted(changed) == ["208", "H25a"]
    assert records["208"]["values"]["final"]["maxM"] < 0.35
    assert records["235"]["values"]["diagnostic"]["falseAdd"] and not records["235"]["passes"]
    assert all(records[k]["values"]["trial"]["falseAdd"] for k in ["test0043", "test0055"])
    score = read(OUT / "final.json")
    assert score["stats"]["edited"]["final"]["misses"] == 43
    assert score["stats"]["accepted"]["final"]["changed"] == 0
    assert r["stats"]["new"]["final"]["falseCut"] == 2
    assert r["stats"]["new"]["final"]["falseAdd"] == 1
    return score


def main():
    scores = check()
    paths = [
        Path("scripts/ml/eave_pivots.py"),
        Path("scripts/ml/eave_chains.py"),
        Path("scripts/ml/tests/test_eave_pivots.py"),
        *Path("scripts/ml/training").glob("*_eave_pivots.*"),
        *[p for p in OUT.iterdir() if p.is_file() and p != DECISION and not p.name.startswith(".")],
        *ROOT.glob("*.pkl"),
        *[
            p
            for p in WORK.iterdir()
            if p.is_file() and p.suffix in (".png", ".py", ".pkl", ".json")
        ],
        *[
            WORK / (tag + ".log")
            for tag in (
                "before",
                "after",
                "parent",
                "tests",
                "viewer",
                "replay",
                "unstable",
                "stability",
                "storage",
            )
        ],
    ]
    current = dict(
        run="eave-pivots",
        status="hold",
        release=False,
        parent=PIN,
        active="Live model unchanged. Use revised.json and checked.json for the offline result. The tilt trial was rejected.",
        reason="One additional passing human edit, disputed photo alignment, post-review calibration, no new human block.",
        retained=dict(edited=56, accepted=134),
        decisions={
            k: {s: scores["stats"][k][s] for s in ("before", "final")}
            for k in ("edited", "accepted", "target", "new", "prior_clean", "prior_damage")
        },
        remaining=scores["failures"]["edited"],
        next="Train whole-level axes and uncertainty in camera shift with paired native eaves. Recheck 235, 208, 226, 229 and 247. Freeze predictions on unseen physical sites before a new human comparison.",
        files={str(p): digest(p) for p in sorted(paths)},
    )
    if "--seal" in sys.argv:
        seal(DECISION, current)
    if DECISION.exists():
        if read(DECISION) != current:
            raise ValueError("Decision mismatch")
        print(digest(DECISION))
    print("Verified", current["retained"], current["remaining"])


if __name__ == "__main__":
    main()
