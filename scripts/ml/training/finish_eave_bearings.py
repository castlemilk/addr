"""Check the locked replay, score ledger and offline fallback."""

import csv
import sys
from collections import Counter
from pathlib import Path

from shapely import Polygon

from . import final_eave_bearings as final
from .reserve_eave_bearings import (
    INPUT,
    OUT,
    PIN,
    ROOT,
    SPLIT,
    WORK,
    confirm,
    digest,
    files,
    read,
    seal,
    verify,
)

DECISION = OUT / "decision.json"


def verify_scores():
    verify()
    for name in (
        "parts",
        "examples",
        "rules",
        "options-lock",
        "corner-rule",
        "corner-lock",
        "predictions-lock",
        "side-rule",
        "side-lock",
        "bridge-rule",
        "bridge-lock",
        "protected-lock",
    ):
        confirm(read(OUT / (name + ".json"))["files"])
    for name, data, lock, csvname in [
        ("scores", "checked", "predictions", "items"),
        ("side-scores", "side-checked", "side", "comparison"),
        ("results", "final", "bridge", "items-final"),
        ("final", "retained", "protected", "roofs"),
    ]:
        s = read(OUT / (name + ".json"))
        assert s["lock"] == digest(OUT / (lock + "-lock.json"))
        assert s["items"] == digest(WORK / (data + ".json"))
        assert s["csv"] == digest(OUT / (csvname + ".csv"))
    assert read(OUT / "photo.json")["source"] == digest(final.ITEMS)
    for w in read(INPUT)["photos"].values():
        if digest(w["photo"]) != w["sha"]:
            raise ValueError(w["photo"])
    rows = final.guard.engine.inputs()
    out = read(final.guard.PRED)
    all_data = read(final.ITEMS)
    roles = read(SPLIT)["roles"]
    assert Counter(roles.values()) == dict(train=73, calibration=11, check=252)
    with final.CSV.open() as f:
        sheet = {r["id"]: r for r in csv.DictReader(f)}
    assert sheet.keys() == rows.keys() == all_data.keys() == out.keys()
    assert len(sheet) == 775
    changed = []
    for k, v in all_data.items():
        assert roles[v["source"]] == "check"
        b = v["drawings"]["before"]
        assert b == rows[k]["start"]
        q = v["drawings"]["final"]
        assert q == out[k]["final"]
        p = Polygon(*q)
        y = Polygon(*v["truth"])
        s = v["values"]["final"]
        assert p.is_valid and not p.is_empty
        assert abs((p & y).area / (p | y).area - s["iou"]) < 1e-6
        assert abs(p.hausdorff_distance(y) * rows[k]["g"] - s["maxM"]) < 0.0001
        assert float(sheet[k]["after IoU"]) == s["iou"]
        assert not (s["falseCut"] or s["falseAdd"] or s["contact"])
        if q != b:
            assert v["group"] in ("curve_canopy", "uneven_gap")
            changed.append(k)
    assert len(changed) == 65 and sorted(changed) == sorted(read(final.REPORT)["changes"])
    assert (
        all_data["76"]["values"]["trial"]["falseAdd"] and all_data["76"]["reason"] == "sharp return"
    )
    assert all_data["101"]["values"]["axes"]["falseCut"]
    assert (
        all_data["235"]["values"]["diagnostic"]["maxM"]
        <= 0.35
        < all_data["235"]["values"]["final"]["maxM"]
    )
    assert all(read(WORK / (k + ".log"))["ok"] for k in ["before", "after"])
    assert "Reproduced" in (WORK / "reload.log").read_text()
    assert "All checks passed!" in (WORK / "tests.log").read_text()
    assert "Verified 775" in (WORK / "viewer.log").read_text()
    return read(final.REPORT)


def main():
    scores = verify_scores()
    if "--seal" in sys.argv:
        sources = [
            *Path("scripts/ml/training").glob("*_eave_bearings.*"),
            Path("scripts/ml/tests/test_eave_bearings.py"),
        ]
        saved = [p for p in OUT.iterdir() if p != DECISION and p.is_file()]
        logs = [WORK / (n + ".log") for n in ("before", "after", "tests", "reload", "viewer")]
        seal(
            DECISION,
            dict(
                parent=PIN,
                decision="Hold. Preserve the eave-pivots baseline. No live changes.",
                offline=str(final.guard.PRED),
                fallback=str(INPUT),
                model=str(ROOT),
                stats={
                    k: scores["stats"][k]["final"]
                    for k in ("edited", "accepted", "gaps", "returns")
                },
                remaining=scores["failures"],
                files=files(
                    *sources,
                    *saved,
                    *logs,
                    final.ITEMS,
                    final.guard.PRED,
                    INPUT,
                    *ROOT.glob("*.pkl"),
                ),
            ),
        )
    confirm(read(DECISION)["files"])
    print(digest(DECISION))
    print("Verified", len(read(final.ITEMS)), scores["failures"])


if __name__ == "__main__":
    main()
