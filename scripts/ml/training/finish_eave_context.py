"""Offline integrity and geometry checks. Does not touch the deployed model or human records."""

import csv
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from shapely import Polygon

from .reserve_eave_context import (
    INPUT,
    OUT,
    PIN,
    PREV,
    ROOT,
    WORK,
    confirm,
    digest,
    files,
    read,
    seal,
    verify,
)

DECISION = OUT / "decision.json"


def audit():
    verify()
    confirm(read(PREV)["files"])
    for prefix in ("before", "after"):
        raw = (WORK / f"{prefix}.log").read_text()
        assert json.loads(raw[raw.index("{") :])["ok"] is True
    for file in [*OUT.glob("*.json"), WORK / "offers.json", WORK / "panel.json"]:
        if file != DECISION:
            confirm(read(file).get("files", {}))
    inputs = read(INPUT)
    earlier = read(WORK / "scored.json")
    pred = read(WORK / "predictions.json")
    final = read(WORK / "typed.json")["rows"]
    scores = read(WORK / "review.json")
    manual = read(OUT / "reviewed.json")
    roster = read(OUT / "split.json")["roles"]
    assert Counter(roster.values()) == dict(train=73, calibration=11, check=190)
    assert len(scores) == len(final) == 421 and len(earlier) == len(pred) == 190
    assert not manual["training"] and not manual["automatic"]
    assert manual["rows"].keys() == {"217", "235"}
    assert all(roster[k] == "check" for k in manual["rows"])
    rows = list(csv.DictReader((OUT / "all-results.csv").open()))
    assert (
        len(rows) == 769 and len(list(csv.DictReader((OUT / "component-review.csv").open()))) == 190
    )
    for k, r in inputs["rows"].items():
        f = inputs["photos"][k]
        assert digest(f["photo"]) == f["sha"]
        t = Polygon(*earlier[k]["reference"])
        for tag, q in [
            ("before", r["start"]),
            ("trial", pred[k]["final"]),
            ("typed", final[k]["final"]),
        ]:
            a = Polygon(*q)
            m = scores[k]["values"][tag]
            assert a.is_valid and not a.is_empty and not m["contact"]
            assert abs((t & a).area / (t | a).area - m["iou"]) < 1e-6
            assert abs(t.hausdorff_distance(a) * r["g"] - m["maxM"]) <= 0.0001
        for layer in [pred[k]["layers"], manual["rows"].get(k, {}).get("layers", [])]:
            polygons = [Polygon(*j["shape"]) for j in layer]
            assert all(p.is_valid for p in polygons)
            assert all((p & q).area < 0.0001 for p, q in combinations(polygons, 2))
        if k in manual["rows"]:
            m = manual["rows"][k]
            p = Polygon(*m["map"])
            assert p.is_valid and m["sha"] == f["sha"]
            assert p.hausdorff_distance(t) * r["g"] < 0.35
            assert not any(
                m["comparison"]["draft"][field] for field in ("falseCut", "falseAdd", "contact")
            )
        if k in ["227", "238"]:
            assert r["start"] == final[k]["final"] == pred[k]["final"]
    assert len([k for k, r in scores.items() if r["draft"]]) == 7
    assert all(
        "verified " + i in (WORK / "reload.log").read_text()
        for i in ("predict", "judge", "apply", "assess", "draft", "reviewed")
    )
    assert "289 passed" in (WORK / "tests.log").read_text()
    assert "Verified review" in (WORK / "viewer.log").read_text()
    assert (OUT / "index.html").stat().st_size > 300000
    print(
        "Verified 190 local drawings and two review-only drafts. Additional cases",
        len(scores) - 190,
    )


def main():
    audit()
    if "--seal" in sys.argv:
        here = Path(__file__).parent
        paths = [p for p in OUT.iterdir() if p != DECISION and p.is_file()]
        paths += [p for p in here.glob("*_eave_context.*") if p.is_file()]
        paths.extend(
            [
                here.parent / "eave_context.py",
                here.parent / "tests/test_eave_context.py",
                OUT.parent / "2026-12-22-eave-context.md",
                PREV,
                WORK / "offers.json",
                WORK / "panel.json",
            ]
        )
        paths.extend(ROOT.glob("*"))
        paths.extend(
            WORK / f"{tag}.log"
            for tag in ["storage", "parent", "before", "after", "tests", "reload", "viewer"]
        )
        seal(
            DECISION,
            dict(
                action="hold",
                activeParent=PIN,
                reason="Neither automatic proposal selector reduced misses. Both harmed accepted controls.",
                promotion=False,
                allowTrainingOnReplay=False,
                files=files(*paths),
            ),
        )
    if DECISION.exists():
        confirm(read(DECISION)["files"])
        print(digest(DECISION))


if __name__ == "__main__":
    main()
