"""Revalidate the records and make a content-addressed offline decision."""

import csv
import sys
from collections import Counter
from pathlib import Path

from shapely import Polygon

from .reserve_run_offsets import CACHE, OUT, PIN, ROOT, WORK, digest, read, seal, verify

DECISION = OUT / "decision.json"


def main():
    verify(full=True)
    for name in ("fit", "selection", "frame", "predictions-lock", "frame-lock", "protected-lock"):
        for f, h in read(OUT / (name + ".json"))["files"].items():
            if digest(f) != h:
                raise ValueError(f)
    raw = read(OUT / "results.json")
    assert raw["items"] == digest(WORK / "review.json")
    assert raw["lock"] == digest(OUT / "protected-lock.json")
    results = read(WORK / "review.json")
    pred = read(WORK / "protected.json")
    previous = read(CACHE / "canopy-items.json")
    assert results.keys() == pred.keys() and len(results) == 405
    with (OUT / "items.csv").open() as f:
        rows = {
            z["id"]: z
            for z in csv.DictReader(f)
            if z["stage"] == "final" and z["reference"] != "prior AI"
        }
    assert rows.keys() == results.keys()
    assert Counter(z["group"] for z in results.values()) == dict(
        edited=56, accepted=134, challenge=21, external=11, previous=14, held=92, archive=77
    )
    still = {}
    for k, z in results.items():
        v = z["values"]["final"]
        p = Polygon(*pred[k]["final"])
        y = Polygon(*z["truth"])
        assert z["drawings"]["final"] == pred[k]["final"] and p.is_valid and not p.is_empty
        assert abs((p & y).area / (p | y).area - v["iou"]) < 1e-6
        assert not (v["contact"] or v["falseCut"] or v["falseAdd"])
        assert float(rows[k]["iou"]) == v["iou"]
        if k in previous:
            assert z["truth"] == previous[k]["truth"]
            assert z["drawings"]["before"] == previous[k]["drawings"]["final"]
            if k != "235":
                assert z["drawings"]["before"] == pred[k]["final"]
        if z["group"] == "edited" and v["maxM"] > 0.35:
            still[k] = z
    assert len(still) == 44 and all(
        all(t["maxM"] > 0.35 for t in z["trials"]) for z in still.values()
    )
    assert results["235"]["values"]["final"]["iou"] > 0.95
    assert results["104"]["values"]["separate"]["falseCut"]
    assert results["probe0139"]["values"]["separate"]["falseAdd"]
    limits = read(OUT / "limitations.json")["edits"]
    assert still.keys() == limits["cases"].keys()
    for name in ("before", "after"):
        assert read(WORK / (name + ".log"))["ok"]
    assert "Reproduced" in (WORK / "replay.log").read_text()
    assert "Verified cases" in (WORK / "viewer.log").read_text()
    assert "All checks passed!" in (WORK / "tests.log").read_text()
    files = [
        Path("scripts/ml/run_offsets.py"),
        Path("scripts/ml/tests/test_run_offsets.py"),
        *Path("scripts/ml/training").glob("*_run_offsets.*"),
        *[p for p in OUT.iterdir() if p.is_file() and not p.name.startswith(".") and p != DECISION],
        *[
            WORK / (s + ".log")
            for s in ("before", "after", "tests", "viewer", "replay", "audit", "parent")
        ],
        *[
            WORK / (s + ".json")
            for s in (
                "review",
                "items",
                "predictions",
                "offers",
                "protected",
                "paired",
                "inputs",
                "artificial-truth",
                "split-output",
                "development",
            )
        ],
        *[
            WORK / (s + ".png")
            for s in ("grid", "worst", "paired", "recovery", "conflict", "control", "phone")
        ],
        *[ROOT / (s + ".pkl") for s in ("colour", "choice", "frame")],
    ]
    record = dict(
        run="run-offsets",
        status="hold",
        release=False,
        parent=PIN,
        active="No live changes. Offline final in review.json, before is the frozen eave-intersections output.",
        reason="Partial gain on 235. No additional passing human edit. Post-review veto with no fresh human evaluation.",
        decisions={
            k: {s: raw["stats"][k][s] for s in ("before", "final")}
            for k in ("edited", "target", "accepted", "damaged", "pair", "one", "intact")
        },
        remaining=limits["counts"],
        retained={"edited": 56, "accepted": 134},
        next="Learn the positions of both endpoints of an eave with a shared orientation for each roof level. Separate corner creation from alignment. Use a new human block after locking the model.",
        files={str(p): digest(p) for p in sorted(files)},
    )
    if "--seal" in sys.argv:
        seal(DECISION, record)
    if DECISION.exists():
        if read(DECISION) != record:
            raise ValueError("Decision changed")
        print(digest(DECISION))
    print("Verified offline outputs", record["remaining"])


if __name__ == "__main__":
    main()
