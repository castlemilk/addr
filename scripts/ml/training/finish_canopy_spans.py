"""Verify the completed comparison and its no-release decision without loading the estimators."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

OUT = Path("docs/roof-model-loops/canopy-spans")
WORK = Path(".run/roof-model-loop/canopy-spans")
HISTORY = OUT.parent / "2026-12-22-canopy-spans.md"
DECISION = OUT / "decision.json"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def check():
    split = read(OUT / "split.json")
    parent = OUT.parent / "surface-roles/decision.json"
    assert (
        split["parent"]
        == digest(parent)
        == "02a7736c744ec61eb20d016032173f670e2ef94d91f68ab19049f434e4bc085f"
    )
    for name in ("before", "after"):
        text = (WORK / (name + ".log")).read_text()
        assert json.loads(text[text.index("{") :])["ok"]
    tests = (WORK / "tests.log").read_text()
    assert "313 passed" in tests and "Ran 24 tests" in tests and "All checks passed!" in tests
    assert "OK. 190 local photos" in (WORK / "viewer.log").read_text()
    assert "Reproduced all predictions and comparisons" in (WORK / "replay.log").read_text()
    report = read(OUT / "results.json")
    rows = read(WORK / "graded.json")
    with (OUT / "local.csv").open() as f:
        table = {r["case"]: r for r in csv.DictReader(f)}
    local = {k: r for k, r in rows.items() if r["mode"] == "local"}
    assert len(table) == 190 and table.keys() == local.keys()
    assert set(read(OUT / "readings.json")["items"]) == {"230", "231", "227", "233", "213"}
    for k, v in local.items():
        assert v["drawings"]["final"] == v["drawings"]["previous"]
        assert v["values"]["final"] == v["values"]["previous"]
        assert v["values"]["final"]["iou"] == float(table[k]["final_iou"])
        assert not v["increment"]["final"]["changed"]
        assert not (v["increment"]["final"]["contact"] or v["increment"]["final"]["falseAdd"])
        if v["priority"]:
            assert v["options"]["rawPass"] == 0
            assert v["values"]["final"]["maxM"] > 0.35
    assert [k for k, r in local.items() if r["values"]["final"]["changed"]] == ["217"]
    assert report["edited"]["passingEligible"] == ["247/local"]
    assert report["edited"]["metrics"]["combined"]["falseAdd"] == 5
    assert report["accepted"]["metrics"]["combined"]["falseAdd"] == 2
    assert (
        local["76"]["increment"]["routed"]["falseAdd"] and local["76"]["reason"] == "protect recess"
    )
    assert report["archive-raw"]["changed"] == ["H22c/raw"]
    for k, expected in {
        "edited": (56, 42, 0.920121),
        "accepted": (134, 0, 1.0),
        "multiple": (24, 24, 0.914673),
        "focus": (5, 5, 0.87674),
    }.items():
        v = report[k]["metrics"]["final"]
        assert (v["n"], v["misses"], v["iou"]) == expected
        assert not (v["falseAdd"] or v["falseCut"] or v["contacts"] or v["lost"])
    for k in ["archive-intact-setback", "archive-body-setback", "setback-intact-setback"]:
        assert not report[k]["changed"]
    for k in ("230", "231", "227", "233", "213", "reject-76", "reject-218", "stress", "corner"):
        assert (OUT / (k + ".png")).stat().st_size > 10000
    return report


def manifest():
    here = Path("scripts/ml")
    paths = [p for p in OUT.iterdir() if p.is_file() and p != DECISION]
    paths += list((here / "training").glob("*_canopy_spans.*"))
    paths += [here / "canopy_spans.py", here / "tests/test_canopy_spans.py", HISTORY]
    paths += [
        WORK / p
        for p in (
            "graded.json",
            "review.json",
            "comparison.json",
            "tests.log",
            "viewer.log",
            "replay.log",
            "before.log",
            "after.log",
            "storage.log",
            "recheck.log",
        )
    ]
    signed = {}
    # Inference and replay also check every raw chip and every upstream input.
    for path in OUT.glob("*.json"):
        if path != DECISION:
            for key, value in read(path).get("files", {}).items():
                if key in signed and signed[key] != value:
                    raise ValueError(key)
                signed[key] = value
    for path in sorted(paths):
        signed.setdefault(str(path), digest(path))
    for entry in read(OUT / "context.json").values():
        signed[entry["frame"][0]] = entry["sha"]
    return signed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal", action="store_true")
    cfg = parser.parse_args()
    results = check()
    files = manifest() if cfg.seal else read(DECISION)["files"]
    for f, h in files.items():
        if digest(f) != h:
            raise ValueError(f)
    record = dict(
        parent=read(OUT / "split.json")["parent"],
        decision="hold",
        activeChanged=False,
        reason="No new local passes. Keep the active model. Do not feed replays or the five exposed drafts into training.",
        nextTest="Fit both inward and outward edges after checking capture alignment and target level.",
        scores={
            k: results[k]["metrics"]["final"] for k in ("edited", "accepted", "multiple", "focus")
        },
        files=files,
    )
    if cfg.seal and not DECISION.exists():
        with DECISION.open("x") as f:
            json.dump(record, f, sort_keys=True, indent=2)
    if read(DECISION) != record:
        raise ValueError("Decision drift")
    print("Verified 56 edits, 134 controls, five drafts and 24 priority misses. Hold.")
    print(digest(DECISION))


if __name__ == "__main__":
    main()
