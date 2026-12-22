"""Verify the trial and record the decision while keeping the operating baseline unchanged."""

import argparse
import json
from pathlib import Path

from . import group_surface_roles as group
from . import replay_surface_roles as replay
from . import report_surface_roles as report
from .reserve_surface_roles import (
    OUT,
    PARENT,
    PIN,
    WORK,
    confirm,
    digest,
    files,
    read,
    seal,
    verify,
)

DECISION = OUT / "decision.json"
HISTORY = OUT.parent / "2026-12-22-surface-roles.md"


def check():
    verify()
    confirm(read(PARENT)["files"])
    for f in sorted(OUT.glob("*.json")):
        confirm(read(f).get("files", {}))
    for tag in ("before", "after"):
        log = (WORK / f"{tag}.log").read_text()
        assert json.loads(log[log.index("{") :])["ok"]
    assert "299 passed" in (WORK / "tests.log").read_text()
    assert "OK. 204 records" in (WORK / "viewer.log").read_text()
    assert "Reproduced both comparisons" in (WORK / "replay.log").read_text()
    assert report.render(report.make()) == report.VIEW.read_text()
    assert replay.sheet(read(replay.assess.ITEMS)) == replay.SHEET.read_text()
    pred, review = group.review()
    assert read(group.GROUPED) == pred
    assert all(read(group.LOCK)[k] == v for k, v in review.items())
    rows = read(replay.assess.ITEMS)
    assert len(rows) == 190
    priority = [r for r in rows.values() if r["priority"]]
    assert len(priority) == 24
    assert all(r["values"]["before"] == r["values"]["scope"] for r in priority)
    for k, r in rows.items():
        revised = r["values"]["scope"]
        assert not (revised["contact"] or revised["falseAdd"] or revised["falseCut"])
        if revised["changed"]:
            assert k == "217" and revised["maxM"] <= 0.35 < r["values"]["before"]["maxM"]
        else:
            assert revised == r["values"]["before"]
    assert read(replay.assess.SCORES)["changed"] == ["217"]
    assert all((OUT / (k + ".png")).is_file() for k in ("230", "231", "239", "217", "H22c", "H24b"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    check()
    if args.seal:
        source = Path(__file__).parent
        paths = [
            HISTORY,
            *(f for f in sorted(OUT.iterdir()) if f.is_file() and f != DECISION),
            *sorted(source.glob("*_surface_roles.py")),
            source / "review_surface_roles.html",
            source / "check_surface_roles.cjs",
            source.parent / "surface_roles.py",
            source.parent / "tests" / "test_surface_roles.py",
            WORK / "scored.json",
            WORK / "review.json",
            replay.assess.REF,
            replay.judge.REFERENCE,
            PARENT,
        ]
        seal(
            DECISION,
            dict(
                decision="hold",
                parent=PIN,
                active="retained eave-context input geometry",
                release=False,
                trainingFromReplay=False,
                protected=[
                    "217",
                    "227",
                    "230",
                    "231",
                    "235",
                    "236",
                    "238",
                    "239",
                    "241",
                    "249",
                    "250",
                ],
                next="Trace canopy and fascia endpoints on separate sites. Test receding and clipped eaves against true setbacks. Keep the garage and external cover out of the target. Review cases 230, 231, 227, 233, 213. Independently label uses.",
                files=files(*paths),
            ),
        )
    confirm(read(DECISION)["files"])
    print(
        "Verified the footprint and detached layers on 190 local cases and 14 additional roofs. No release."
    )
    print(digest(DECISION))


if __name__ == "__main__":
    main()
