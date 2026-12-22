"""Compare both eave selectors on identical, registered crops before reading targets."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .. import roof_strip_junctions as engine
from . import check_eave_strips as previous
from .eave_junction_samples import OUT, WORK, checked_inputs, read, stream, write


def predict(row):
    cv2.setNumThreads(1)
    before = previous.predict(row)
    if before.get("baseline"):
        return before, before
    after = engine.scan(
        previous.image(row),
        previous.footprint(row["eave"]),
        row["metresPerPixel"],
        before["proposal"],
    )
    return before, after


def predict_all(groups):
    predictions = {}
    with ProcessPoolExecutor(4) as pool:
        for name, rows in groups.items():
            predictions[name] = {
                r["id"]: pair
                for r, pair in zip(rows, pool.map(predict, rows, chunksize=12), strict=True)
            }
            print(name, len(rows), flush=True)
    write(WORK / "predictions.json", predictions)
    return predictions


BAD = {"intact cut", "upper loss", "no gain"}


def references(name):
    if name == "benchmark":
        file = previous.gate.OUT / "annotations.jsonl.gz"
    else:
        file = (OUT if name in ("fresh", "replication") else previous.OUT) / (
            name + "-labels.jsonl.gz"
        )
    return {z["id"]: z for z in stream(file)}


def summary(rows):
    graded = [s for s in rows if s["role"] != "review"]
    separate = [s for s in graded if s["role"] == "separate"]
    dark = [s for s in separate if s["dark"]]

    def metrics(pool):
        return dict(
            roofs=len(pool),
            improved=sum(s["outcome"] == "improved" for s in pool),
            missed=sum(s["role"] == "separate" and s["outcome"] != "improved" for s in pool),
            falseCuts=sum(s["outcome"] in BAD for s in pool),
            upperLossM2=round(
                sum(max(0, s["after"]["lost"] - s["before"]["lost"]) for s in pool), 4
            ),
            overlap=previous.aggregate(pool).get("after", {}).get("overlap"),
        )

    return dict(
        photos=len(rows),
        unresolved=sum(r["outcome"] == "uncertain" for r in rows),
        graded=metrics(graded),
        extensions=metrics(separate),
        dark=metrics(dark),
        intact=metrics([s for s in graded if s["role"] == "intact"]),
    )


def compare(rows):
    return {
        k: summary([p[i] for p in rows]) for i, k in enumerate(("before", "after", "unguarded"))
    }


def evaluate(groups, predictions):
    if groups.keys() != predictions.keys():
        raise ValueError("Missing test cohort")
    rows, results = {}, {}
    for name, items in groups.items():
        labels = references(name)
        if not labels.keys() == predictions[name].keys() == {r["id"] for r in items}:
            raise ValueError("Cohort mismatch " + name)
        table = {}
        for row in items:
            uid = row["id"]
            old, new = predictions[name][uid]
            raw = dict(new, proposal=new["rejected"], reason="review") if "rejected" in new else new
            table[uid] = [previous.grade(row, labels[uid], p) for p in (old, new, raw)]
        rows[name] = table
        results[name] = compare(table.values())
    old = [
        p
        for k, v in rows.items()
        if k in ("benchmark", "confirmation", "audit")
        for p in v.values()
    ]
    results["archive"] = compare(old)
    weak = [p for p in old if p[0]["dark"] and p[0]["reason"] == "weak"]
    bad = [p for p in old if p[0]["outcome"] in BAD]
    if len(weak) != 41 or len(bad) != 3:
        raise ValueError("Different original selection")
    results["skipped"] = compare(weak)
    results["badCuts"] = compare(bad)
    report = dict(stats=rows, summary=results)
    write(WORK / "report.json", report)
    return report


LOCK = "2e79c2fd56b578c8e0eefb7f8235109b16f220f110a4ee5b27b5d8686237c9e6"


def decisions(predictions):
    """Catch a changed decision or vertex even if gains and losses cancel."""

    def signature(pair):
        # Never freeze a volatile probability, only the decision it produced.
        data = [{k: v for k, v in p.items() if k != "score"} for p in pair]
        return hashlib.sha256(
            json.dumps(data, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    return {
        k: {uid: signature(pair) for uid, pair in rows.items()} for k, rows in predictions.items()
    }


def check_predictions(current, expected):
    if current.keys() != expected.keys():
        raise ValueError("Different test sets")
    for name, rows in expected.items():
        for uid in rows.keys() | current[name].keys():
            if current[name].get(uid) != rows.get(uid):
                raise ValueError("Changed decision on " + name + " " + uid)


def blockers(stats):
    held = {}
    for rows in stats.values():
        for uid, (a, b, _) in rows.items():
            if b["outcome"] in BAD or b["outcome"] == "uncertain":
                held[uid] = b["outcome"]
            elif a["outcome"] == "improved":
                if b["outcome"] == "unchanged":
                    held[uid] = "lost improvement"
                elif b["after"]["overlap"] + 1e-8 < a["after"]["overlap"]:
                    held[uid] = "reduced overlap"
    return held


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="Fail if the selector would damage a roof, drop a gain or propose an unresolved cut.",
    )
    args = parser.parse_args()
    previous.gate.verify(OUT / "lock.json", LOCK)
    lock = read(OUT / "lock.json")
    previous.gate.verify(engine.MODEL.with_suffix(".json"), lock["card"])
    previous.gate.verify(
        previous.engine.MODEL.with_suffix(".json"), read(previous.OUT / "lock.json")["card"]
    )
    card, _ = engine.model()
    previous.gate.verify(Path(engine.__file__), card["detector"])
    previous.gate.verify(Path(previous.engine.__file__), card["strips"])
    groups = checked_inputs()
    predictions = predict_all(groups)
    check_predictions(decisions(predictions), lock["decisions"])
    report = evaluate(groups, predictions)
    if report["summary"] != lock["summary"]:
        raise ValueError("Different scores. Inspect .run/eave-junctions/report.json")
    for name, result in report["summary"].items():
        print(
            name,
            "before / selected",
            [
                (s["dark"]["missed"], s["graded"]["falseCuts"], s["dark"]["overlap"])
                for s in (result["before"], result["after"])
            ],
            "(dark misses, all false cuts, dark overlap)",
        )
    reasons = blockers(report["stats"])
    print("Review only.", dict(Counter(reasons.values())))
    if args.require_clean and reasons:
        raise SystemExit("Resolve harmful, unresolved and lost suggestions before promotion")


if __name__ == "__main__":
    main()
