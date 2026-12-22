"""Check the locked paired eave report for losses hidden by net gains. Read only."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def check(cohort, trials, limit=0.35):
    """Keep the start, the earlier suggestion and the final suggestion distinct."""
    seen = set()
    result = {
        "gained": [],
        "lost": [],
        "new_damage": [],
        "worse": [],
        "within": 0,
        "n": len(trials),
    }
    for r in trials:
        case = (r["code"], r.get("index"))
        if case in seen or not cohort.endswith("_" + r["kind"]):
            raise ValueError(f"Duplicate or mislabelled trial in {cohort} {case}")
        seen.add(case)
        start, old, new = [r["values"][k]["maxM"] for k in ("input", "parent", "review")]
        if not all(math.isfinite(v) and v >= 0 for v in (start, old, new)):
            raise ValueError("Invalid boundary distance")
        result["within"] += int(new <= limit)
        if old <= limit < new:
            result["lost"].append(case)
        if new <= limit < old:
            result["gained"].append(case)
        if new > old:
            result["worse"].append(case)
        if new > start and old <= start:
            result["new_damage"].append(case)
    return result


def audit(report):
    cases = report["cases"]
    # Verify every stress family against its intact controls, including abstentions.
    for group in ("first", "confirm", "replay"):
        controls = {x["code"] for x in cases[group + "_clean"]}
        if not controls:
            raise ValueError("Missing controls")
        for step, kind in enumerate(("shift", "outward", "cut"), 1):
            want = {(c, i) for c in controls for i in range(step, 13, 3)}
            if {(r["code"], r["index"]) for r in cases[group + "_" + kind]} != want:
                raise ValueError(f"Incomplete {group} {kind}")
        if group != "replay" and controls != {r["code"] for r in cases[group + "_source"]}:
            raise ValueError("Unpaired source roofs")
    for key in ("first_source", "confirm_source", "disputes_source"):
        for row in cases[key]:
            prefix = key.split("_")[0] if key != "disputes_source" else ""
            if prefix + row["code"] not in report["scopes"]:
                raise ValueError("Missing scope check")
    same = [r for r in cases["disputes_source"] if not report["scopes"][r["code"]]["scopeReview"]]
    if same != cases["same_scope"]:
        raise ValueError("Scope dispute dropped or miscounted")
    groups = {}
    vetoes = {}
    for key, data in cases.items():
        if key == "same_scope":
            continue
        values = check(key, data)
        groups[key] = values
        summary = report["groups"][key]["review"]
        if values["within"] != summary["within"] or values["n"] != summary["n"]:
            raise ValueError(f"Counts disagree for {key}")
        if key.endswith("_source"):
            veto = values["worse"]
        elif key.endswith("_clean"):
            veto = values["new_damage"]
        elif key.endswith("_shift"):
            veto = values["lost"]
        else:
            veto = []
        if veto:
            vetoes[key] = veto
    return {
        "decision": "hold" if vetoes else "inspect",
        "vetoes": vetoes,
        "groups": groups,
        "scope": [k for k, v in report["scopes"].items() if v["scopeReview"]],
    }


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def check_overlap(report, drawings, overlap):
    if report["lock"] != overlap["lock"]:
        raise ValueError("Wrong overlap report")
    checks = overlap["checks"]
    existing = []
    added = []
    for row, item in zip(drawings, checks, strict=True):
        key = (
            row["group"],
            row["uid"],
            row.get("layer", "source"),
            row.get("index", row.get("code")),
        )
        if key != tuple(item[k] for k in ("group", "uid", "layer", "index")):
            raise ValueError("Unpaired overlap result")
        if item["status"] == "unknown" or any(
            not math.isfinite(item[k]) or item[k] < 0 for k in ("before", "after", "added")
        ):
            raise ValueError("Incomplete overlap evidence")
        if item["before"] > 1:
            existing.append(item["uid"])
        if item["status"] == "new overlap" or item["added"] > 0.01:
            added.append(key)
    return {
        "drawings": len(checks),
        "existing": len(existing),
        "ids": len(set(existing)),
        "added": added,
    }


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("report", type=Path)
    cmd.add_argument("--require-clear", action="store_true")
    args = cmd.parse_args()
    trial = args.report.parent
    base = trial.parent
    report = json.loads(args.report.read_text())
    lock = json.loads((trial / "locked.json").read_text())
    files = [
        trial / "blind-read.json",
        base / "blind-read.json",
        base / "stress-read.json",
        base.parent / "photo-alignment/visual-checks.json",
    ]
    if (
        digest(trial / "locked.json") != report["lock"]
        or digest(base / "locked.json") != lock["parent"]
        or digest(trial / "predictions.json") != lock["drawings"]
        or [digest(p) for p in files] != report["marks"]
    ):
        raise ValueError("Replay evidence changed")
    results = audit(report)
    results["overlaps"] = check_overlap(
        report,
        json.loads((trial / "predictions.json").read_text()),
        json.loads((trial / "overlaps.json").read_text()),
    )
    if results["overlaps"]["added"]:
        results["vetoes"]["new_overlap"] = results["overlaps"]["added"]
        results["decision"] = "hold"
    print(json.dumps(results, indent=2))
    if args.require_clear and results["vetoes"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
