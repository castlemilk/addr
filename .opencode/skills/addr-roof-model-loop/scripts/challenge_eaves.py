"""Offline challenge of a frozen eave-alternatives report. Never edits a label."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from audit_eaves import digest

TOLERANCE = 0.35
GROUPS = ("sample", "challenge")


def valid_gap(values, mode):
    x = values[mode]["maxM"]
    if not math.isfinite(x) or x < 0:
        raise ValueError("Invalid distance")
    return x


def paired(rows, old="review", new="chosen"):
    """Use a trial identity, never a roof code alone. Retain sub-tolerance damage."""
    result = {"won": [], "lost": [], "worse": [], "new_damage": [], "hidden_by_overlap": []}
    seen = set()
    for r in rows:
        key = (r["code"], r["index"])
        if key in seen:
            raise ValueError("Repeated trial")
        seen.add(key)
        values = r["values"]
        start, before, after = (valid_gap(values, k) for k in ("input", old, new))
        if after <= TOLERANCE < before:
            result["won"].append(key)
        if before <= TOLERANCE < after:
            result["lost"].append(key)
        if after > before:
            result["worse"].append(key)
        if after > start and before <= start:
            result["new_damage"].append(key)
        overlap = values[new]["iou"]
        if not 0 <= overlap <= 1:
            raise ValueError("Invalid overlap")
        if overlap >= 0.90 and after > TOLERANCE:
            result["hidden_by_overlap"].append(key)
    return result


def check_matrix(cases, codes):
    if not codes:
        raise ValueError("No measured roofs")
    for kind, indices in [
        ("clean", [0]),
        ("shift", range(1, 13, 3)),
        ("outward", range(2, 13, 3)),
        ("cut", range(3, 13, 3)),
        ("short", range(13, 37, 2)),
        ("long", range(14, 37, 2)),
    ]:
        items = cases["fresh_" + kind]
        observed = {(x["code"], x["index"]) for x in items}
        if len(items) != len(observed) or observed != {(c, i) for c in codes for i in indices}:
            raise ValueError("Incomplete trial matrix for " + kind)


def changed(row, old, new):
    return (row["actions"][old]["proposal"] or row["p"]) != (
        row["actions"][new]["proposal"] or row["p"]
    )


def check_validation(record, fit):
    """Count newly missed clean controls separately from the net change in passes."""
    clean = fit["selected"]["results"]["clean"]
    if clean["n"] <= 0 or not 0 <= clean["lost"] <= clean["n"]:
        raise ValueError("Invalid validation controls")
    if clean["lost"]:
        record["veto"]["validation_clean_losses"] = clean["lost"]
        record["decision"] = "hold"


def audit(report, rows, markers):
    cases = report["cases"]
    photos = [r for r in rows if r["group"] in GROUPS]
    fresh = {r["code"]: r for r in photos}
    if (
        len(fresh) != 32
        or len(photos) != len(fresh)
        or len(markers) != len(fresh)
        or len({r["uid"] for r in fresh.values()}) != len(fresh)
        or len({r["sha"] for r in fresh.values()}) != len(fresh)
    ):
        raise ValueError("Incorrect test allocation")
    if {r["code"]: r["sha"] for r in markers} != {k: r["sha"] for k, r in fresh.items()}:
        raise ValueError("Wrong photos")
    measured = {
        r["code"] for r in markers if r["points"] and r["confidence"] in ("medium", "high")
    }
    for group in GROUPS:
        expected = {code for code, v in fresh.items() if v["group"] == group}
        graded = {r["code"] for r in cases[group + "_source"]}
        unanswered = {c for g, c in report["ambiguous"] if g == group}
        if (
            len(expected) != 16
            or graded != expected & measured
            or unanswered != expected - measured
        ):
            raise ValueError("Unpaired or silently omitted photo")
    check_matrix(cases, measured)
    results = {k: paired(rr) for k, rr in cases.items()}
    source = [r for g in GROUPS for r in cases[g + "_source"]]
    learned = paired(source, "rule")
    diff = paired(source)
    pending = [
        k for k, v in fresh.items() if k not in measured and v["actions"]["chosen"]["proposal"]
    ]
    if any(not 0 <= v <= 0.01 for r in rows for v in r["added"].values()):
        raise ValueError("New mapped intersection")
    veto = {
        k: (d["worse"] if k.endswith(("_clean", "_source")) else d["lost"])
        for k, d in results.items()
    }
    veto = {k: v for k, v in veto.items() if v}
    if len(diff["won"]) <= len(diff["lost"]):
        veto["fresh_gain"] = "No net increase within tolerance on original photos"
    if pending:
        veto["unanswered_moves"] = pending
    return {
        "decision": "hold" if veto else "review",
        "veto": veto,
        "independent": {
            "measured": len(measured),
            "unanswered": sorted(set(fresh) - measured),
            "trial_changes": [k for k, r in fresh.items() if changed(r, "review", "chosen")],
            "learned_changes": [k for k, r in fresh.items() if changed(r, "rule", "chosen")],
            "stages": dict(Counter(x["stage"] for x in source)),
            "vs_simple_rule": learned,
            "vs_trial": diff,
        },
        "paired": results,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--require-clear", action="store_true")
    cli.add_argument("--report-sha", required=True)
    args = cli.parse_args()
    folder = args.folder
    if digest(folder / "report.json") != args.report_sha:
        raise ValueError("Unpinned scores")

    def load(k):
        return json.loads((folder / (k + ".json")).read_text())

    lock, report = load("locked"), load("report")
    for key, name in [
        (lock["predictions"], "predictions.json"),
        (lock["allocation"], "allocation.json"),
        (lock["training"], "fit.json"),
        (lock["weights"], "returns.npz"),
        (report["lock"], "locked.json"),
        (report["labels"], "independent.json"),
        (report["controls"], "controls.json"),
    ]:
        if digest(folder / name) != key:
            raise ValueError("Changed " + name)
    record = audit(report, load("predictions"), load("independent"))
    check_validation(record, load("fit"))
    print(json.dumps(record, indent=2))
    if args.require_clear and record["veto"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
