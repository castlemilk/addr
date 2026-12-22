"""Read-only judge for the archived surface-edge experiment. Run from the addr root."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path


def check_rows(rows):
    """Check per-trial losses even when gains elsewhere mask them."""
    seen = set()
    losses = []
    for r in rows:
        key = (r["group"], r["uid"], r["kind"])
        if key in seen or r["kind"] not in ("level", "intact"):
            raise ValueError(f"Duplicate or invalid trial {key}")
        seen.add(key)
        b, a = r["before"], r["after"]
        if not (0 <= b["iou"] <= 1 and 0 <= a["iou"] <= 1):
            raise ValueError(f"Invalid IoU {key}")
        if r["question"] and (r["change"] or a != b):
            raise ValueError(f"Review question changed the geometry {key}")
        if a["neighbour"] or (a["false"] and not b["false"]):
            losses.append((key, "attachment"))
        if b["recovered"] and not a["recovered"]:
            losses.append((key, "lost recovery"))
        if a["iou"] + 1e-7 < b["iou"]:
            losses.append((key, "lower overlap"))
    if not seen:
        raise ValueError("Empty evaluation")
    return losses


def challenge(rows, prefix, expect):
    prefix = prefix.upper().removeprefix("ID_")
    hits = [r for r in rows if r["uid"].removeprefix("ID_").startswith(prefix)]
    if len(prefix) < 8 or len({r["uid"] for r in hits}) != 1:
        raise ValueError(f"Use one unambiguous building ID for {prefix!r}")
    if expect != "unchanged":
        hits = [r for r in hits if r["kind"] == "level"]
    if not hits:
        raise ValueError(f"Missing omission trial for {prefix}")
    for r in hits:
        a, b = r["after"], r["before"]
        if expect == "improve":
            ok = r["change"] and a["iou"] > b["iou"] and not a["false"]
        else:
            ok = not r["change"] and a == b and r["question"] == (expect == "question")
        if not ok:
            raise ValueError(f"Failed {expect} challenge for {prefix} {r['kind']}")
        print(f"{prefix} {r['kind']} {expect}   {b['iou']:.2%} → {a['iou']:.2%}")


def verify_csv(file, rows):
    with file.open(newline="") as stream:
        saved = csv.DictReader(stream)
        for row, existing in zip(rows, saved, strict=True):
            flat = {k: v for k, v in row.items() if k not in ("before", "after")}
            for phase in ("before", "after"):
                flat.update({phase + "_" + k: v for k, v in row[phase].items()})
            if {k: "" if v is None else str(v) for k, v in flat.items()} != existing:
                raise ValueError(f"Score differs at {row['group']} {row['index']}")


def replay(run):
    # Reuse the native lock, split check, survey scorer and denominators.
    # Calling score() here would overwrite the very evidence being checked.
    run.verify()
    report = run.read(run.OUT / "report.json")
    if report["stamp"] != run.last.digest(run.LOCK):
        raise ValueError("Report belongs to a different lock")
    fit = run.read(run.OUT / "fit.json")
    seen = {k: set(fit[k]) for k in ("ids", "photos", "tiles")}
    if Counter(g for groups in run.COHORTS.values() for g in groups) != Counter(run.GROUPS):
        raise ValueError("Overlapping or missing cohort")
    rows = []
    for group in run.GROUPS:
        sources = [s for j in run.jobs(group) for s in run.data.inputs(j)[0]]
        run.last.base.first.check_split(sources, seen)
        batch = run.evaluate(group)
        for r, s in zip(batch, sources, strict=True):
            if (r["group"], r["uid"], r["tile"]) != (group, s["uid"], s["tile"]):
                raise ValueError(f"Different inputs in {group}")
        rows.extend(batch)
    verify_csv(run.OUT / "scores.csv", rows)
    losses = check_rows(rows)
    print(
        f"{len(rows):,} trials on {len({r['uid'] for r in rows}):,} buildings. Archived replay only."
    )
    for name, groups in run.COHORTS.items():
        cohort = [r for r in rows if r["group"] in groups]
        summary = report[name]
        for kind in ("level", "intact"):
            if run.last.summarise(cohort, kind, ("before", "after")) != summary[kind]:
                raise ValueError(f"Aggregate differs for {name} {kind}")
        questions = sum(r["question"] for r in cohort)
        if (
            questions != summary["questions"]
            or sum(r["change"] for r in cohort) != summary["changes"]
        ):
            raise ValueError(f"Action counts differ for {name}")
        b, a = [summary["level"][p] for p in ("before", "after")]
        f0, f1 = [
            summary["level"][p]["false"] + summary["intact"][p]["false"]
            for p in ("before", "after")
        ]
        skipped = sum(r["viable"] and not r["after"]["recovered"] for r in cohort)
        print(
            f"{name}  omissions {summary['level']['n']}  intact {summary['intact']['n']}  "
            f"misses {b['misses']} → {a['misses']} ({skipped} with a match)  "
            f"false {f0} → {f1}  overlap {b['iou']:.2%} → {a['iou']:.2%}  "
            f"excess {b['excessM2']:.2f} → {a['excessM2']:.2f} m²  questions {questions}"
        )
    if losses:
        raise ValueError(f"{len(losses)} regression flags, first ten {losses[:10]}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = ("improve", "unchanged", "question")
    for mode in modes:
        parser.add_argument("--" + mode, action="append", default=[], metavar="ID")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from scripts.ml.training import check_surface_edges

    rows = replay(check_surface_edges)
    for mode in modes:
        for uid in getattr(args, mode):
            challenge(rows, uid, mode)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(f"Hold for investigation. {exc}")
