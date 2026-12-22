"""Audit the 46 known omissions, including decisions to keep a section separate."""

import csv
import json
from collections import Counter

import numpy as np

from .confirm_roof_student import records
from .measure_section_relief import relief_bank
from .review_roof_student import MODES, verify_extra
from .student_photo_inputs import TESTS
from .student_roof_data import DEST, WORK, digest, read, write


def reason(row, h, x):
    if row["deferred"] != "abstain":
        return {"draw": "Selected", "check": "Review", "neighbour": "Near mapped building"}[
            row["deferred"]
        ]
    if not np.isfinite(h).all():
        return "No measured heights"
    if h[19] >= 0.25:
        return "Gap along join"
    if h[16] < 0.5 or h[37] <= 0:
        return "Unclear step"
    if h[37] > x[17] * 2.66:
        return "Height change too large"
    if h[23] < 1.6:
        return "Low surface"
    if h[1] <= 0.4:
        return "Unclear outer edges"
    if h[44] < 0.5:
        return "Uneven level"
    if x[21] > 0.85 or x[15] <= 10 or x[16] <= 3:
        return "Size"
    if row["score"] < -0.5:
        return "Low score"
    raise ValueError("Unexplained decision")


def combine(rows, method):
    s = [r[method] for r in rows]
    return dict(
        misses=len(s) - sum(a["recovered"] for a in s) if rows[0]["kind"] == "level" else None,
        false=sum(a["false"] for a in s),
        neighbour=sum(a["neighbour"] for a in s),
        overlap=float(np.mean([a["iou"] for a in s])),
        matchedM2=sum(a["matchedM2"] for a in s),
        excessM2=sum(a["excessM2"] for a in s),
    )


def run():
    verify_extra()
    rows = read(WORK / "all.json")
    notes = json.loads((DEST / "notes.js").read_text().split(" = ", 1)[1].strip().rstrip(";"))
    focus = []
    for g in TESTS:
        h = relief_bank(g)
        inputs, _ = records(g)
        x = np.load(WORK / (g + "-photo.npz"))["x"]
        for row in rows:
            if row["group"] != g or not row["focus"]:
                continue
            r = inputs[row["index"]]
            i = r["position"]
            note, text = notes[row["id"]]
            state = reason(row, h[i], x[i])
            priority = state == "Review" and note == "High"
            focus.append(
                dict(
                    id=row["id"],
                    group=g,
                    uid=r["uid"],
                    decision=state,
                    firstReview=priority,
                    inspection=note,
                    comment=text,
                    clearanceM=r["clearance"] if r["clearance"] < 1000 else None,
                    previousIoU=row["before"]["iou"],
                    automaticIoU=row["safe"]["iou"],
                    withDraftIoU=row["draft"]["iou"],
                )
            )
    assert len(focus) == 46 and sum(r["firstReview"] for r in focus) == 7
    with (DEST / "focus.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(focus[0]))
        writer.writeheader()
        writer.writerows(
            sorted(focus, key=lambda r: (not r["firstReview"], r["decision"], r["id"]))
        )
    pools = {}
    for k, tags in {
        "newTiles": ["new", "check"],
        "archive": ["standard", "fresh"],
        "all": ["new", "check", "standard", "fresh"],
    }.items():
        pools[k] = {}
        for kind in ("level", "intact"):
            trials = [r for r in rows if r["kind"] == kind and r["tag"] in tags]
            pools[k][kind] = dict(
                n=len(trials),
                withNeighbours=sum(a["withNeighbours"] for a in trials),
                **{method: combine(trials, method) for method in MODES},
            )
    write(
        DEST / "audit.json",
        dict(
            results=digest(DEST / "results.json"),
            cases=digest(DEST / "focus.csv"),
            reasons=Counter(r["decision"] for r in focus),
            pooled=pools,
        ),
    )


if __name__ == "__main__":
    run()
