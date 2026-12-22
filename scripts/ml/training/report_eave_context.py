"""A review viewer with one unchanged photograph in all panes."""

import csv
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from . import assess_eave_context as typed
from . import judge_eave_context as first
from . import reviewed_eave_context as review
from .reserve_eave_context import INPUT, OUT, confirm, digest, read

TEMPLATE = Path(__file__).with_name("review_eave_context.html")
CSV = OUT / "all-results.csv"


def reference_frame(p, targets, g):
    # Use only the two visible anchors along the earlier outline's intact side.
    v = np.array(p[0][:-1])
    a = np.array([v[v[:, 0].argmin()], v[v[:, 1].argmax()]])
    b = np.array(targets[0])[[0, 3]]
    delta = np.arctan2(*(b[1] - b[0])[::-1]) - np.arctan2(*(a[1] - a[0])[::-1])
    mid = a.mean(0)
    dest = b.mean(0)
    return dict(
        pivot=mid.tolist(),
        translationM=((dest - mid) * g).tolist(),
        radians=float(delta),
        constraints=["Original left edge", "Review marks on the visible white fascia"],
        scale=1,
    )


def main():
    confirm(read(typed.RESULT)["files"])
    confirm(read(review.REVIEW)["files"])
    data = read(first.ITEMS)
    packet = read(INPUT)
    new = read(typed.SHEET)
    raw = read(first.pred.PRED)
    latest = read(typed.inference.PRED)["rows"]
    marks = read(review.REVIEW)["rows"]
    observations = read(OUT / "observations.json")
    cases = {}
    output = io.StringIO()
    w = csv.writer(output)
    fields = ["maxM", "iou", "falseAdd", "falseCut", "contact", "missing", "extra"]
    w.writerow(["id", "cohort", "review rank", "mode", *fields])
    for k, r in data.items():
        p = packet["photos"][k]
        if digest(p["photo"]) != p["sha"]:
            raise ValueError(k)
        with Image.open(p["photo"]) as im:
            size = im.size
        b = raw[k]
        z = new[k]
        draft = z["draft"]
        m = marks.get(k)
        base = packet["rows"][k]
        choices = {
            "before": base["start"],
            "first": b["first"],
            "trial": b["final"],
            "typed": latest[k]["final"],
        }
        values = {flag: r["values"][flag] for flag in ("first", "before")} | z["values"]
        if draft:
            choices["matched"] = draft["shape"]
            values["matched"] = draft["score"]
        if m:
            choices["review"] = m["map"]
            values["review"] = m["comparison"]["draft"]
        for name in choices:
            w.writerow(
                [
                    k,
                    r["group"],
                    draft["position"] if draft else None,
                    name,
                    *[values[name][f] for f in fields],
                ]
            )
        cases[k] = dict(
            pose=reference_frame(choices["before"], m["layers"][0]["shape"], base["g"])
            if k == "217"
            else None,
            reading=observations.get(k),
            label=r["name"],
            cohort=r["group"],
            image=os.path.relpath(p["photo"], OUT),
            size=size,
            truth=r["reference"],
            g=base["g"],
            shapes=choices,
            scores=values,
            rank=draft["position"] if draft else None,
            model=b["model"],
            camera=b["alignment"],
            review=m,
            layers=b["layers"],
            photo=r["photo"],
            decision=r["result"],
        )
    (OUT / "display-fit.json").write_text(json.dumps(cases["217"]["pose"], indent=2) + "\n")
    CSV.write_bytes(output.getvalue().encode())
    queue = io.StringIO()
    sheet = csv.writer(queue)
    sheet.writerow(
        [
            "id",
            "cohort",
            "photo SHA-256",
            "exposure",
            "training",
            "source",
            "target",
            "possible covers",
            "other surfaces",
            "nearby",
            "observation",
            "confidence",
            "review note",
        ]
    )
    for k, case in cases.items():
        evidence = case["reading"] or ["", "", ""]
        regions = [j["role"] for j in case["layers"]]
        sheet.writerow(
            [
                k,
                case["cohort"],
                packet["photos"][k]["sha"],
                "post-score replay",
                "no",
                "AI review" if case["reading"] else "automatic only",
                regions[0] if regions else "none",
                regions.count("possible cover"),
                regions.count("second surface"),
                regions.count("nearby roof"),
                *evidence,
            ]
        )
    (OUT / "component-review.csv").write_bytes(queue.getvalue().encode())
    doc = TEMPLATE.read_text().replace(
        "/*DATA*/ null", json.dumps(cases, separators=(",", ":")).replace("</", "<\\/")
    )
    if "/*DATA*/" in doc or "const cases = null" in doc:
        raise ValueError("Template failed")
    (OUT / "index.html").write_text(doc)
    print(len(cases), "records")


if __name__ == "__main__":
    main()
