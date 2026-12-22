"""Audit possible splits only after frozen predictions have been scored."""

import csv

import cv2
import numpy as np
from shapely.geometry import shape

from .. import roof_strip_junctions as engine
from . import check_eave_junctions as check
from . import check_eave_strips as previous
from .eave_junction_samples import OUT, WORK, checked_inputs, read


def rank(row, label, earlier):
    photo = previous.image(row)
    outline = previous.footprint(row["eave"])
    target = shape(label["levels"][0]["outline"])
    g = row["metresPerPixel"]
    extra = outline.difference(target).area * g * g
    if earlier:
        bank = previous.engine.bank(photo, outline, g)
        if not bank:
            return 0, None
        x = np.vstack([side.features for side in bank])
        card, weights = previous.engine.model()
    else:
        bank, x = engine.candidates(photo, outline, g)
        if not bank:
            return 0, None
        card, weights = engine.model()
    scores = engine.probability(x, weights)
    # Survey is used here to assess the ranking, never to pick the model's output.
    candidates = [
        (side, float(d) - card.get("bufferM", 0.25)) for side in bank for d in side.depths
    ]
    for place, j in enumerate(np.argsort(-scores, kind="stable"), 1):
        side, depth = candidates[j]
        if not earlier:
            depth = engine.corner_stop(outline, g, side.frame, depth)
        p = previous.engine.partition(outline, side, depth, g)
        if p is None:
            continue
        lower = previous.footprint(p["lower"])
        loss = lower.intersection(target).area * g * g
        if loss <= 1e-6 and lower.area * g * g - loss >= max(2, extra * 0.30):
            return len(candidates), place
    return len(candidates), None


def audit():
    cv2.setNumThreads(1)
    previous.gate.verify(OUT / "lock.json", check.LOCK)
    predictions = read(WORK / "predictions.json")
    lock = read(OUT / "lock.json")
    check.check_predictions(check.decisions(predictions), lock["decisions"])
    with (WORK / "rank-audit.csv").open("w", newline="") as out:
        table = csv.writer(out)
        table.writerow(
            "cohort roof previous_candidates previous_first_useful_rank new_candidates new_first_useful_rank reason outcome".split()
        )
        for name, items in checked_inputs().items():
            labels = check.references(name)
            for r in items:
                uid = r["id"]
                old, new = predictions[name][uid]
                z = labels[uid]
                if z["policy"] != "separate" or not z["light"]["darkExtension"]:
                    continue
                if name in ("fresh", "replication"):
                    cohort = name
                elif old["reason"] == "weak":
                    cohort = "skipped"
                else:
                    continue
                b = previous.grade(r, z, new)
                table.writerow(
                    [cohort, uid, *rank(r, z, True), *rank(r, z, False), b["reason"], b["outcome"]]
                )
    expected = "4782e15f8272f6c500a62ef1aa9e66cb3f3e8eecc697c304bc0a5eee1ddc9be8"
    previous.gate.verify(OUT / "rank-audit.csv", expected)
    previous.gate.verify(WORK / "rank-audit.csv", expected)
    print("Useful candidate ranks matched on the 41 original skips and 103 new dark extensions.")


if __name__ == "__main__":
    audit()
