"""Choose a local drawing policy on separate survey roofs before opening Mooroolbark edits."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import vicmap_fold_support as model
from . import mooroolbark_vicmap_corpus as corpus
from .bench_roof_line_field import accumulated, scored
from .fit_mooroolbark_vicmap import seed
from .mooroolbark_vicmap_trial import survey_baseline, survey_image

POLICIES = {
    "corner-types": (True, False, False, False),
    "connections": (True, True, False, False),
    "endpoints-and-twins": (False, False, True, True),
    "types-endpoints-and-twins": (True, False, True, True),
    "full": (True, True, True, True),
}


def settings(card, policy):
    types, add, repair, prune = POLICIES[policy]
    return dict(
        card,
        retypeThreshold=card["retypeThreshold"] if types else 1.01,
        addThreshold=card["addThreshold"] if add else {"hip": 1.01, "valley": 1.01},
        repairEndpoints=repair,
        removeTwins=prune,
        policy=policy,
    )


def measure(job):
    cv2.setNumThreads(1)
    row, card = job
    g, uid = row["metresPerPixel"], row["id"]
    shape = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    photo = survey_image(row)
    original = survey_baseline(row, photo, shape, "calibration-swiss")
    truth = {
        k: [(np.asarray(q["points"]) * g).tolist() for q in row["internalLines"] if q["kind"] == k]
        for k in model.KINDS
    }
    before = original["lines"]
    result, prior = {}, {}
    for policy in ("swiss", *POLICIES):
        lines = (
            before
            if policy == "swiss"
            else model.predict(
                photo, shape, g, before, original["attachments"], settings(card, policy)
            )
        )
        key = json.dumps([(q["kind"], q["points"]) for q in lines])
        if key not in prior:
            prior[key] = accumulated(scored(truth, lines, g).values())
        result[policy] = prior[key]
    return dict(id=uid, family=row["roofFamily"], scores=result)


def calibrate():
    card = json.loads((corpus.REPORT / "fit.json").read_text())
    allowed = set(card["validation"]["swissRoofs"])
    rows = [r for r in corpus.records(corpus.SURVEY / "calibration.jsonl") if r["id"] in allowed]
    chosen = []
    for family in sorted({r["roofFamily"] for r in rows}):
        family_rows = sorted(
            (q for q in rows if q["roofFamily"] == family), key=lambda r: seed("policy/" + r["id"])
        )
        chosen.extend(family_rows[:24])
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(measure, [(r, card) for r in chosen], chunksize=1))
    total = {p: accumulated([r["scores"][p] for r in results]) for p in ("swiss", *POLICIES)}
    base = total["swiss"]

    def rank(p):
        s = total[p]
        # A policy that improves all three measures takes precedence; then prioritize recovered
        # marks, false-line removal and additional marked metres. Break exact ties by simplicity.
        guarded = int(
            s["missed"] <= base["missed"]
            and s["false"] <= base["false"]
            and s["coveredM"] >= base["coveredM"] - 0.005
        )
        return (
            guarded,
            3 * (base["missed"] - s["missed"])
            + 2 * (base["false"] - s["false"])
            + (s["coveredM"] - base["coveredM"]) / 5,
            -sum(POLICIES[p]),
        )

    selected = max(POLICIES, key=rank)
    card = settings(card, selected)
    card["policyCalibration"] = dict(
        roofs=[r["id"] for r in results],
        selected=selected,
        allThreeOnCalibration=bool(rank(selected)[0]),
    )
    corpus.save(corpus.REPORT / "geometry-weights.json", card)
    corpus.save(
        corpus.REPORT / "calibration.json",
        dict(
            measured=total,
            chosen=selected,
            roofs=len(results),
            families=dict(Counter(r["family"] for r in results)),
        ),
    )
    print(
        selected,
        {p: [s["missed"], s["false"], s["coveredM"]] for p, s in total.items()},
        flush=True,
    )


if __name__ == "__main__":
    calibrate()
