"""Select a drawing policy from independent calibration roofs with the real parent drawing."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import cv2
import numpy as np

from .. import intersecting_pitch_valleys as model
from ..roof_shape_model import estimates
from .calibrate_intersecting_pitches import weights
from .check_valley_contacts import metrics
from .terrace_rim_learning import photographed
from .train_intersecting_pitches import MODEL, WORK, parent_ids


@cache
def choices():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    options = [dict(anchoredAdd=1.01, add=1.01, lowSlopeAdd=1.01, withdraw=0.0)]
    for anchor, general, blank in [
        (0.08, 0.17, 0.25),
        (0.12, 0.22, 0.31),
        (0.17, 0.28, 0.36),
        (0.22, 0.34, 0.42),
        (0.29, 0.40, 0.50),
        (0.36, 0.46, 0.56),
        (0.45, 0.54, 0.64),
        (card["independentAdd"], card["independentAdd"], min(1.01, card["independentAdd"] + 0.12)),
    ]:
        for remove in dict.fromkeys((0.0, card["independentWithdraw"], 0.025, 0.07, 0.14)):
            options.append(
                dict(anchoredAdd=anchor, add=general, lowSlopeAdd=blank, withdraw=remove)
            )
    return card, options


def score(row):
    cv2.setNumThreads(1)
    card, policies = choices()
    graph = json.loads((WORK / "calibration-graphs" / (row["id"] + ".json")).read_bytes())
    roof, g, _, _, views = photographed(row)
    truth = [
        (np.array(q["points"]) * g).tolist() for q in row["internalLines"] if q["kind"] == "valley"
    ]
    active = model.allowed(graph, roof, g)
    family = graph.get("roofForm", {}).get("family")
    if active:
        paths, x, old = model.features(graph, views, roof, g)
        scores = estimates(x, weights()).ravel() if len(x) else np.empty(0)
        n = len(paths) - len(old)
        links = model.anchored(paths[:n], roof, g, graph["lines"])

    def valleys(a):
        return [q["points"] for q in a["lines"] if q["kind"] == "valley"]

    saved = {}

    def summary(paths):
        key = json.dumps(paths)
        if key not in saved:
            m = metrics(truth, paths, g, True)
            saved[key] = [m["missed"], m["false"], m["coveredM"]]
        return saved[key]

    result = []
    for p in policies:
        res = (
            model.apply(
                graph,
                roof,
                g,
                family,
                paths,
                scores,
                old,
                {**card, **p},
                anchors=links,
                views=views,
                source_photo=row["image"]["sha256"],
            )
            if active
            else graph
        )
        result.append(summary(valleys(res)))
    return result


def main():
    card = json.loads(MODEL.with_suffix(".json").read_bytes())
    card.setdefault("independentAdd", card["add"])
    card.setdefault("independentWithdraw", card["withdraw"])
    MODEL.with_suffix(".json").write_text(json.dumps(card, indent=2) + "\n")
    selection = parent_ids()
    with ProcessPoolExecutor(6) as pool:
        raw = list(pool.map(score, selection, chunksize=3))
    # All valley-bearing roofs and a reproducible one-in-six sample of negatives.
    # Reweight negative roofs to their exact representation in the full calibration set.
    from .train_intersecting_pitches import rows

    def negative(row):
        return not any(q["kind"] == "valley" for q in row["internalLines"])

    negative_weight = sum(map(negative, rows("calibration"))) / sum(map(negative, selection))
    roof_weights = [negative_weight if negative(row) else 1.0 for row in selection]
    sums = np.average(raw, axis=0, weights=roof_weights) * sum(roof_weights)
    before = sums[0]
    valid = [
        i
        for i, (miss, fp, length) in enumerate(sums)
        if miss <= before[0] and fp <= before[1] and length >= before[2] - 0.001
    ]
    best = min(valid, key=lambda i: (sums[i, 0], -sums[i, 2], sums[i, 1], i))
    options = choices()[1]
    card.update(options[best])
    card["policyCalibration"] = dict(
        roofs=len(selection),
        baseline=before.round(3).tolist(),
        selected=sums[best].round(3).tolist(),
        options=[{**p, "result": s.round(3).tolist()} for p, s in zip(options, sums, strict=True)],
    )
    MODEL.with_suffix(".json").write_text(json.dumps(card, indent=2) + "\n")
    print(
        "Policies",
        len(options),
        "calibration miss/false/metres",
        before,
        sums[best],
        options[best],
        flush=True,
    )


if __name__ == "__main__":
    main()
