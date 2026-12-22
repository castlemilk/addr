"""Summarise locked roof drawings and independently test heights on photographed seam paths."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

from .. import small_roof_elbows, stepped_roof
from ..scene_roof_network import grid
from .score_stepped_roofs import fingerprints, shell
from .small_eave_returns import metric, read, write
from .stepped_roof_samples import REPORT, WORK


def local(served):
    prior = read(REPORT.parent / "small-eave-returns/sweetland.json")
    served = read(Path(served))
    source = served["outlineBasis"]
    scene = read(WORK.parents[1] / "data/scenes" / prior["scene"] / "latest.json")
    g = grid(scene)[1]
    truth = Polygon(source["ring"], source.get("holes") or [])
    base = Polygon(prior["automaticEave"])
    new = shell(served["automaticEave"])
    marked = small_roof_elbows.small_corners(truth, g)

    def matched(p):
        auto = small_roof_elbows.small_corners(p, g)
        d = np.linalg.norm(marked[:, None] - auto[None], axis=2) * g
        i, j = linear_sum_assignment(np.where(d <= 0.75, d, 1e4))
        return {
            int(a): dict(errorM=round(float(d[a, b]), 3), point=auto[b].tolist())
            for a, b in zip(i, j, strict=True)
            if d[a, b] <= 0.75
        }

    earlier, now = matched(base), matched(new)
    solved = [dict(reference=marked[i].tolist(), **v) for i, v in now.items() if i not in earlier]
    graph = served["modelRetrace"]
    report = dict(
        scene=prior["scene"],
        object=prior["object"],
        image=scene["image_sha256"],
        fieldwork=source["url"],
        revision=source["revision"],
        referenceSha256=source["sha256"],
        g=g,
        before=metric(truth, base, g),
        after=metric(truth, new, g),
        oldRing=list(base.exterior.coords),
        newRing=list(new.exterior.coords),
        humanRing=list(truth.exterior.coords),
        recovered=solved,
        review=[
            {k: line[k] for k in ("id", "points", "stepScore", "valleyScore", "stepAssessment")}
            for line in graph.get("visibleSeams", [])
            if line.get("stepAssessment")
        ],
        primaryResidualM=served["automaticEave"]["registrationResidualM"],
        secondResidualM=served["automaticEave"]["secondAerial"]["registrationResidualM"],
    )
    write(REPORT / "sweetland.json", report)
    return report


def reported(split):
    path = WORK / split
    seal = read(REPORT / (split + "-after-seal.json"))
    assert fingerprints(split) == {k: seal[k] for k in fingerprints(split)}
    rows = read(REPORT / (split + "-scores.json"))
    groups = read(path / "views.json")
    dataset = dict(roofs=len(rows), paired=sum(r["accepted"] for r in groups.values()))
    for mode in ("before", "after"):
        dataset[mode] = {}
        for kind in ("eave", "valley"):
            keys = set(rows[0][mode][kind]) - {"iou"}
            dataset[mode][kind] = {
                k: round(sum(r[mode][kind][k] for r in rows), 4) for k in sorted(keys)
            }
        dataset[mode]["meanEaveIoU"] = round(np.mean([r[mode]["eave"]["iou"] for r in rows]), 5)
    dataset["roofsWithMoreMatchedElbows"] = sum(
        r["after"]["eave"]["hits"] > r["before"]["eave"]["hits"] for r in rows
    )
    dataset["roofsWithFewerMatchedElbows"] = sum(
        r["after"]["eave"]["hits"] < r["before"]["eave"]["hits"] for r in rows
    )
    dataset["fixedEaveValley"] = {
        k: round(sum(r["fixedEave"][k] for r in rows), 4) for k in rows[0]["fixedEave"]
    }
    return dataset


def classify_paths(split):
    # Measured paths are supplied *after* end-to-end grading. This is a type test,
    # and supplies no locations to the automatic drawing or its headline recall.
    folder = WORK / split
    assert (REPORT / (split + "-after-seal.json")).is_file()
    truth = read(folder / "answers.json")
    views = read(folder / "views.json")
    card = read(stepped_roof.WEIGHTS.with_suffix(".json"))
    counts = np.zeros((3, 3), int)
    for row in read(folder / "inputs.json"):
        uid, g = row["id"], row["g"]
        seam = truth[uid]["seams"]
        if not seam:
            continue
        pts = np.array([p for p, k in seam])
        prim = Image.open(folder / (uid + ".png")).convert("RGB")
        second = []
        if views[uid]["accepted"]:
            second = [Image.open(folder / (uid + "-paired.png")).convert("RGB")]
        probs = stepped_roof.seam_scores(prim, shell(row), g, pts, views=second)
        for (_, actual), (s, v) in zip(seam, probs, strict=True):
            # Same positive operating points as the automatic review.
            pred = (
                2
                if s >= card["stepThreshold"] and v <= card["maxValley"]
                else (1 if v >= card["restoreValley"] and s <= card["restoreMaxStep"] else 0)
            )
            counts[actual, pred] += 1
    return {
        "matrix": counts.tolist(),
        "surveyRows": ["other seam", "drainage valley", "height step"],
        "decisions": ["unresolved", "confident valley", "likely height step"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweetland", type=str)
    args = parser.parse_args()
    if args.sweetland:
        print(local(args.sweetland)["recovered"])
    else:
        data = {
            s: {**reported(s), "givenSurveyedPaths": classify_paths(s)}
            for s in ("test", "junctions", "confirmation")
        }
        write(REPORT / "results.json", data)
        print(json.dumps(data, indent=2))
