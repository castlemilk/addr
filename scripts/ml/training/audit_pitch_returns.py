"""Post-score diagnostic only. Find missed gable fits, including unsafe proposals."""

import csv
import gzip
import json

import numpy as np
from shapely.geometry import Polygon

from .. import roof_gable_returns as model
from .check_four_valley_roofs import DEST, ROOT, study, trial
from .joint_pitch_sources import FRESH
from .validate_valley_geographies import compact, digest, read
from .valley_span_metrics import measure


def examine(row, root, case, previews):
    source = read(root / "base" / (row["id"] + ".json"))
    b = source["graph"]
    g = row["metresPerPixel"]
    shape = Polygon(source["shape"]["ring"], source["shape"]["holes"])
    photo = study.image(row)
    if source["sha"] != case["sha"] or compact(b)["lines"] != case["before"]["lines"]:
        raise ValueError("Expected the same baseline and photograph")
    result = dict(
        id=row["id"],
        town=case["sourceTown"],
        selected=bool(case["changes"]),
        marks=case["after"]["score"]["marks"],
        matched=case["after"]["score"]["matches"],
        false=case["after"]["score"]["false"],
        coveredM=round(case["after"]["score"]["coveredM"], 4),
        status="no eligible pitch",
        fill=None,
        quality=None,
        proposalMatches=None,
        proposalFalse=None,
        proposalCoveredM=None,
        proposalUnsupportedM=None,
    )
    ctx = model.joint.base.observe({**b, "branchPlanes": None}, photo, shape, g)
    if ctx is None:
        return result
    result["fill"] = round(shape.area / shape.minimum_rotated_rectangle.area, 4)
    props = model.geom.proposals(ctx)
    fit = None if props is None else model.hypotheses(ctx, *props, model.joint.weights()[1])
    if fit is None:
        return dict(result, status="no four-way proposal")
    result["quality"] = round(fit["quality"], 4)
    h = model.build(b, shape, g, ctx, fit)
    if not h:
        return dict(result, status="no closed partition")
    if result["selected"]:
        if compact(h)["lines"] != case["after"]["lines"]:
            raise ValueError("Changed proposal")
        reason = "drawn"
    elif not model.accept(fit, ctx, model.threshold()):
        reason = "layout or image check"
    else:
        reason = "existing graph protected"
    # Compare only after making the decision. Never substitute this result for the drawing.
    guess = [[fit["centre"].tolist(), end.tolist()] for end in fit["ends"]]
    q = measure((np.asarray(case["reference"]) * g).tolist(), guess)
    if not result["selected"]:
        previews[row["id"]] = dict(
            reason=reason,
            returns=h["pitchReturns"],
            joint=h["jointPitches"],
            lines=compact(h)["lines"],
            score=dict(
                marks=len(case["reference"]),
                matches=len(q["matches"]),
                false=len(guess) - len(q["matches"]),
                coveredM=q["coveredM"],
                markedM=q["markedM"],
            ),
        )
    return dict(
        result,
        status=reason,
        proposalMatches=len(q["matches"]),
        proposalFalse=len(guess) - len(q["matches"]),
        proposalCoveredM=round(q["coveredM"], 4),
        proposalUnsupportedM=round(q["unsupportedM"], 4),
    )


def audit():
    if read(DEST / "sample.json")["version"] != trial.version():
        raise ValueError("Model changed")
    study.initialise_runtime()
    rows = []
    previews = {}
    for data, meta, root in [
        (DEST, DEST / "result.json", ROOT),
        (trial.VIEW, study.OUT / "checked.json", FRESH),
    ]:
        file = data / "cases.jsonl.gz"
        if digest(file) != read(meta)["casesSha256"]:
            raise ValueError("Inputs changed")
        with gzip.open(file) as stream:
            cases = {c["id"]: c for c in map(json.loads, stream)}
        for r in read(root / "roster.json"):
            c = cases[r["id"]]
            if root == FRESH and (c["sourceTown"] != "Sarnen" or c["after"]["score"]["marks"] < 4):
                continue
            rows.append(examine(r, root / r["tile"] if root == ROOT else root, c, previews))
    with (study.OUT / "return-diagnostics.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    return previews


if __name__ == "__main__":
    audit()
