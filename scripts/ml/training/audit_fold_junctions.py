"""Explain the remaining held-out valley misses and replay original Mooroolbark human drawings."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import fold_retrace
from .. import roof_fold_junctions as model
from .. import scene_roof_network as scenes
from ..evaluate_valleys import human_cases
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import evaluate_fold_junctions as score
from . import roof_return_judge as survey
from .evaluate_roof_crests import read
from .evaluate_valley_network import layers
from .score_parallel_folds import scored
from .trace_height_ridges import inputs, trace


def remaining_valleys(row):
    cv2.setNumThreads(1)
    uid = row["id"]
    roof_drawing = trace(uid, "v23")["reviewCrests"]["lines"]
    im, roof, g, b = inputs(uid)
    xyz = score.later.points(uid, b, g, register=score.fresh.LATE)
    measured = survey.references(fold_retrace.extract(im, roof, g)[0], survey.Judge(xyz, g))
    refs = (np.asarray(measured["valley"]) * g).tolist()
    groups = {
        kind: [(np.asarray(r["points"]) * g).tolist() for r in roof_drawing if r["kind"] == kind]
        for kind in score.cases.KINDS
    }
    matched = {i for i, _ in line_match_pairs(refs, groups["valley"])}
    outcomes = []
    for i, target in enumerate(refs):
        if i in matched:
            continue
        fractions = {
            k: coverage([target], lines)["human"]["fraction"] for k, lines in groups.items()
        }
        if line_match_pairs([target], groups["valley"]):
            cause = "competesForValley"
        elif line_match_pairs([target], groups["ridge"] + groups["hip"]):
            cause = "wholeLineOtherType"
        elif fractions["valley"] >= 0.20:
            cause = "partialValley"
        elif max(fractions["hip"], fractions["ridge"]) >= 0.20:
            cause = "partialOtherType"
        else:
            cause = "noTraceCovering20Percent"
        outcomes.append(
            dict(
                building=uid,
                referenceM=target,
                lengthM=float(np.linalg.norm(np.subtract(*target))),
                shares=fractions,
                category=cause,
            )
        )
    return uid, outcomes


def audit_misses(records):
    rows = score.fresh.roster()[1]
    results = []
    with ProcessPoolExecutor(4) as pool:
        for uid, outcomes in pool.map(remaining_valleys, rows):
            n = records[uid]["dense"]["review"]["after"]["valley"]["missed"]
            if n != len(outcomes):
                raise ValueError("Miss audit differs from the frozen panel on " + uid)
            results.extend(outcomes)
    return dict(
        reference="Fixed-coordinate later survey, review drawing",
        count=len(results),
        categories=dict(Counter(r["category"] for r in results)),
        shorterThanNewValleyThreshold=sum(r["lengthM"] < 3.1 for r in results),
        rows=results,
    )


def local_human():
    # The local signed-photo panel has no corresponding registered individual
    # laser flight. Exercise that actual inference path with the original photo.
    previous = read(score.OUT.parent / "roof-pair-axes-v18/human-edits.json")
    original = {r["object"]: r for r in previous["roofs"]}
    rows = []
    fields = ("marked", "matched", "missed", "wrong", "coveredM", "unconfirmed")
    totals = {k: {v: Counter() for v in ("before", "after")} for k in score.cases.KINDS}
    for record, scene, obj, labels, complete, photo in human_cases(Path("data")):
        old = original[obj["id"]]
        if (old["source"], old["signed"], old["complete"]) != (
            scene["image_sha256"],
            record["reviewSha256"],
            complete,
        ):
            raise ValueError("Signed Mooroolbark source changed")
        matrix, g = scenes.grid(scene)
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        v21 = model.parent.parent.predict(photo, roof, g)
        before = model.parent.apply(photo, roof, g, v21)
        after = model.apply(photo, roof, g, before, original=photo)
        refs = {
            k: [(np.c_[p, [1, 1]] @ matrix).tolist() for kind, p in labels if kind == k]
            for k in score.cases.KINDS
        }
        output = dict(
            address=old["address"], source=old["source"], humanEdit=old["signed"], complete=complete
        )
        for tier, base in layers(before).items():
            new = layers(after)[tier]
            if base["lines"] != new["lines"] or base["apexes"] != new["apexes"]:
                raise ValueError("Geometry changed without registered survey evidence")
            panel = {}
            for version, layer in (("before", base), ("after", new)):
                measured = scored(refs, layer["lines"], roof, g, complete, None, {})
                panel[version] = {k: {f: measured[k][0][f] for f in fields} for k in measured}
                if tier == "review":
                    for k, v in panel[version].items():
                        totals[k][version].update(v)
            output[tier] = panel
        rows.append(output)
    if len(rows) != len(original):
        raise ValueError("Missing human-edited roof")
    return dict(
        roofs=len(rows), complete=sum(r["complete"] for r in rows), review=totals, perRoof=rows
    )
