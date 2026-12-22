"""Replay the served model on six signed roofs and on the separate assisted Manchester drawing."""

from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from . import fold_retrace as base
from . import scene_roof_network as network
from .evaluate_fold_retrace import EXAMPLE, read
from .evaluate_valley_branches import HISTORY, marks, metric
from .evaluate_valley_endpoints import OUT as ENDS
from .evaluate_valley_endpoints import line_stats, total
from .evaluate_valley_junctions import VARIANTS, views
from .evaluate_valley_traces import OUT, PREVIOUS, frozen
from .evaluate_valleys import compare, human_cases
from .experiments.roof_benchmark.reviews import line_match_pairs
from .scene_fold_evidence import REVIEWS, read_review
from .scene_fold_model import compose, trace_trial_drawing
from .scene_training import atomic_json
from .training.valley_review_confirmation import checksum


def local():
    identity = frozen()["checkpointSha256"]
    history = {r["object"]: r for r in read(PREVIOUS / "human-edits.json")["roofsCompared"]}
    geometry = {r["object"]: r for r in read(ENDS / "human-edits.json")["perRoof"]}
    records = []
    for rec, s, o, refs, complete, photo in human_cases(Path("data")):
        old = history[o["id"]]
        if s["image_sha256"] != old["imageSha256"] or rec["reviewSha256"] != old["referenceSha256"]:
            raise ValueError("Local human drawing changed")
        tr = base.scene_prediction(s, o, photo)
        g = network.grid(s)[1]
        row = {
            k: old[k]
            for k in ("scene", "object", "address", "complete", "referenceSha256", "imageSha256")
        }
        for version, draw in (
            ("before", compose(s, o, photo, tr)),
            ("after", trace_trial_drawing(s, o, photo, tr)),
        ):
            queue = draw["reviewQueue"]
            row[version + "Slots"] = len(queue)
            row[version + "Queue"] = queue
            for view, lines in views(draw["lines"], tr, queue).items():
                pts = metric(lines, s["pixel_to_meters"])
                row[version + view] = compare(refs, pts, complete)
                if version == "before" and row[version + view] != old["before" + view]:
                    raise ValueError("Different signed v5 replay on " + o["id"])
                if s["id"] == "house-25822":
                    reference = [p for kind, p in refs if kind == "valley"]
                    row[version + view + "Tips"] = [
                        dict(
                            mark=i + 1,
                            **line_stats(
                                geometry[o["id"]]["humanSourcePixels"][i], lines[j]["points"], g
                            ),
                        )
                        for i, j in line_match_pairs(reference, pts)
                    ]
        if row["beforeSlots"] != row["afterSlots"]:
            raise ValueError("Extra local review slot")
        records.append(row)
    atomic_json(
        OUT / "human-edits.json",
        dict(checkpointSha256=identity, totals=total(records, VARIANTS), roofs=records),
    )
    src = read(EXAMPLE / "source.json")
    s = read(Path("data/scenes") / src["scene"]["id"] / "latest.json")
    o = next(r for r in s["objects"] if r["id"] == src["object"]["id"])
    g = network.grid(s)[1]
    packet = REVIEWS / s["id"] / (o["id"] + ".json")
    photo = network.read_source(Path("data/scenes") / s["id"], s)
    if checksum(packet) != read(ENDS / "255a.json")["assistedReferenceSha256"]:
        raise ValueError("Assisted reference changed")
    _, seams, _, _ = read_review(packet, s, o, Polygon(o["ring"]))
    targets = [(np.asarray(r["points"]) * g).tolist() for r in seams]
    middle = next(i for i, r in enumerate(seams) if r["id"] == "middle-west-return")
    cache = HISTORY / "imagery"
    tr = base.scene_prediction(s, o, photo, detail_cache=cache)
    result = {}
    for tag, draw in (
        ("before", compose(s, o, photo, tr)),
        ("after", trace_trial_drawing(s, o, photo, tr, detail_cache=cache)),
    ):
        typed, visible = marks(draw["lines"], tr)
        result[tag] = {}
        for label, add in (("allVisible", visible), ("twoChecks", draw["reviewQueue"])):
            lines = typed + add
            pairs = dict(
                line_match_pairs(targets, [(np.asarray(r["points"]) * g).tolist() for r in lines])
            )
            result[tag][label] = dict(
                matchedSeams=len(pairs),
                middleWest=line_stats(seams[middle]["points"], lines[pairs[middle]]["points"], g)
                if middle in pairs
                else None,
            )
    if (
        result["before"]["allVisible"]["middleWest"]
        != read(PREVIOUS / "manchester.json")["gapAfter"]
    ):
        raise ValueError("The Manchester reference replay changed")
    atomic_json(
        OUT / "manchester.json",
        dict(
            sourceSha256=s["image_sha256"],
            referenceSha256=checksum(packet),
            reference="assisted, fold type pending human inspection",
            **result,
        ),
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    local()
