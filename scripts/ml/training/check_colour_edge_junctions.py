"""Freeze both automatic drawings on the same registered pixels before opening the evaluation marks."""

import argparse
import gzip
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import colour_edge_competitors, colour_edge_refit
from .. import colour_edge_junctions as model
from .. import wing_valley_spans as wings
from ..experiments.roof_benchmark.reviews import line_match_pairs
from . import check_wing_junction_choice as previous
from .small_eave_returns import digest, read, write
from .train_colour_edge_junctions import OUT, WORK
from .valley_span_metrics import measure

parent = previous.previous


def stamps():
    return dict(
        inference=digest(Path(model.__file__)),
        competingEngine=digest(Path(colour_edge_competitors.__file__)),
        competingWeights=digest(model.MODEL.with_name(model.VERSION + "-competing-fold.npz")),
        naturalWeights=digest(model.MODEL.with_name(model.VERSION + "-natural-stops.npz")),
        placementEngine=digest(Path(colour_edge_refit.__file__)),
        placementWeights=digest(model.MODEL.with_name(model.VERSION + "-placement.npz")),
        weights=digest(model.MODEL.with_suffix(".npz")),
        policy=digest(model.MODEL.with_suffix(".json")),
        roleWeights=digest(model.MODEL.with_name(model.VERSION + "-role.npz")),
        calibration=digest(WORK / "calibration.json"),
        baseline=digest(previous.WORK / "predictions.jsonl"),
        earlier=previous.stamps(),
    )


def prediction(task):
    cv2.setNumThreads(1)
    row = task[0]
    g, views, raw, prepared = parent.previous.photographic_input(task)
    base = parent.previous.trained()[0]
    graph = parent.previous.model.apply(raw, prepared, g, base["policy"], base["weights"])
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    inputs = wings.observe(graph, roof, g, views, wings.registered()[1], wings.field_models()[0])
    before = after = graph
    proposal = dict(offers=[], withheld={})
    if inputs is not None:
        before, legacy, candidates = model.earlier(graph, inputs, g, views)
        card, weights = model.registered()
        setting = card["policy"]["single" if len(views) == 1 else "multiple"]
        proposal = (
            dict(offers=[])
            if setting.get("preservePrevious")
            else model.proposals(graph, before, legacy, candidates, inputs[0], g, views, weights)
        )
        after = model.finish(graph, before, legacy, inputs[0], g, views, proposal, card, weights)
    surviving = {q["id"]: q for q in after["lines"]}
    if any(
        surviving.get(q["id"], {}).get("points") != q["points"]
        for q in graph["lines"]
        if wings.protected(q)
    ):
        raise ValueError("Locked junction moved on " + row["id"])
    a, b = [parent.eaves.valleys(d) for d in (before, after)]
    old, new = ({previous.key(p) for p in arm} for arm in (a, b))
    return dict(
        id=row["id"],
        before=a,
        after=b,
        changes=[] if old == new else [dict(added=len(new - old), removed=len(old - new))],
        otherFolds={
            k: {
                a: [q["points"] for q in d["lines"] if q["kind"] == k]
                for a, d in (("before", before), ("after", after))
            }
            for k in ("ridge", "hip")
        },
    )


def freeze():
    stamp = stamps()
    if stamp["baseline"] != read(previous.OUT / "comparison.json")["seal"]["predictions"]:
        raise ValueError("Published baseline changed")
    previous_rows = {
        r["id"]: r for r in map(json.loads, (previous.WORK / "predictions.jsonl").open())
    }
    p = WORK / "predictions.jsonl"
    with ProcessPoolExecutor(7) as pool, p.with_suffix(".tmp").open("w") as out:
        for i, r in enumerate(pool.map(prediction, parent.eaves.replay_inputs(), chunksize=2), 1):
            b = previous_rows.pop(r["id"])
            if r["before"] != b["after"] or any(
                r["otherFolds"][k]["before"] != b["otherFolds"][k]["after"] for k in r["otherFolds"]
            ):
                raise ValueError("Earlier drawing failed to reproduce on " + r["id"])
            out.write(json.dumps(r, separators=(",", ":")) + "\n")
            if i % 200 == 0:
                print("Frozen drawings", i, flush=True)
    if previous_rows or stamps() != stamp:
        raise ValueError("Incomplete roster or weights changed during prediction")
    p.with_suffix(".tmp").replace(p)
    write(WORK / "seal.json", dict(**stamp, predictions=digest(p)))


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    parent.judge.score(WORK, OUT, Path(model.__file__), previous.OUT)
    data = {r["id"]: r for r in map(json.loads, (WORK / "predictions.jsonl").open())}
    ancestor = {r["id"]: r for r in map(json.loads, (parent.WORK / "predictions.jsonl").open())}
    prior_unmatched = read(parent.OUT / "selection-audit.json")["roofs"]
    groups, focus, local = {}, {}, {}
    for row in parent.eaves.parent.population():
        uid, g = row["id"], row["metresPerPixel"]
        group = (
            "local"
            if row["split"] == "human-evaluation"
            else "stepped"
            if parent.eaves.parent.stepped(row)
            else "control"
        )
        marks = np.array(
            [q["points"] for q in row["internalLines"] if q["kind"] == "valley"]
        ).reshape(-1, 2, 2)
        earlier = {previous.key(q) for q in ancestor[uid]["before"]}
        pairs = {}
        tally = groups.setdefault(group, Counter())
        wrong, unmatched = {}, {}
        near = [a["index"] for a in prior_unmatched.get(uid, []) if a["stage"] == "missedShortlist"]
        for arm in ("before", "after"):
            p = np.array(data[uid][arm]).reshape(-1, 2, 2)
            match = dict(line_match_pairs((marks * g).tolist(), (p * g).tolist()))
            pairs[arm] = match
            hit = set(match.values())
            added = {j for j, q in enumerate(p) if previous.key(q) not in earlier}
            wrong[arm] = [p[j] * g for j in sorted(added - hit)]
            unmatched[arm] = [q * g for j, q in enumerate(p) if j not in hit]
            m = measure((marks * g).tolist(), (p * g).tolist())
            if group == "local":
                local.setdefault(uid, {})[arm] = dict(
                    missed=len(marks) - len(hit),
                    matched=sorted(match),
                    false=len(unmatched[arm]) if row["foldsComplete"] else 0,
                    unverified=0 if row["foldsComplete"] else len(unmatched[arm]),
                    coveredM=round(m["coveredM"], 3),
                )
            tally.update(
                {
                    arm + "New": len(added),
                    arm + "NewMatched": len(hit & added),
                    arm + "NewUnmatched": len(added - hit),
                    arm + "Precise": len(m["precise"]),
                    arm + "DroppedPairMatched": sum(i in match for i in near),
                }
            )
            if uid == previous.FOCUS:
                focus["survey"] = previous.detail(marks[2], marks[2], g)
                focus[arm] = previous.detail(p[match[2]] if 2 in match else None, marks[2], g)
                focus.setdefault("markedLengthByValleyM", {})[arm] = [
                    round(measure([(g * mark).tolist()], (g * p).tolist())["coveredM"], 4)
                    for mark in marks
                ]
        retained_false = len(line_match_pairs(wrong["before"], wrong["after"]))
        tally.update(
            oldFalseStillNew=retained_false,
            oldFalseSamePhysicalBranch=len(line_match_pairs(wrong["before"], unmatched["after"])),
            droppedPairs=len(near),
            regained=len(set(pairs["after"]) - set(pairs["before"])),
            lost=len(set(pairs["before"]) - set(pairs["after"])),
        )
    write(
        OUT / "branch-audit.json",
        dict(
            commonParent=read(parent.OUT / "comparison.json")["seal"]["parent"],
            groups=groups,
            local=local,
            pictured=dict(id=previous.FOCUS, **focus),
        ),
    )
    for src, dest in (
        (WORK / "predictions.jsonl", OUT / "predictions.jsonl.gz"),
        (WORK / "roster.json", OUT / "training-roofs.json.gz"),
    ):
        with (
            src.open("rb") as f,
            dest.open("wb") as output,
            gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as z,
        ):
            shutil.copyfileobj(f, z)
    shutil.copyfile(WORK / "calibration.json", OUT / "calibration.json")
    write(
        OUT / "endpoint-training.json",
        {
            key: read(WORK / filename)
            for key, filename in (
                ("competingFolds", "competing.json"),
                ("perturbedPairs", "placement.json"),
                ("photographedPairs", "natural-placement.json"),
            )
        },
    )
    print("Branch audit", groups, "pictured", focus, flush=True)


def live():
    base = read(previous.OUT / "scene-regressions.json")

    def request(job):
        case, mode = job
        scene, obj = base[case]["scene"], base[case]["object"]
        version = read(Path("data/scenes") / scene / "latest.json")["model_signature"]
        url = "http://127.0.0.1:3008/api/scenes/roof-network?" + urlencode(
            dict(id=scene, object=obj, version=version, valleyChecks=mode)
        )
        with urlopen(url, timeout=185) as f:
            response = json.load(f)
        return (case, mode), response["modelRetrace"]

    with ThreadPoolExecutor(3) as pool:
        cases = dict(
            pool.map(request, [(c, m) for c in base for m in ("wingjunctions", "colourjunctions")])
        )
    result = {}
    for case, fixture in base.items():
        a, b = (cases[case, m] for m in ("wingjunctions", "colourjunctions"))
        same = {k: a[k] == b[k] for k in ("lines", "roofFaces", "roofAttachments")}
        item = dict(scene=fixture["scene"], object=fixture["object"], identical=same)
        if case == "cambridge":
            for d in (a, b):
                hits = [
                    q
                    for q in d["lines"]
                    if q["kind"] == "valley"
                    and previous.key(q["points"]) == previous.key(fixture["points"])
                ]
                if len(hits) != 1 or len(hits[0]["points"]) != 2:
                    raise ValueError("Straight upper Cambridge connector changed")
            item.update(points=fixture["points"], lengthM=fixture["lengthM"])
        elif not all(same.values()):
            raise ValueError("Sweetland patio or surrounding drawing changed")
        result[case] = item
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "scene-regressions.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["freeze", "audit", "both", "live"])
    stage = p.parse_args().stage
    if stage in ("freeze", "both"):
        freeze()
    if stage in ("audit", "both"):
        audit()
    if stage == "live":
        live()
