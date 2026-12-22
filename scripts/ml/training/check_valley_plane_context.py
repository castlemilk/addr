"""Freeze the plane-context trial against the previous drawings, then open the roof references."""

import argparse
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import valley_plane_context as model
from . import check_valley_colour_spans as prior
from . import check_wing_valley_spans as pool_archive
from .prepare_valley_junction_pairs import cross_section
from .review_valley_colour_spans import CAMBRIDGE, FOCUS, compare_marks
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import reference_pairs
from .train_valley_plane_context import OUT, WORK
from .train_wing_valley_spans import endpoint_gaps
from .valley_span_metrics import measure


def marks():
    return dict(
        inference=digest(Path(model.__file__)),
        weights=digest(model.MODEL.with_suffix(".npz")),
        policy=digest(model.MODEL.with_suffix(".json")),
        parent=prior.stamps(),
        previous=digest(prior.WORK / "predictions.jsonl"),
    )


def predict(task):
    cv2.setNumThreads(1)
    row = task[0]
    g, views, raw, prep = prior.baseline.parent.previous.photographic_input(task)
    card = prior.baseline.parent.previous.trained()[0]
    graph = prior.baseline.parent.previous.model.apply(
        raw, prep, g, card["policy"], card["weights"]
    )
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    before = model.previous.revise(graph, roof, g, views)
    after = model.apply(before, roof, g, views)
    removable = {q["id"] for q in model.candidates(before)}
    kept = {q["id"]: q for q in after["lines"]}
    for q in before["lines"]:
        if q["id"] not in removable or q["id"] in kept:
            if kept.get(q["id"]) != q:
                raise ValueError("Line or junction moved on " + row["id"])
    if any(
        before.get(k) != after.get(k)
        for k in ("roofFaces", "roofAttachments", "apexes", "terraceSteps")
    ):
        raise ValueError("Roof topology changed on " + row["id"])
    return dict(
        id=row["id"],
        before=prior.baseline.parent.eaves.valleys(before),
        after=prior.baseline.parent.eaves.valleys(after),
        changes=after.get("valleyPlaneContext", {}).get("changes", []),
        ambiguousReturns=after.get("valleyPlaneContext", {}).get("ambiguousReturns", []),
        lineEvidence=after.get("valleyPlaneContext", {}).get("lineEvidence", []),
        otherFolds={
            k: {
                a: [q["points"] for q in d["lines"] if q["kind"] == k]
                for a, d in (("before", before), ("after", after))
            }
            for k in ("ridge", "hip")
        },
    )


def freeze():
    stamp = marks()
    if stamp["previous"] != read(prior.OUT / "comparison.json")["seal"]["predictions"]:
        raise ValueError("Earlier evaluation drawings changed")
    previous = {r["id"]: r for r in map(json.loads, (prior.WORK / "predictions.jsonl").open())}
    dest = WORK / "predictions.jsonl"
    tmp = dest.with_suffix(".tmp")
    with ProcessPoolExecutor(7) as pool, tmp.open("w") as f:
        for i, r in enumerate(
            pool.map(predict, prior.baseline.parent.eaves.replay_inputs(), chunksize=3), 1
        ):
            base = previous.pop(r["id"])
            if r["before"] != base["after"] or any(
                a["before"] != base["otherFolds"][k]["after"] for k, a in r["otherFolds"].items()
            ):
                raise ValueError("Previous drawing did not replay on " + r["id"])
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
            if i % 400 == 0:
                print("Frozen roofs", i, flush=True)
    if previous or stamp != marks():
        raise ValueError("Incomplete or mixed replay")
    tmp.replace(dest)
    write(WORK / "seal.json", dict(**stamp, predictions=digest(dest)))


def audit():
    OUT.mkdir(exist_ok=True, parents=True)
    prior.scoring.score(WORK, OUT, Path(model.__file__), prior.OUT)
    content = (WORK / "predictions.jsonl").read_bytes()
    (OUT / "predictions.jsonl.gz").write_bytes(gzip.compress(content, mtime=0))
    roster = WORK / "roster.json"
    if digest(roster) != model.registered()[0]["split"]:
        raise ValueError("Photo roster differs from the training run")
    (OUT / "training-roofs.json.gz").write_bytes(gzip.compress(roster.read_bytes(), mtime=0))
    pred = {r["id"]: r for r in map(json.loads, content.splitlines())}
    frozen = read(prior.OUT / "human-matching.json")
    terrace = next(c["id"] for c in frozen["referenceSets"] if c["key"] == "extra-1")
    with (pool_archive.WORK / "predictions.jsonl").open() as f:
        pool_hash = {r["id"]: r["pool"] for r in map(json.loads, f)}
    focused = {}
    count = {}
    retained = {}
    surveyed_withdrawals = []
    misses = []
    for r in prior.baseline.parent.eaves.parent.population():
        key = r["id"]
        d = pred[key]
        g = r["metresPerPixel"]
        local = r["split"] == "human-evaluation"
        if not local:
            for change in d["changes"]:
                surveyed_withdrawals.append(
                    dict(
                        id=key,
                        line=change["line"],
                        points=change["points"],
                        section=cross_section(change["points"], r),
                    )
                )
        if key in (CAMBRIDGE, FOCUS, terrace):
            focused[key] = dict(
                valleys=compare_marks(r, d),
                before=d["before"],
                after=d["after"],
                changes=d["changes"],
                ambiguousReturns=d["ambiguousReturns"],
                lineEvidence=d["lineEvidence"],
            )
        if not local and not prior.baseline.parent.eaves.parent.stepped(r):
            continue
        truth = (
            np.array([q["points"] for q in r["internalLines"] if q["kind"] == "valley"]).reshape(
                -1, 2, 2
            )
            * g
        )
        mm = measure(truth.tolist(), (np.asarray(d["after"]) * g).tolist())
        before = measure(truth.tolist(), (np.asarray(d["before"]) * g).tolist())
        group = "Mooroolbark" if local else "stepped"
        changes = retained.setdefault(group, Counter())
        for metric in ("matches", "whole", "precise"):
            changes[metric + "Lost"] += len(set(before[metric]) - set(mm[metric]))
            changes[metric + "Gained"] += len(set(mm[metric]) - set(before[metric]))
        changes["markedLengthLostM"] += max(0, before["coveredM"] - mm["coveredM"])
        missing = set(range(len(truth))) - set(mm["matches"])
        if not missing:
            continue
        path = pool_archive.PAIRS / (key + ".npz")
        if digest(path) != pool_hash[key]:
            raise ValueError("Earlier candidate pool changed")
        with np.load(path) as z:
            p = z["paths"]
        valid = reference_pairs(p, truth)
        gap = endpoint_gaps(p, truth)
        for j in sorted(missing):
            matches = np.flatnonzero(valid[:, j])
            index = None
            if len(matches):
                bucket = "matching candidate"
                index = matches[np.argmin(gap[matches, j])]
            elif len(p) and gap[:, j].min() <= 1.0:
                bucket = "both ends within one metre"
                index = np.argmin(gap[:, j])
            else:
                bucket = "no pair within one metre"
            count.setdefault(group, Counter())[bucket] += 1
            misses.append(
                dict(
                    id=key,
                    group=group,
                    valley=j + 1,
                    bucket=bucket,
                    nearestEndpointErrorM=round(float(gap[:, j].min()), 3) if len(p) else None,
                    candidate=(p[index] / g).tolist() if index is not None else None,
                    candidateEndpointErrorM=round(float(gap[index, j]), 3)
                    if index is not None
                    else None,
                )
            )
    write(
        OUT / "review.json",
        dict(
            focus=focused,
            missesByPool=count,
            matchedReferenceChanges=retained,
            misses=misses,
            surveyedWithdrawals=surveyed_withdrawals,
        ),
    )
    print("Remaining misses by frozen image-candidate pool", count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["both", "freeze", "audit", "live"], default="both", nargs="?"
    )
    stage = parser.parse_args().stage
    if stage in ("both", "freeze"):
        freeze()
    if stage in ("both", "audit"):
        audit()
    if stage == "live":
        prior.live("colourspans", "valleyplanes", OUT)
