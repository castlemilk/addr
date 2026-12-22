"""Replay the frozen intersecting-pitch baseline before scoring automatic valleys and eave corners."""

import csv
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import (
    intersecting_pitch_valleys,
    pitched_wing_routing,
    roof_eave_keypoints,
    roof_valley_contacts,
    wing_junction_lines,
)
from . import check_intersecting_pitches as parent
from . import check_valley_contacts as contact
from .small_eave_returns import digest, read, write
from .terrace_rim_learning import photographed
from .train_intersecting_pitches import CORPUS
from .valley_span_metrics import measure

WORK = Path(".run/cambridge-pitch-corners")
OUT = Path("docs/mooroolbark-residential/pitched-wing-corners")


def dependencies():
    return {
        p.name: digest(p)
        for p in (
            *[
                Path(m.__file__)
                for m in (pitched_wing_routing, wing_junction_lines, roof_eave_keypoints)
            ],
            *[
                m.MODEL.with_suffix(ext)
                for m in (pitched_wing_routing, wing_junction_lines)
                for ext in (".json", ".npz")
            ],
        )
    }


def valleys(drawing):
    return [q["points"] for q in drawing["lines"] if q["kind"] == "valley"]


def replay(task):
    row, graph, stamp, old = task
    cv2.setNumThreads(1)
    roof, g, im, _, views = photographed(row)

    cache = WORK / "parents" / (stamp + ".json")
    if cache.is_file():
        baseline = read(cache)
    else:
        graph = roof_valley_contacts.revise(graph, views, roof, g)
        baseline = intersecting_pitch_valleys.revise(
            graph, graph["roofForm"]["family"], views, roof, g, row["image"]["sha256"]
        )
        write(cache, baseline)
    if valleys(baseline) != old:
        raise ValueError(
            "Replayed drawing differs from the preceding published result on " + row["id"]
        )
    graph = pitched_wing_routing.revise(baseline, im, roof, g, views)
    marks = roof_eave_keypoints.locate(im, roof, g)
    return roof, g, views, roof_eave_keypoints.fit(graph, roof, g, marks)


def prediction(task):
    row, _, _, old = task
    _, _, _, after = replay(task)
    keypoints = after.get("eaveKeypoints", {})
    return dict(
        id=row["id"],
        before=old,
        after=valleys(after),
        rerouted=bool(after.get("wingJunctionRouting")),
        moved=keypoints.get("moved", []) if keypoints.get("applied") else [],
        photographedJunctions=after.get("wingJunctionRouting", {}).get("junctions", []),
    )


def replay_inputs():
    prior = read(parent.OUT / "comparison.json")
    frozen = parent.WORK / "sealed-drawings.jsonl"
    if (
        digest(frozen) != prior["frozen"]["drawings"]
        or parent.implementations() != prior["frozen"]["implementations"]
    ):
        raise ValueError("Frozen previous drawing or implementation differs")
    old = {q["id"]: q["after"] for q in map(json.loads, frozen.open())}
    stamps = {q["id"]: q for q in read(contact.RUN / "frozen.json")["drawings"]}
    with gzip.open(contact.RUN / "drawings.jsonl.gz", "rt") as f:
        graphs = {q["id"]: q["graphs"] for q in map(json.loads, f)}
    tasks = []
    for r in parent.population():
        uid = r["id"]
        signature = stamps[uid]
        key = signature["drawings"]["after"]
        graph = graphs[uid][key]
        raw = (json.dumps(graph, separators=(",", ":")) + "\n").encode()
        if (
            hashlib.sha256(raw).hexdigest() != key
            or signature["photo"] != r["image"]["sha256"]
            or signature["pairedPhoto"] != (r.get("registeredPhoto") or {}).get("sha256")
        ):
            raise ValueError("Changed photo or geometry on " + uid)
        clean = {k: r[k] for k in ("id", "image", "registeredPhoto", "eave", "metresPerPixel")}
        cachekey = hashlib.sha256((uid + key + prior["frozen"]["drawings"]).encode()).hexdigest()
        tasks.append((clean, graph, cachekey, old[uid]))
    return tasks


def freeze():
    tasks = replay_inputs()
    with ProcessPoolExecutor(6) as pool:
        output = list(pool.map(prediction, tasks, chunksize=4))
    file = WORK / "sealed.jsonl"
    file.write_text("".join(json.dumps(q, separators=(",", ":")) + "\n" for q in output))
    write(
        WORK / "seal.json",
        dict(
            predictions=digest(file),
            source=digest(parent.WORK / "sealed-drawings.jsonl"),
            inference=dependencies(),
            roofs=len(output),
        ),
    )


def report():
    seal = read(WORK / "seal.json")
    file = WORK / "sealed.jsonl"
    if digest(file) != seal["predictions"] or seal["inference"] != dependencies():
        raise ValueError("Prediction seal differs")
    preds = {p["id"]: p for p in map(json.loads, file.open())}
    previous = read(parent.OUT / "comparison.json")["groups"]
    groups = {}
    local = []
    results = []
    for r in parent.population():
        p = preds[r["id"]]
        g = r["metresPerPixel"]
        human = r["split"] == "human-evaluation"
        group = (
            "Mooroolbark other human edits"
            if human
            else "stepped survey test"
            if parent.stepped(r)
            else "unstepped survey control"
        )
        stats = groups.setdefault(
            group,
            dict(
                roofs=0,
                rerouted=0,
                adjustedEaves=0,
                newMatches=0,
                lostMatches=0,
                before=Counter(),
                after=Counter(),
            ),
        )
        stats["roofs"] += 1
        stats["rerouted"] += p["rerouted"]
        stats["adjustedEaves"] += bool(p["moved"])
        truth = [
            (np.asarray(q["points"]) * g).tolist()
            for q in r["internalLines"]
            if q["kind"] == "valley"
        ]
        ids = {}
        flat = dict(id=r["id"], group=group, rerouted=p["rerouted"], movedEaves=len(p["moved"]))
        for arm in ("before", "after"):
            m = contact.metrics(truth, p[arm], g, not human or r["foldsComplete"])
            scored = measure(truth, [(np.asarray(q) * g).tolist() for q in p[arm]])
            ids[arm] = set(scored["matches"])
            m["whole"] = len(scored["whole"])
            stats[arm].update(m)
            flat.update({arm + "_" + k: v for k, v in m.items()})
        stats["newMatches"] += len(ids["after"] - ids["before"])
        stats["lostMatches"] += len(ids["before"] - ids["after"])
        results.append(flat)
        if human:
            local.append(
                dict(
                    **flat,
                    scene=r["scene"],
                    marks=[
                        dict(
                            lengthM=round(float(np.linalg.norm(np.subtract(*q))), 3),
                            **{
                                arm: dict(
                                    matched=i in ids[arm],
                                    coveredM=round(
                                        measure([q], [(np.array(t) * g).tolist() for t in p[arm]])[
                                            "coveredM"
                                        ],
                                        3,
                                    ),
                                )
                                for arm in ids
                            },
                        )
                        for i, q in enumerate(truth)
                    ],
                )
            )
    for k, s in groups.items():
        for arm in ("before", "after"):
            s[arm] = {name: round(v, 3) for name, v in s[arm].items()}
        if s["before"] != previous[k]["after"]:
            raise ValueError("The scored baseline differs from the published one in " + k)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    write(
        OUT / "comparison.json",
        dict(
            seal=seal,
            groups=groups,
            local=local,
            survey=digest(CORPUS / "test.jsonl"),
            localEdits=digest(CORPUS / "human-evaluation.jsonl"),
        ),
    )
    print(json.dumps(groups, indent=2), flush=True)


if __name__ == "__main__":
    freeze()
    report()
