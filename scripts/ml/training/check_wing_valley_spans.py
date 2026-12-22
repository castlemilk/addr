"""Draw from the frozen photos first, then score full drawings and previously missing junctions."""

import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .. import wing_valley_field
from .. import wing_valley_spans as model
from . import check_aerial_valley_roles as previous
from . import check_pitched_wing_corners as eaves
from . import check_wing_crest_contacts as judge
from .calibrate_wing_valley_spans import weights
from .fit_wing_valley_fusion import session
from .small_eave_returns import digest, read, write
from .train_wing_valley_spans import WORK, endpoint_gaps
from .valley_span_metrics import measure

OUT = Path("docs/mooroolbark-residential/wing-valley-spans")
PAIRS = WORK / "test-candidates"


@cache
def trained():
    card = read(WORK / "selected.json")
    for name, file in (
        ("weights", "trained.npz"),
        ("field", "wing-field.onnx"),
        ("fusion", "fusion.npz"),
    ):
        if digest(WORK / file) != card[name]:
            raise ValueError("Weights changed since calibration: " + file)
    with np.load(WORK / "fusion.npz", allow_pickle=False) as archive:
        return card, dict(archive)


def predict(task):
    row = task[0]
    g, views, raw, prepared = previous.photographic_input(task)
    base = previous.trained()[0]
    graph = previous.model.apply(raw, prepared, g, base["policy"], base["weights"])
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    card, fusion = trained()
    product = model.prepare(graph, roof, g, views, weights(), session(), fusion)
    paths, result = model.EMPTY, graph
    if product is not None:
        outline, paths, entries, prior = product
        policy = card["policy"]["single" if len(views) == 1 else "multiple"]
        result = model.draw(graph, outline, g, entries, prior, policy, card["weights"])
    locked = {q["id"]: q["points"] for q in graph["lines"] if model.protected(q)}
    final = {q["id"]: q["points"] for q in result["lines"]}
    if any(final.get(k) != v for k, v in locked.items()):
        raise ValueError("Protected connector changed on " + row["id"])
    path = PAIRS / (row["id"] + ".npz")
    np.savez_compressed(path, paths=paths)
    return dict(
        id=row["id"],
        before=eaves.valleys(graph),
        after=eaves.valleys(result),
        changes=result.get("wingValleySpans", {}).get("changes", []),
        confirmedGeometry=locked,
        pool=digest(path),
        captures=len(views),
        otherFolds={
            k: {
                arm: [q["points"] for q in r["lines"] if q["kind"] == k]
                for arm, r in (("before", graph), ("after", result))
            }
            for k in ("ridge", "hip")
        },
    )


def stamps():
    return dict(
        inference=digest(Path(model.__file__)),
        fieldInference=digest(Path(wing_valley_field.__file__)),
        weights=digest(WORK / "trained.npz"),
        field=digest(WORK / "wing-field.onnx"),
        fusion=digest(WORK / "fusion.npz"),
        policy=digest(WORK / "selected.json"),
        parent=digest(previous.WORK / "predictions.jsonl"),
    )


def freeze():
    stamp = stamps()
    if stamp["parent"] != read(previous.OUT / "comparison.json")["seal"]["predictions"]:
        raise ValueError("Parent release differs")
    with (previous.WORK / "predictions.jsonl").open() as f:
        old = {q["id"]: q for q in map(json.loads, f)}
    PAIRS.mkdir(parents=True, exist_ok=True)
    out = WORK / "predictions.jsonl"
    with ProcessPoolExecutor(7) as pool, out.open("w") as stream:
        for i, r in enumerate(pool.map(predict, eaves.replay_inputs(), chunksize=3), 1):
            base = old.pop(r["id"])
            if r["before"] != base["after"] or any(
                arms["before"] != base["otherFolds"][k]["after"]
                for k, arms in r["otherFolds"].items()
            ):
                raise ValueError("Baseline drawing changed on " + r["id"])
            stream.write(json.dumps(r, separators=(",", ":")) + "\n")
            if i % 200 == 0:
                print("Sealed drawings", i, flush=True)
    if old or stamps() != stamp:
        raise ValueError("Roster or model changed during replay")
    write(WORK / "seal.json", dict(**stamp, predictions=digest(out)))


def report():
    judge.score(WORK, OUT, Path(model.__file__), previous.OUT)
    with (WORK / "predictions.jsonl").open() as f:
        frozen = {q["id"]: q for q in map(json.loads, f)}
    earlier = read(previous.OUT / "missed-junctions.json")["roofs"]
    groups, cases = {}, {}
    for row in eaves.parent.population():
        uid, g = row["id"], row["metresPerPixel"]
        r = frozen[uid]
        group = (
            "Mooroolbark other human edits"
            if row["split"] == "human-evaluation"
            else "stepped survey test"
            if eaves.parent.stepped(row)
            else "unstepped survey control"
        )
        counts = groups.setdefault(group, Counter())
        truth = (
            np.asarray(
                [q["points"] for q in row["internalLines"] if q["kind"] == "valley"]
            ).reshape(-1, 2, 2)
            * g
        )
        arms = {
            a: measure(truth.tolist(), (np.asarray(r[a]) * g).tolist()) for a in ("before", "after")
        }
        hits = {k: set(v["matches"]) for k, v in arms.items()}
        won, lost = sorted(hits["after"] - hits["before"]), sorted(hits["before"] - hits["after"])
        counts.update(
            recovered=len(won),
            lost=len(lost),
            bothEndsBefore=len(arms["before"]["precise"]),
            bothEndsAfter=len(arms["after"]["precise"]),
        )
        counts.update(q["action"] for q in r["changes"])
        marked = earlier.get(uid, [])
        if set(range(len(truth))) - hits["before"] != {m["valleyIndex"] for m in marked}:
            raise ValueError("Historical misses do not align on " + uid)
        if marked or r["changes"] or row["split"] == "human-evaluation":
            path = PAIRS / (uid + ".npz")
            if digest(path) != r["pool"]:
                raise ValueError("Candidate pool changed on " + uid)
            with np.load(path, allow_pickle=False) as data:
                gap = endpoint_gaps(data["paths"], truth)
            markers = []
            for m in marked:
                index = m["valleyIndex"]
                close = bool((gap[:, index] <= 0.5).any())
                old_no = m["result"] in ("noProposals", "noPairWithinTolerance")
                if old_no:
                    counts.update(
                        previousNoPair=1,
                        nowHasPair=int(close),
                        nowDrawn=int(index in won),
                        preciseDrawing=int(index in arms["after"]["precise"]),
                    )
                markers.append(
                    dict(
                        index=index,
                        previous=m["result"],
                        withinHalfMetre=close,
                        matched=index in won,
                        precise=index in arms["after"]["precise"],
                    )
                )
            cases[uid] = dict(
                group=group,
                scene=row.get("scene"),
                baselineMisses=markers,
                gained=won,
                lost=lost,
                before=arms["before"],
                after=arms["after"],
            )
    write(OUT / "junctions.json", dict(groups=groups, toleranceM=0.5, roofs=cases))
    (OUT / "predictions.jsonl.gz").write_bytes(
        gzip.compress((WORK / "predictions.jsonl").read_bytes(), mtime=0)
    )
    print(json.dumps(groups, indent=2), flush=True)


def shortlist(task):
    row = task[0]
    g, views, raw, prepared = previous.photographic_input(task)
    base = previous.trained()[0]
    parent = previous.model.apply(raw, prepared, g, base["policy"], base["weights"])
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    card, fusion = trained()
    product = model.prepare(parent, roof, g, views, weights(), session(), fusion)
    entries = [] if product is None else product[2]
    limits = card["policy"]["single" if len(views) == 1 else "multiple"]
    ranked = []
    passed = []
    for q in entries:
        ranked.append(q["points"])
        if q["score"] >= limits["add"]:
            passed.append(q["points"])
        if q["mate"] is not None and q["pairScore"] >= limits["pair"]:
            passed.extend([q["points"], q["mate"]])
    return (
        row["id"],
        np.asarray(ranked).reshape(-1, 2, 2) * g,
        np.asarray(passed).reshape(-1, 2, 2) * g,
    )


def selection_audit():
    from ..experiments.roof_benchmark.reviews import line_match_pairs

    if stamps() != {k: v for k, v in read(WORK / "seal.json").items() if k != "predictions"}:
        raise ValueError("The drawing model changed")
    report = read(OUT / "junctions.json")["roofs"]
    frozen = {
        r["id"]: r for r in map(json.loads, (WORK / "predictions.jsonl").read_text().splitlines())
    }
    records = {r["id"]: r for r in eaves.parent.population()}
    wanted = {
        uid: [
            m
            for m in case["baselineMisses"]
            if m["previous"] in ("noProposals", "noPairWithinTolerance") and m["withinHalfMetre"]
        ]
        for uid, case in report.items()
    }
    tasks = [t for t in eaves.replay_inputs() if wanted.get(t[0]["id"])]
    groups = {}
    detail = {}
    with ProcessPoolExecutor(6) as pool:
        for uid, ranked, passed in pool.map(shortlist, tasks, chunksize=2):
            r = records[uid]
            ref = (
                np.asarray([q["points"] for q in r["internalLines"] if q["kind"] == "valley"])
                * r["metresPerPixel"]
            )
            near = (endpoint_gaps(ranked, ref) <= 0.5).any(0)
            eligible = (endpoint_gaps(passed, ref) <= 0.5).any(0)
            tally = groups.setdefault(report[uid]["group"], Counter())
            stages = []
            for m in wanted[uid]:
                j = m["index"]
                stage = (
                    "drawnWithinTolerance"
                    if m["precise"]
                    else "passedScore"
                    if eligible[j]
                    else "belowScore"
                    if near[j]
                    else "missedShortlist"
                )
                tally[stage] += 1
                stages.append(dict(index=j, stage=stage, matched=m["matched"]))
            detail[uid] = stages

    def key(line):
        return tuple(sorted(tuple(p) for p in line))

    for uid, r in records.items():
        pred = frozen[uid]
        prior = {key(a) for a in pred["before"]}
        fresh = {i for i, p in enumerate(pred["after"]) if key(p) not in prior}
        if not fresh:
            continue
        case = report[uid]
        tally = groups.setdefault(case["group"], Counter())
        g = r["metresPerPixel"]
        refs = [np.array(q["points"]) * g for q in r["internalLines"] if q["kind"] == "valley"]
        hit = {k for _, k in line_match_pairs(refs, [np.array(q) * g for q in pred["after"]])}
        tally.update(newDrawn=len(fresh), newMatched=len(hit & fresh))
        if r["split"] != "human-evaluation" or r["foldsComplete"]:
            tally["newUnmatched"] += len(fresh - hit)
        else:
            tally["newUnverified"] += len(fresh - hit)
    write(OUT / "selection-audit.json", dict(toleranceM=0.5, groups=groups, roofs=detail))
    print(json.dumps(groups, indent=2), flush=True)


if __name__ == "__main__":
    freeze()
    report()
    selection_audit()
