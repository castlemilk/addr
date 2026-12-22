"""Freeze and score outlet corrections on a second unseen area and recheck the earlier drawings."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import roof_valley_outlets as model
from ..scene_training import atomic_json
from . import confirm_valley_placement_roofs as panel
from . import evaluate_valley_placement as first
from .prepare_parallel_folds import compressed, saved

OUT = panel.OUT
DRAW = OUT / "drawings.json.gz"
LOCAL = OUT / "mooroolbark-drawings.json.gz"
SEAL = OUT / "drawing-seal.json"
REFS = OUT / "references.json.gz"
ROWS = OUT / "per-roof.json.gz"
RESULTS = OUT / "results.json"
VERSIONS = (*first.VERSIONS, "v28.1")
TIERS = first.TIERS
METRICS = first.old.METRICS
digest = first.digest


def keep(graph):
    fields = (*first.FIELDS, "valleyOutletEdits")
    return {
        t: first.initial.keep(graph if t == "automatic" else graph["reviewCrests"], fields)
        for t in TIERS
    }


@cache
def changes():
    return saved(first.DRAW)


def initial_layers(uid):
    before = first.baseline(uid)
    after = {t: changes().get(uid, {}).get(t, before[t]) for t in TIERS}
    return {"v27.1": before, "v28": after}


def draw(uid):
    cv2.setNumThreads(1)
    fresh = uid in panel.roster()[1]
    ds = panel if fresh else first.dataset(uid)
    if not fresh and not any(
        e["method"] == "place"
        for tier in changes().get(uid, {}).values()
        for e in tier["valleyPlacementEdits"]
    ):
        return uid, {}
    photo, roof, g, bounds, native = ds.inputs(uid)
    cloud = first.old.ev.bench.raw.points(uid, bounds, g, register=ds.EARLY)
    if fresh:
        base = first.initial.tracer.trace(uid, "v27.1")
        intermediate = model.parent.apply(photo, roof, g, base, cloud, native)
        stages = {"v27.1": keep(base), "v28": keep(intermediate)}
    else:
        stages = initial_layers(uid)
        intermediate = first.previous.combine(stages["v28"], model.parent)
    final = model.apply(photo, roof, g, intermediate, cloud, native)
    result = keep(final)
    for tier, layer in result.items():
        prior = stages["v28"][tier]["lines"]
        allowed = {e["id"] for e in layer["valleyOutletEdits"]}
        if len(prior) != len(layer["lines"]):
            raise ValueError("An endpoint correction changed the line count")
        for a, b in zip(prior, layer["lines"], strict=True):
            if a == b:
                continue
            if (
                a["id"] != b["id"]
                or a["id"] not in allowed
                or a["kind"] != "valley"
                or a.get("checked")
                or a.get("humanEdited")
            ):
                raise ValueError(f"Unexpected geometry change on {uid}")
    if fresh:
        return uid, {**stages, "v28.1": result}
    return uid, {t: layer for t, layer in result.items() if layer["valleyOutletEdits"]}


def local_draws():
    results = {}
    for uid, frozen in saved(first.LOCAL).items():
        directory = Path("data/scenes") / frozen["scene"]
        scene = first.human.read(directory / "latest.json")
        if frozen["source"] != scene["image_sha256"]:
            raise ValueError("Local source image changed")
        obj = next(o for o in scene["objects"] if o["id"] == uid)
        photo = first.scenes.read_source(directory, scene)
        _, g = first.scenes.grid(scene)
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        graph = first.previous.combine(frozen["layers"]["v28"], model.parent)
        results[uid] = keep(model.apply(photo, roof, g, graph, original=photo))
    return results


def seal(workers):
    registration = dict(
        version=model.VERSION, code=digest(model.__file__), parent=digest(model.parent.REGISTRATION)
    )
    if model.REGISTRATION.exists() and first.old.read(model.REGISTRATION) != registration:
        raise ValueError("The frozen outlet check changed")
    atomic_json(model.REGISTRATION, registration)
    fresh = set(panel.roster()[1])
    replay = {r["id"] for r in saved(first.ROWS)}
    if (fresh & (replay | first.fit.fitting.selection().keys())) or len(replay) != 335:
        raise ValueError("The confirmation area overlaps fitting or earlier roofs")
    identity = dict(
        model=digest(model.REGISTRATION),
        first=digest(first.SEAL),
        earlier=digest(panel.EARLY),
        roster=digest(panel.MANIFEST),
        humans=digest(first.LOCAL),
    )
    if SEAL.exists():
        if first.old.read(SEAL) != {**identity, "drawings": digest(DRAW), "local": digest(LOCAL)}:
            raise ValueError("The confirmation drawings no longer match the seal")
        return
    if panel.LATE.exists():
        raise ValueError("The confirmation survey was already opened")
    with ProcessPoolExecutor(workers) as pool:
        table = {
            uid: stages
            for uid, stages in pool.map(draw, sorted(replay | fresh), chunksize=2)
            if stages
        }
    compressed(DRAW, table)
    compressed(LOCAL, local_draws())
    atomic_json(SEAL, {**identity, "drawings": digest(DRAW), "local": digest(LOCAL)})
    print(
        "Sealed",
        len(replay),
        "replays and",
        len(fresh),
        "unseen roofs plus six signed local roofs",
        flush=True,
    )


@cache
def sealed():
    info = first.old.read(SEAL)
    if info["drawings"] != digest(DRAW) or info["local"] != digest(LOCAL):
        raise ValueError("Unsealed comparison drawing")
    return saved(DRAW)


def layers(uid):
    if uid in panel.roster()[1]:
        return sealed()[uid]
    base = initial_layers(uid)
    return {**base, "v28.1": {t: sealed().get(uid, {}).get(t, base["v28"][t]) for t in TIERS}}


def reference(uid):
    return first.initial.verify_fresh(uid, panel)


@cache
def independent_refs():
    return {**first.archives()[1], **saved(REFS)}


@cache
def earlier_rows():
    return {r["id"]: r for r in saved(first.ROWS)}


def truth(uid):
    ds = panel if uid in panel.roster()[1] else first.dataset(uid)
    ref = independent_refs()[uid]
    _, roof, g, b, _ = ds.inputs(uid)
    if g != ref["g"]:
        raise ValueError("Survey and image scale differ")
    cloud = first.old.ev.bench.later.points(
        uid, b, g, register=ds.TEST_LATE if ds is first.old.ev.data else ds.LATE
    )
    joins = [j for j in ref["physicalJoins"] if j["verified"]]
    judge = first.old.ev.previous.surface.Judge(cloud, g, joins)
    refs = {
        **ref["refs"],
        "valley": [p for p in ref["refs"]["valley"] if judge.verify(p)["accepted"]],
    }
    return roof, g, refs, judge, joins


def measure(uid):
    cv2.setNumThreads(1)
    previous = earlier_rows().get(uid)
    group = (
        "unseen60"
        if previous is None
        else "first45"
        if previous["group"] == "fresh"
        else "replay290"
    )
    stages = layers(uid)
    ds = panel if previous is None else first.dataset(uid)
    row = dict(id=uid, group=group, stratum=ds.roster()[1][uid].get("stratum"))
    roof, g, refs, judge, joins = truth(uid)
    metres = [np.asarray(q) * g for q in refs["valley"]]
    row["referenceM"] = first.old.ev.bench.coverage(metres, [])["human"]["totalM"]
    for t in TIERS:
        scores = {}
        lines = {v: stages[v][t]["lines"] for v in VERSIONS}
        for v in VERSIONS:
            if previous and v in first.VERSIONS:
                scores[v] = previous[t][v]
            elif v == "v28.1" and lines[v] == lines["v28"]:
                scores[v] = scores["v28"]
            else:
                raw = first.old.ev.measure(lines[v], refs, judge, joins, g)
                scores[v] = {k: raw[k] for k in METRICS}
        pairs, gained, lost = first.paired_error(
            metres, lines["v27.1"], lines["v28.1"], roof, g, versions=("v27.1", "v28.1")
        )
        row[t] = {
            **scores,
            "paired": pairs,
            "gained": gained,
            "lost": lost,
            "outletChecks": stages["v28.1"][t].get("valleyOutletEdits", []),
        }
    return row


def human_scores():
    frozen = first.old.read(first.HUMAN)
    goals = {r["id"]: r for r in frozen["rows"]}
    local = saved(LOCAL)
    rows = []
    for _record, scene, obj, marks, complete, _ in first.human.human_cases(Path("data")):
        uid = obj["id"]
        out = dict(id=uid, scene=scene["id"], complete=complete)
        for t, layer in local[uid].items():
            frame = np.asarray(scene["pixel_to_meters"])
            result = first.human.compare(
                marks, first.human.valleys(layer["lines"], frame), complete
            )
            out[t] = {v: goals[uid][t][v] for v in first.VERSIONS}
            out[t]["v28.1"] = result
        rows.append(out)
    totals = {
        t: {v: {k: sum(r[t][v][k] for r in rows) for k in rows[0][t][v]} for v in VERSIONS}
        for t in TIERS
    }
    return dict(sets=totals, rows=rows)


def summarize(rows):
    out = dict(roofs=len(rows), referenceM=sum(r["referenceM"] for r in rows))
    for t in TIERS:
        totals = {v: {k: sum(r[t][v][k] for r in rows) for k in METRICS} for v in VERSIONS}
        pairs = [p for r in rows for p in r[t]["paired"]]

        out[t] = {
            **totals,
            "paired": first.distance_summary(pairs, versions=("v27.1", "v28.1")),
            "changedPairs": first.distance_summary(
                [p for p in pairs if p["changed"]], versions=("v27.1", "v28.1")
            ),
            "gained": sum(len(r[t]["gained"]) for r in rows),
            "lost": sum(len(r[t]["lost"]) for r in rows),
            "outletChecks": sum(len(r[t]["outletChecks"]) for r in rows),
        }
    return out


def score(workers):
    seal(workers)
    if first.old.read(panel.LATE)["reservation"] != digest(panel.MANIFEST):
        raise ValueError("Confirmation survey belongs to another panel")
    with ProcessPoolExecutor(workers) as pool:
        compressed(REFS, dict(pool.map(reference, sorted(panel.roster()[1]))))
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(measure, sorted(independent_refs()), chunksize=2))
    compressed(ROWS, rows)
    groups = {
        k: summarize([r for r in rows if r["group"] == k])
        for k in ("replay290", "first45", "unseen60")
    }
    groups["all395"] = summarize(rows)
    overview = dict(
        sets=groups,
        local=human_scores(),
        seal=digest(SEAL),
        laterFlight=digest(panel.LATE),
        references=digest(REFS),
        ledger=digest(ROWS),
        evaluator=digest(__file__),
    )
    atomic_json(RESULTS, overview)
    with (OUT / "per-roof.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["building", "group", "tier", "version", "referenceM", *METRICS])
        for r in rows:
            for t in TIERS:
                for v in VERSIONS:
                    writer.writerow(
                        [r["id"], r["group"], t, v, r["referenceM"], *(r[t][v][k] for k in METRICS)]
                    )
    for k, r in groups.items():
        print(
            k,
            {
                v: [
                    round(r["automatic"][v][m], 2)
                    for m in ("valleyM", "matched", "missed", "false", "unresolved")
                ]
                for v in VERSIONS
            },
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "score"))
    cli.add_argument("--workers", type=int, default=7)
    args = cli.parse_args()
    (seal if args.stage == "seal" else score)(args.workers)
