"""Freeze photo-only alternatives on four panels and score against independent marks."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import roof_valley_face_cuts as model
from ..scene_training import atomic_json
from . import valley_face_cut_roster as roster
from .fit_valley_edge_routes import agreement
from .prepare_parallel_folds import compressed, saved

last, first = roster.last, roster.last.parent.earlier
OUT, WORK = roster.OUT, roster.WORK
OLD, BASE, NEW = "v37 aerial", "v38.2 aerial", "v39 aerial"
VERSIONS = (OLD, BASE, NEW)
PANELS = ("human", roster.PANEL, last.parent.EXTRA, last.parent.roster.FRESH)


def tasks():
    return [j for j in last.parent.tasks() if j[0] in PANELS] + [
        (roster.PANEL, t) for t in roster.TILES
    ]


def saved_parents(area, tile):
    if area == roster.PANEL:
        doc = saved(WORK / f"new-parents-{tile}.json.gz")
        if doc["checkpoint"] != model.DIGEST(model.parent.CARD):
            raise ValueError("Changed stored baseline")
        return {r["id"]: r for r in doc["rows"]}
    p = saved(last.parent.WORK / f"paired-{area}-{tile}.json.gz")
    c = saved(last.WORK / f"predicted-{area}-{tile}.json.gz")
    if (p["checkpoint"], c["checkpoint"]) != (
        model.DIGEST(model.parent.joined.CARD),
        model.DIGEST(model.parent.CARD),
    ):
        raise ValueError("Incorrect baseline registration")
    a, b, v = (
        (last.BEFORE, last.parent.AFTER, last.V)
        if area == "human"
        else (first.RGB[0], last.parent.RGB, last.RGB)
    )
    by_id = {r["id"]: r for r in c["rows"]}
    rows = {}
    for r in p["rows"]:
        s = by_id[r["id"]]
        if s["input"] != r["input"]:
            raise ValueError("Baseline registration mismatch")
        emitted = {e["id"] for e in s[v]["lines"]}
        review = [
            {**e, "kind": "unclassified"}
            for e in r[b]["lines"] + r[b + " seams"]
            if e["id"] not in emitted
        ]
        rows[r["id"]] = dict(
            previous=r[a],
            input=r["input"],
            graph={
                **s[v],
                "visibleSeams": review,
                "faceAudit": {"uncertainBoundaries": len(review)},
                "source": r[b + " source"],
            },
        )
    if set(rows) != set(by_id):
        raise ValueError("Inconsistent baseline coverage")
    return rows


def draw(job):
    area, tile = job
    parents = saved_parents(area, tile)
    rows = []
    card, heads = model.registered()
    with roster.context(area) as key:
        for uid, im, roof, g in roster.roster.frames(key, tile):
            r = parents[uid]
            if first.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Photograph or footprint changed")
            graph, prev = r["graph"], r["previous"]
            opts, corners = model.proposals(im, roof, g, graph, prev)
            field = model.parent.joined.plane.field_model.infer(im, roof, g)
            x = model.attributes(im, roof, g, field, graph, prev, opts, corners)
            scores = model.probabilities(x, heads)
            pred = model.apply(
                graph, opts, scores, model.select(opts, scores, card["rules"], graph, g), g
            )
            emitted = {e["id"]: (e["kind"], e["points"], e.get("score")) for e in pred["lines"]}
            if (
                len(emitted) != len(pred["lines"])
                or pred["apexes"] != graph["apexes"]
                or any(
                    emitted.get(e["id"]) != (e["kind"], e["points"], e.get("score"))
                    for e in graph["lines"]
                )
            ):
                raise ValueError("An existing line was redrawn or a summit moved")
            rows.append(
                dict(
                    id=uid,
                    panel=area,
                    tile=tile,
                    g=g,
                    input=r["input"],
                    options=[
                        dict(
                            points=q["points"], family=model.family(q), score=round(float(score), 6)
                        )
                        for q, score in zip(opts, scores, strict=True)
                    ],
                    selected=pred["valleyFaceDecisions"],
                    **{
                        OLD: first.old.compact(prev),
                        BASE: first.old.compact(graph),
                        NEW: first.old.compact(pred),
                    },
                )
            )
    if len(rows) != len(parents):
        raise ValueError("Incomplete drawings")
    compressed(
        WORK / f"trial-{area}-{tile}.json.gz", dict(checkpoint=model.DIGEST(model.CARD), rows=rows)
    )
    print("Drew", area, tile, len(rows), sum(len(r["selected"]) for r in rows), flush=True)


def inputs():
    return {
        k: model.DIGEST(p)
        for k, p in dict(
            weights=model.CARD,
            training=OUT / "training.json",
            prior=last.OUT / "drawing-seal.json",
            survey=OUT / "source.json",
            footprints=OUT / "footprints.json.gz",
            scoring=first.__file__,
            spanScoring=first.old.metric.__file__,
        ).items()
    }


def seal():
    records = []
    for a, t in tasks():
        pack = saved(WORK / f"trial-{a}-{t}.json.gz")
        if pack["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Trial weight mismatch")
        records.extend(pack["rows"])
    ids = {r["id"] for r in records}
    old_ids = {r["id"] for r in saved(last.OUT / "drawings.json.gz") if r["panel"] in PANELS}
    reserved = {q["id"] for tile in saved(OUT / "footprints.json.gz").values() for q in tile}
    train = json.loads((OUT / "training.json").read_bytes())
    if (
        len(ids) != len(records)
        or old_ids & reserved
        or ids != old_ids | reserved
        or ids & set(train["trainingIds"] + train["validationIds"])
    ):
        raise ValueError("Missing, duplicated, or in-sample evaluation roof")
    compressed(OUT / "drawings.json.gz", records)
    atomic_json(
        OUT / "drawing-seal.json",
        dict(**inputs(), roofs=len(records), drawings=model.DIGEST(OUT / "drawings.json.gz")),
    )
    print("Sealed", len(records), "roofs", flush=True)


def grade(job):
    area, tile = job
    frozen = {r["id"]: r for r in saved(WORK / f"sealed-{area}-{tile}.json.gz")}
    with roster.context(area) as key:
        scores = first.grade((key, tile), frozen=frozen, versions=VERSIONS)
        by_id = {r["id"]: r for r in scores}
        for uid, _, _, g, ref, _, _ in first.references(key, tile):
            r, prediction = by_id[uid], frozen[uid]
            marks = np.asarray(ref["valley"]).reshape(-1, 2, 2) * g
            old = set(r[BASE]["valley"]["matches"])
            new = set(r[NEW]["valley"]["matches"])
            missing = sorted(set(range(len(marks))) - old)
            candidates = (
                np.asarray([q["points"] for q in prediction["options"]]).reshape(-1, 2, 2) * g
            )
            quality = agreement(marks[missing], candidates)
            r["panel"] = area
            r["audit"] = dict(
                previousMisses=len(missing),
                withCandidate=int((quality >= 0.5).any(1).sum()),
                withFullCandidate=int((quality >= 0.9).any(1).sum()),
                gained=sorted(new - old),
                lost=sorted(old - new),
                selected=len(prediction["selected"]),
                noCandidate=[
                    i for i, good in zip(missing, (quality >= 0.5).any(1), strict=True) if not good
                ],
            )
            if (
                r[NEW]["structure"]["withoutTwoFaces"]
                or r[NEW]["structure"]["layoutGapM2"] > r[BASE]["structure"]["layoutGapM2"] + 0.003
            ):
                raise ValueError("Broken roof faces")
    return scores


def score(workers):
    seal = json.loads((OUT / "drawing-seal.json").read_bytes())
    if seal != {
        **inputs(),
        "roofs": seal["roofs"],
        "drawings": model.DIGEST(OUT / "drawings.json.gz"),
    }:
        raise ValueError("Frozen drawings or scorer changed")
    tiles = {}
    for r in saved(OUT / "drawings.json.gz"):
        tiles.setdefault((r["panel"], r["tile"]), []).append(r)
    for (a, t), rs in tiles.items():
        compressed(WORK / f"sealed-{a}-{t}.json.gz", rs)
    with ProcessPoolExecutor(workers, initializer=first.old.run.train.dev.init) as pool:
        all_rows = [r for rows in pool.map(grade, tasks()) for r in rows]
    compressed(OUT / "scores.json.gz", all_rows)
    prev = json.loads((last.OUT / "comparison.json").read_bytes())
    result = {}
    for a in PANELS:
        rows = [r for r in all_rows if r["panel"] == a]
        metrics = {v: first.totals(rows, v) for v in VERSIONS}
        if a != roster.PANEL:
            for v, prior in (
                (OLD, last.BEFORE if a == "human" else first.RGB[0]),
                (BASE, last.V if a == "human" else last.RGB),
            ):
                if metrics[v] != prev[a][prior]:
                    raise ValueError(f"Could not reproduce previous {a} {prior} scores")
        result[a] = dict(
            roofs=len(rows),
            **metrics,
            audit={
                k: sum(r["audit"][k] for r in rows)
                for k in ("previousMisses", "withCandidate", "withFullCandidate", "selected")
            },
            gained=sum(len(r["audit"]["gained"]) for r in rows),
            lost=sum(len(r["audit"]["lost"]) for r in rows),
        )
    atomic_json(OUT / "comparison.json", result)
    with (OUT / "per-roof.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "panel",
                "tile",
                "roof",
                "version",
                "type",
                "marked",
                "matched",
                "missed",
                "confirmed false",
                "unconfirmed",
                "full",
                "covered metres",
                "marked metres",
            ]
        )
        for r in all_rows:
            for v in VERSIONS:
                for k in ("valley", "ridge", "hip", "apex", "faces"):
                    s = r[v].get(k, {})
                    w.writerow(
                        [
                            r["panel"],
                            r["tile"],
                            r["id"],
                            v,
                            k,
                            *[
                                s.get(q)
                                for q in (
                                    "marked",
                                    "matched",
                                    "missed",
                                    "contradicted",
                                    "unconfirmed",
                                )
                            ],
                            len(s["whole"]) if "whole" in s else None,
                            s.get("coveredM"),
                            s.get("markedM"),
                        ]
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("draw", "seal", "score"))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    if args.stage == "draw":
        with ProcessPoolExecutor(args.workers, initializer=first.old.run.train.dev.init) as pool:
            list(pool.map(draw, tasks()))
    elif args.stage == "seal":
        seal()
    else:
        score(args.workers)
