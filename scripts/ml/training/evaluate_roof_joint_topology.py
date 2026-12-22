"""Seal image-only drawings from three selection policies before consulting the survey."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely
from shapely.geometry import Polygon

from .. import roof_joint_topology as model
from ..scene_training import atomic_json
from . import roof_joint_roster as roster
from .prepare_parallel_folds import compressed, saved

OUT, WORK, prior = roster.OUT, roster.WORK, roster.prior
first = prior.before.first
BASE, FACE, NEW = prior.NEW, "v40 face score only", "v40 joint"
VERSIONS = (BASE, FACE, NEW)


def jobs():
    return prior.jobs() + [(roster.FRESH, t) for t in roster.TILES]


def geometry_checks(graph, g):
    shapes = [Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]]
    crests = np.asarray(
        [p for line in graph["lines"] if line["kind"] in ("ridge", "hip") for p in line["points"]]
    ).reshape(-1, 2)
    peaks = np.asarray([a["point"] for a in graph["apexes"]]).reshape(-1, 2)
    gap = np.linalg.norm(peaks[:, None] - crests, axis=2).min(1, initial=np.inf) * g
    return dict(
        overlapM2=round(
            max(0.0, sum(p.area for p in shapes) - shapely.union_all(shapes).area) * g**2, 5
        ),
        detachedApexes=int(np.sum(gap > 0.03)),
    )


def draw(job):
    area, tile = job
    extra = area == roster.FRESH
    if extra:
        archive = saved(WORK / f"new-parents-{tile}.json.gz")
        if archive["checkpoint"] != model.DIGEST(model.parent.parent.parent.CARD):
            raise ValueError("Previous model changed on new photographs")
        rows = archive["rows"]
    else:
        rows = saved(prior.WORK / f"sealed-{area}-{tile}.json.gz")
        # The v39.1 scorer shards contain the signed v39.1 drawing, not ground truth.
    by_id = {r["id"]: r for r in rows}
    card, weights = model.registered()
    records = []
    with roster.context(area) as key:
        for uid, im, roof, g in roster.frames.roster.frames(key, tile):
            row = by_id[uid]
            if first.old.run.batch.fingerprint(im, roof, g) != row["input"]:
                raise ValueError("Different image, roof outline or scale")
            field = model.plane.field_model.infer(im, roof, g)
            earlier = row["previous"] if extra else row[prior.before.OLD]
            base = (
                model.parent_drawing(im, roof, g, field, earlier, row["graph"])
                if extra
                else row[BASE]
            )
            opts = model.options(im, roof, g, field, base, earlier)
            rank = model.scores(opts, weights) if len(opts) > 1 else np.zeros((1, 5))
            indices = [0, model.choose(rank, card["faceOnly"]), model.choose(rank, card["policy"])]
            outcome = {
                v: first.old.compact(opts[i][1]) for v, i in zip(VERSIONS, indices, strict=True)
            }
            outcome[BASE] = first.old.compact(base)
            records.append(
                dict(
                    panel=area,
                    tile=tile,
                    id=uid,
                    input=row["input"],
                    g=g,
                    selected={v: opts[i][0] for v, i in zip(VERSIONS, indices, strict=True)},
                    geometry={v: geometry_checks(d, g) for v, d in outcome.items()},
                    **outcome,
                )
            )
    if set(by_id) != {r["id"] for r in records}:
        raise ValueError("Missing drawings on this tile")
    compressed(
        WORK / f"trial-{area}-{tile}.json.gz",
        dict(checkpoint=model.DIGEST(model.CARD), rows=records),
    )
    print("Drew", area, tile, len(records), flush=True)


def signature():
    return {
        k: model.DIGEST(p)
        for k, p in dict(
            model=model.CARD,
            training=OUT / "training.json",
            source=OUT / "source.json",
            footprints=OUT / "footprints.json.gz",
            prior=prior.OUT / "drawing-seal.json",
            evaluator=__file__,
            surveyScorer=first.__file__,
            faceScorer=first.first.__file__,
            lineLengthScorer=first.old.metric.__file__,
        ).items()
    }


def seal():
    model.registered()
    rows = []
    old = {r["id"]: r for r in saved(prior.OUT / "drawings.json.gz")}
    for area, t in jobs():
        batch = saved(WORK / f"trial-{area}-{t}.json.gz")
        if batch["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Predictions were made with different weights")
        for r in batch["rows"]:
            if area != roster.FRESH and (
                r["input"] != old[r["id"]]["input"] or r[BASE] != old[r["id"]][BASE]
            ):
                raise ValueError("Different historical comparator")
            rows.append(r)
    ids = {r["id"] for r in rows}
    extra = {r["id"] for tile in saved(OUT / "footprints.json.gz").values() for r in tile}
    fit = json.loads((OUT / "training.json").read_bytes())
    if (
        len(ids) != len(rows)
        or extra & set(old)
        or ids != set(old) | extra
        or ids.intersection(fit["trainingIds"] + fit["validationIds"])
    ):
        raise ValueError("Missing, repeated or development roof")
    compressed(OUT / "drawings.json.gz", rows)
    receipt = dict(
        **signature(), roofs=len(rows), predictions=model.DIGEST(OUT / "drawings.json.gz")
    )
    first_seal = OUT / "first-drawing-seal.json"
    if first_seal.exists():
        initial = json.loads(first_seal.read_bytes())
        if any(receipt[k] != initial[k] for k in ("model", "source", "footprints", "predictions")):
            raise ValueError("Replay differs from the predictions frozen before opening the survey")
    else:
        atomic_json(first_seal, receipt)
    atomic_json(OUT / "drawing-seal.json", receipt)
    print("Sealed", len(rows), "paired drawings", flush=True)


def verify():
    spec = json.loads((OUT / "drawing-seal.json").read_bytes())
    if spec != dict(
        **signature(), roofs=spec["roofs"], predictions=model.DIGEST(OUT / "drawings.json.gz")
    ):
        raise ValueError("The frozen drawings, model, scoring method or inputs changed")


def grade(job):
    area, t = job
    frozen = {r["id"]: r for r in saved(WORK / f"sealed-{area}-{t}.json.gz")}
    with roster.context(area) as key:
        scores = first.grade((key, t), frozen=frozen, versions=VERSIONS)
    for r in scores:
        r["panel"] = area
        for v in VERSIONS:
            r[v]["structure"].update(frozen[r["id"]]["geometry"][v])
    return scores


def score(workers):
    verify()
    drawings = saved(OUT / "drawings.json.gz")
    groups = {}
    for r in drawings:
        groups.setdefault((r["panel"], r["tile"]), []).append(r)
    for (a, t), rows in groups.items():
        compressed(WORK / f"sealed-{a}-{t}.json.gz", rows)
    with ProcessPoolExecutor(workers, initializer=first.old.run.train.dev.init) as pool:
        results = [r for chunk in pool.map(grade, jobs()) for r in chunk]
    old = {r["id"]: r for r in saved(prior.OUT / "scores.json.gz")}
    for r in results:
        if r["id"] in old and any(
            r[BASE][k] != old[r["id"]][BASE][k] for k in ("faces", "apex", "ridge", "hip", "valley")
        ):
            raise ValueError("The original scoring could not be reproduced")
    compressed(OUT / "scores.json.gz", results)
    panels = {a: [r for r in results if r["panel"] == a] for a, _ in jobs()}
    panels["previous surveyed"] = [r for r in results if r["panel"] not in ("human", roster.FRESH)]
    panels["all"] = results
    atomic_json(
        OUT / "comparison.json",
        {
            a: dict(roofs=len(rs), **{v: first.totals(rs, v) for v in VERSIONS})
            for a, rs in panels.items()
        },
    )
    print("Compared", len(results), "roofs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("draw", "seal", "score"))
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    if args.stage == "draw":
        with ProcessPoolExecutor(args.workers, initializer=first.old.run.train.dev.init) as pool:
            list(pool.map(draw, jobs()))
    elif args.stage == "seal":
        seal()
    else:
        score(args.workers)
