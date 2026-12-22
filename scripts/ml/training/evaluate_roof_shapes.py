"""Generate roof drawings from registered inputs and reserve survey linework for scoring."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from shapely.geometry import Polygon

from .. import roof_shape_model as model
from ..scene_training import atomic_json
from . import roof_shape_roster as roster
from .prepare_parallel_folds import compressed, saved

prior = roster.prior
trial = prior.trial
data = trial.roster.registry.previous.earlier
WORK, OUT = roster.WORK, roster.OUT


def fresh_jobs():
    return [(a, t) for a, cfg in roster.SHEETS.items() for t in cfg.tiles]


def baseline(job):
    a, t = job
    stamp = prior.model.DIGEST(prior.model.CARD)
    dst = WORK / f"baseline-{a}-{t}.json.gz"
    if dst.exists() and saved(dst)["checkpoint"] == stamp:
        return
    rows = []
    with roster.area(a) as key:
        tile = data.tile_surface(t)
        for uid, image, roof, g in trial.frames.frames(key, t):
            h = data.surface(tile, uid, roof, g)
            graphs = [trial.compact(prior.model.predict(image, roof, g, src)) for src in (None, h)]
            rows.append(
                dict(
                    id=uid,
                    g=g,
                    panel=a,
                    tile=t,
                    input=trial.reference.old.run.batch.fingerprint(image, roof, g),
                    **dict(zip((prior.AERIAL, prior.MEASURED), graphs, strict=True)),
                )
            )
    expected = {r["id"] for r in saved(roster.SHEETS[a].out / "footprints.json.gz")[t]}
    if {r["id"] for r in rows} != expected:
        raise ValueError("Baseline lost a reserved roof")
    compressed(dst, dict(checkpoint=stamp, rows=rows))
    print(a, t, len(rows), flush=True)


AERIAL, MEASURED = "v47 aerial", "v47 aerial and registered heights"
VERSIONS = (prior.AERIAL, AERIAL, prior.MEASURED, MEASURED)


def source_table():
    old_seal = json.loads((prior.OUT / "first-drawing-seal.json").read_bytes())
    if old_seal["drawings"] != model.DIGEST(prior.OUT / "drawings.json.gz"):
        raise ValueError("Published v46.1 drawings changed")
    jobs = defaultdict(list)
    for r in saved(prior.OUT / "drawings.json.gz"):
        jobs[r["panel"], r["tile"]].append(
            {k: r[k] for k in ("id", "g", "panel", "tile", "input", prior.AERIAL, prior.MEASURED)}
        )
    for a, t in fresh_jobs():
        p = saved(WORK / f"baseline-{a}-{t}.json.gz")
        if p["checkpoint"] != model.DIGEST(model.previous.CARD):
            raise ValueError("Different v46.1 weights in new baseline")
        jobs[a, t] = p["rows"]
    ids = [r["id"] for rows in jobs.values() for r in rows]
    tr = json.loads((OUT / "training.json").read_bytes())
    if len(set(ids)) != len(ids) or set(ids).intersection(tr["trainingIds"] + tr["calibrationIds"]):
        raise ValueError("Overlapping training or test buildings")
    for (a, t), rows in jobs.items():
        compressed(WORK / f"input-{a}-{t}.json.gz", rows)
    return list(jobs)


def draw(job):
    a, t = job
    rows = {r["id"]: r for r in saved(WORK / f"input-{a}-{t}.json.gz")}
    output = []
    with roster.area(a) as key:
        if a == "human":
            grid = None
        elif a in trial.roster.registry.SHEETS:
            grid = data.tile_surface(t)
        else:
            grid = trial.roster.registry.previous.tile_surface(a, t)
        for uid, im, roof, g in trial.frames.frames(key, t):
            r = rows[uid]
            if r["input"] != trial.reference.old.run.batch.fingerprint(im, roof, g):
                raise ValueError("Prediction differs from registered inputs")
            h = data.surface(grid, uid, roof, g) if grid is not None else None
            r["chosen"] = {}
            for before, after, src in ((prior.AERIAL, AERIAL, None), (prior.MEASURED, MEASURED, h)):
                if src is None and after == MEASURED:
                    r[after], r["chosen"][after] = r[AERIAL], r["chosen"][AERIAL]
                    continue
                graph = model.revise(im, roof, g, r[before], src)
                r[after] = trial.compact(graph)
                r["chosen"][after] = graph["fittedShape"]
            output.append(r)
    if len(rows) != len(output):
        raise ValueError("Lost roof during shape inference")
    compressed(
        WORK / f"draw-{a}-{t}.json.gz", dict(checkpoint=model.DIGEST(model.CARD), rows=output)
    )


def signature():
    paths = dict(
        checkpoint=model.CARD,
        weights=model.WEIGHTS,
        previous=prior.OUT / "first-drawing-seal.json",
        training=OUT / "training.json",
        evaluator=__file__,
        roster=roster.__file__,
        metric=trial.v45.__file__,
    )
    for a, cfg in roster.SHEETS.items():
        for name in (
            "source.json",
            "footprints.json.gz",
            "footprint-registration.json.gz",
            "height-sources.json",
        ):
            paths[a + "/" + name] = cfg.out / name
    return {k: model.DIGEST(p) for k, p in paths.items()}


def freeze():
    jobs = source_table()
    with ProcessPoolExecutor(6, initializer=data.init) as pool:
        list(pool.map(draw, jobs))
    rows = []
    for a, t in jobs:
        packet = saved(WORK / f"draw-{a}-{t}.json.gz")
        if packet["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Mixed model versions")
        rows += packet["rows"]
    with TemporaryDirectory(dir=WORK) as scratch:
        path = Path(scratch) / "drawings.gz"
        compressed(path, rows)
        seal = dict(
            **signature(),
            drawings=model.DIGEST(path),
            roofs=len(rows),
            fresh=sum(r["panel"] in roster.SHEETS for r in rows),
        )
        lock = OUT / "drawing-seal.json"
        if lock.exists() and json.loads(lock.read_bytes()) != seal:
            raise ValueError("Published drawings are immutable")
        path.replace(OUT / "drawings.json.gz")
        atomic_json(lock, seal)
    print(
        "Frozen",
        len(rows),
        "drawings on",
        seal["fresh"],
        "fresh and",
        len(rows) - seal["fresh"],
        "previous roofs",
        flush=True,
    )


def shape_group(ref):
    ridges, hips, valleys = (len(ref[k]) for k in ("ridge", "hip", "valley"))
    if valleys:
        return "One or two valleys" if valleys <= 2 else "Three or more valleys"
    if hips:
        return "Hips and a ridge" if ridges else "Hips without a ridge"
    if ridges:
        return "One ridge only" if ridges == 1 else "Multiple ridges only"
    return "No marked folds"


def grade(job):
    a, t = job
    packet = {r["id"]: r for r in saved(WORK / f"sealed-{a}-{t}.json.gz")}
    fresh = a in roster.SHEETS
    archived = {} if fresh else {r["id"]: r for r in saved(WORK / f"scores-{a}-{t}.json.gz")}
    cfg = (
        roster.SHEETS.get(a)
        or trial.roster.PANELS.get(a)
        or (prior.confirm.SHEET if a == prior.confirm.AREA else None)
        or (trial.v45.roster.SHEET if a == trial.v45.roster.FRESH else None)
    )
    registered = {r["id"]: r for r in saved(cfg.out / "footprints.json.gz")[t]} if cfg else {}
    reader = trial.reference.references
    out = []
    with roster.area(a) as key:
        survey = reader if cfg else trial.reference.references
        for uid, im, roof, g, ref, complete, grid in survey(key, t):
            r = packet[uid]
            if cfg:
                spec = registered[uid]
                exact = Polygon(spec["ring"], spec["holes"])
                if (
                    spec["g"] != g
                    or not exact.equals(roof)
                    or exact.boundary.hausdorff_distance(roof.boundary) > 1e-8
                ):
                    raise ValueError("Survey and registered footprint differ")
                roof = exact
            if trial.reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Score source registration changed")
            row = dict(
                id=uid,
                panel=a,
                tile=t,
                group=shape_group(ref),
                complete=bool(complete),
                chosen=r["chosen"],
            )
            for before, after in zip(VERSIONS[::2], VERSIONS[1::2], strict=True):
                row[before] = (
                    archived[uid][before]
                    if uid in archived
                    else trial.v45.score_graph(r[before], roof, g, ref, complete, grid)
                )
                row[after] = (
                    row[before]
                    if r[before] == r[after]
                    else trial.v45.score_graph(r[after], roof, g, ref, complete, grid)
                )
            out.append(row)
    if len(out) != len(packet):
        raise ValueError("Grading roster differs from sealed predictions")
    return out


def score():
    lock = json.loads((OUT / "drawing-seal.json").read_bytes())
    if any(lock[k] != v for k, v in signature().items()) or lock["drawings"] != model.DIGEST(
        OUT / "drawings.json.gz"
    ):
        raise ValueError("Model and predictions must be frozen before evaluation")
    for prefix, path in (
        ("scores", prior.OUT / "scores.json.gz"),
        ("sealed", OUT / "drawings.json.gz"),
    ):
        jobs = defaultdict(list)
        for r in saved(path):
            jobs[r["panel"], r["tile"]].append(r)
        for (a, t), group in jobs.items():
            compressed(WORK / f"{prefix}-{a}-{t}.json.gz", group)
    with ProcessPoolExecutor(6, initializer=data.init) as pool:
        rows = [r for group in pool.map(grade, jobs) for r in group]
    compressed(OUT / "scores.json.gz", rows)
    print("Scored", len(rows), "roofs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("baseline", "draw", "score"))
    stage = p.parse_args().stage
    if stage == "baseline":
        with ProcessPoolExecutor(5, initializer=data.init) as pool:
            list(pool.map(baseline, fresh_jobs()))
    elif stage == "draw":
        freeze()
    else:
        score()
