"""Freeze and confirm the aerial-only change on a third independent, label-blind roof sheet."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from shapely.geometry import Polygon

from .. import roof_fold_release as model
from ..scene_training import atomic_json
from . import fit_roof_fold_release as fit
from . import roof_fold_confirmation as confirm
from .prepare_parallel_folds import compressed, saved

trial = confirm.experiment
OUT = fit.OUT
WORK = trial.WORK / "aerial-release"
AERIAL = "v46.1 aerial"
MEASURED = "v46.1 aerial and registered heights"
VERSIONS = (trial.VERSIONS[0], AERIAL, trial.VERSIONS[2], MEASURED)


def signature():
    paths = dict(
        model=model.CARD,
        weights=model.previous.PAIR_WEIGHTS,
        previous=trial.OUT / "first-drawing-seal.json",
        previousDrawings=trial.OUT / "drawings.json.gz",
        training=OUT / "calibration.json",
        fit=fit.__file__,
        score=__file__,
        sourceCode=confirm.__file__,
    )
    for name in (
        "source.json",
        "footprints.json.gz",
        "footprint-registration.json.gz",
        "height-sources.json",
    ):
        paths[name] = confirm.OUT / name
    return {k: model.DIGEST(p) for k, p in paths.items()}


def draw(job):
    area, t = job
    records = saved(WORK / f"inputs-{area}-{t}.json.gz")
    by = {r["id"]: r for r in records}
    out = []
    with confirm.sheet(), trial.roster.area(area) as key:
        for uid, im, roof, g in trial.frames.frames(key, t):
            r = by[uid]
            if trial.reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Bad aerial registration")
            base = r[trial.VERSIONS[1]]
            new = model.refine(im, roof, g, base)
            layer = trial.compact(new)
            n = new["aerialDuplicatesRemoved"]
            out.append(
                {
                    **r,
                    AERIAL: layer,
                    MEASURED: layer if area == "human" else r[trial.VERSIONS[3]],
                    "decisions": {
                        **r["decisions"],
                        AERIAL: {**r["decisions"][trial.VERSIONS[1]], "duplicatePairs": n},
                        MEASURED: {
                            **r["decisions"][trial.VERSIONS[3]],
                            "duplicatePairs": n if area == "human" else 0,
                        },
                    },
                }
            )
    if len(out) != len(by):
        raise ValueError("Lost source roof")
    compressed(
        WORK / f"draw-{area}-{t}.json.gz", dict(checkpoint=model.DIGEST(model.CARD), rows=out)
    )


def freeze():
    WORK.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    proof = json.loads((trial.OUT / "first-drawing-seal.json").read_bytes())
    if model.DIGEST(trial.OUT / "drawings.json.gz") != proof["drawings"]:
        raise ValueError("v46 archive changed")
    for r in saved(trial.OUT / "drawings.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    for t in confirm.SHEET.tiles:
        packet = saved(confirm.WORK / f"prediction-{confirm.AREA}-{t}.json.gz")
        if packet["checkpoint"] != model.DIGEST(model.previous.CARD):
            raise ValueError("Third-sheet predecessor changed")
        groups[confirm.AREA, t] = packet["rows"]
    for (a, t), rs in groups.items():
        compressed(WORK / f"inputs-{a}-{t}.json.gz", rs)
    with ProcessPoolExecutor(5, initializer=trial.roster.registry.previous.earlier.init) as pool:
        list(pool.map(draw, groups))
    rows = []
    for a, t in groups:
        packet = saved(WORK / f"draw-{a}-{t}.json.gz")
        if packet["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Mixed weights")
        rows.extend(packet["rows"])
    ids = {r["id"] for r in rows}
    new = {r["id"] for r in rows if r["panel"] == confirm.AREA}
    training = json.loads((trial.OUT / "training.json").read_bytes())
    inherited = json.loads((trial.v45.old.laser.OUT / "fit.json").read_bytes())["ids"]
    if (
        len(ids) != len(rows)
        or ids.intersection(training["trainingIds"] + training["calibrationIds"] + inherited)
        or new != {r["id"] for rs in saved(confirm.OUT / "footprints.json.gz").values() for r in rs}
    ):
        raise ValueError("Fresh split overlaps")
    with TemporaryDirectory(dir=WORK) as temp:
        path = Path(temp) / "draw.gz"
        compressed(path, rows)
        lock = OUT / "first-drawing-seal.json"
        seal = dict(
            **signature(), drawings=model.DIGEST(path), roofs=len(rows), independent=len(new)
        )
        if lock.exists() and json.loads(lock.read_bytes()) != seal:
            raise ValueError("Published drawings are immutable")
        path.replace(OUT / "drawings.json.gz")
        atomic_json(lock, seal)
    print("Sealed", len(rows), "roofs including", len(new), "new", flush=True)


def grade(job):
    a, t = job
    records = saved(WORK / f"draw-{a}-{t}.json.gz")["rows"]
    by = {r["id"]: r for r in records}
    if a != confirm.AREA:
        old = {r["id"]: r for r in saved(WORK / f"earlier-{a}-{t}.json.gz")}
    else:
        old = {}
    cfg = (
        confirm.SHEET
        if a == confirm.AREA
        else trial.roster.PANELS.get(a)
        or (trial.v45.roster.SHEET if a == trial.v45.roster.FRESH else None)
    )
    registered = {r["id"]: r for r in saved(cfg.out / "footprints.json.gz")[t]} if cfg else {}
    original = trial.reference.references
    rows = []
    with confirm.sheet(), trial.roster.area(a) as key:
        reader = original if cfg else trial.reference.references
        for uid, im, roof, g, ref, complete, grid in reader(key, t):
            r = by[uid]
            if cfg:
                spec = registered[uid]
                outline = Polygon(spec["ring"], spec["holes"])
                if (
                    g != spec["g"]
                    or not outline.equals(roof)
                    or outline.boundary.hausdorff_distance(roof.boundary) > 1e-8
                ):
                    raise ValueError("Wrong reference perimeter")
                roof = outline
            if trial.reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Wrong reference scene")
            result = dict(
                id=uid, panel=a, tile=t, complete=bool(complete), decisions=r["decisions"]
            )
            for v in trial.VERSIONS:
                if uid in old:
                    result[v] = old[uid][v]
                else:
                    same = next(
                        (other for other in trial.VERSIONS if other in result and r[other] == r[v]),
                        None,
                    )
                    result[v] = (
                        result[same]
                        if same
                        else trial.v45.score_graph(r[v], roof, g, ref, complete, grid)
                    )
            result[AERIAL] = (
                result[trial.VERSIONS[1]]
                if r[AERIAL] == r[trial.VERSIONS[1]]
                else trial.v45.score_graph(r[AERIAL], roof, g, ref, complete, grid)
            )
            result[MEASURED] = result[AERIAL] if a == "human" else result[trial.VERSIONS[3]]
            rows.append(result)
    if len(rows) != len(by):
        raise ValueError("Missing reference roof")
    return rows


def score():
    lock = json.loads((OUT / "first-drawing-seal.json").read_bytes())
    if (
        any(lock[k] != v for k, v in signature().items())
        or model.DIGEST(OUT / "drawings.json.gz") != lock["drawings"]
    ):
        raise ValueError("Unfrozen model")
    groups = defaultdict(list)
    for r in saved(trial.OUT / "scores.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    for (a, t), rs in groups.items():
        compressed(WORK / f"earlier-{a}-{t}.json.gz", rs)
    by = defaultdict(list)
    for r in saved(OUT / "drawings.json.gz"):
        by[r["panel"], r["tile"]].append(r)
    for (a, t), rs in by.items():
        compressed(WORK / f"draw-{a}-{t}.json.gz", dict(rows=rs))
    with ProcessPoolExecutor(5, initializer=trial.roster.registry.previous.earlier.init) as pool:
        rows = [r for rs in pool.map(grade, by) for r in rs]
    compressed(OUT / "scores.json.gz", rows)
    print("Scored", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("draw", "score"))
    if p.parse_args().stage == "draw":
        freeze()
    else:
        score()
