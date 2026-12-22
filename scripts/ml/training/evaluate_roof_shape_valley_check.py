"""Freeze the valley check, then score it on archived drawings and a third independent area."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from shapely.geometry import Polygon

from .. import roof_shape_valley_check as model
from ..scene_training import atomic_json
from . import roof_shape_valley_roster as roster
from .prepare_parallel_folds import compressed, saved

trial = roster.previous
parent = trial.prior
data = trial.data
OUT, WORK = roster.OUT, roster.WORK
AERIAL, MEASURED = "v47.1 aerial", "v47.1 aerial and registered heights"


def baseline_new(tile):
    with roster.register():
        trial.baseline((roster.AREA, tile))


def draw(job):
    a, t = job
    archive = {r["id"]: r for r in saved(WORK / f"in-{a}-{t}.json.gz")}
    output = []
    with roster.register(), trial.roster.area(a) as key:
        tile = (
            None
            if a == "human"
            else (
                data.tile_surface(t)
                if a in trial.trial.roster.registry.SHEETS
                else trial.trial.roster.registry.previous.tile_surface(a, t)
            )
        )
        for uid, im, roof, g in trial.trial.frames.frames(key, t):
            r = archive[uid]
            if trial.trial.reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Unregistered roof input")
            h = data.surface(tile, uid, roof, g) if tile is not None else None
            if a == roster.AREA:
                r["chosen"] = {}
                for b, v, s in (
                    (parent.AERIAL, trial.AERIAL, None),
                    (parent.MEASURED, trial.MEASURED, h),
                ):
                    gr = model.previous.revise(im, roof, g, r[b], s)
                    r[v] = trial.trial.compact(gr)
                    r["chosen"][v] = gr["fittedShape"]
            r[AERIAL] = r[trial.AERIAL]
            r["chosen"][AERIAL] = r["chosen"][trial.AERIAL]
            r["valleyCheck"] = None
            if h is not None and r[trial.MEASURED] != r[parent.MEASURED]:
                old = r[parent.MEASURED]
                base = {**r[trial.MEASURED], "fittedShape": r["chosen"][trial.MEASURED]}
                new = model.revise(im, roof, g, old, base, h)
                r[MEASURED] = trial.trial.compact(new)
                r["chosen"][MEASURED] = new["fittedShape"]
                r["valleyCheck"] = new["shapeValleyCheck"]
            else:
                r[MEASURED] = r[trial.MEASURED]
                r["chosen"][MEASURED] = r["chosen"][trial.MEASURED]
            output.append(r)
    if len(output) != len(archive):
        raise ValueError("Lost building on shape check")
    compressed(WORK / f"draw-{a}-{t}.json.gz", dict(model=model.DIGEST(model.CARD), rows=output))


def signature():
    files = dict(
        model=model.CARD,
        weights=model.WEIGHTS,
        training=OUT / "training.json",
        parent=trial.OUT / "drawing-seal.json",
        eval=__file__,
        roster=roster.__file__,
        fit=Path(__file__).with_name("fit_roof_shape_valley_check.py"),
    )
    for name in (
        "source.json",
        "height-sources.json",
        "footprints.json.gz",
        "footprint-registration.json.gz",
    ):
        files[name] = OUT / name
    return {k: model.DIGEST(v) for k, v in files.items()}


def freeze():
    old = json.loads((trial.OUT / "drawing-seal.json").read_bytes())
    if old["drawings"] != model.DIGEST(trial.OUT / "drawings.json.gz"):
        raise ValueError("Changed v47 archive")
    groups = defaultdict(list)
    for r in saved(trial.OUT / "drawings.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    for t in roster.active_tiles():
        bundle = saved(trial.WORK / f"baseline-{roster.AREA}-{t}.json.gz")
        if bundle["checkpoint"] != model.DIGEST(model.previous.previous.CARD):
            raise ValueError("Wrong v46.1")
        groups[roster.AREA, t] = bundle["rows"]
    ids = [r["id"] for rows in groups.values() for r in rows]
    fit = json.loads((OUT / "training.json").read_bytes())
    if len(ids) != len(set(ids)) or set(ids).intersection(
        fit["trainingIds"] + fit["calibrationIds"]
    ):
        raise ValueError("Shape split overlap")
    for (a, t), rows in groups.items():
        compressed(WORK / f"in-{a}-{t}.json.gz", rows)
    with ProcessPoolExecutor(6, initializer=data.init) as pool:
        list(pool.map(draw, groups))
    records = []
    for a, t in groups:
        p = saved(WORK / f"draw-{a}-{t}.json.gz")
        if p["model"] != model.DIGEST(model.CARD):
            raise ValueError("Mixed model")
        records.extend(p["rows"])
    with TemporaryDirectory(dir=WORK) as tmp:
        path = Path(tmp) / "drawings.gz"
        compressed(path, records)
        seal = dict(
            **signature(),
            drawings=model.DIGEST(path),
            roofs=len(records),
            fresh=sum(r["panel"] == roster.AREA for r in records),
        )
        lock = OUT / "drawing-seal.json"
        if lock.exists() and seal != json.loads(lock.read_bytes()):
            raise ValueError("Immutable result was changed")
        path.replace(OUT / "drawings.json.gz")
        atomic_json(lock, seal)
    print("Sealed", len(records), seal["fresh"], flush=True)


def grade(job):
    a, t = job
    packet = {r["id"]: r for r in saved(WORK / f"sealed-{a}-{t}.json.gz")}
    old = {} if a == roster.AREA else {r["id"]: r for r in saved(WORK / f"scores-{a}-{t}.json.gz")}
    cfg = (
        roster.SHEET
        if a == roster.AREA
        else (
            trial.roster.SHEETS.get(a)
            or trial.trial.roster.PANELS.get(a)
            or (parent.confirm.SHEET if a == parent.confirm.AREA else None)
            or (trial.trial.v45.roster.SHEET if a == trial.trial.v45.roster.FRESH else None)
        )
    )
    signed = {r["id"]: r for r in saved(cfg.out / "footprints.json.gz")[t]} if cfg else {}
    original = trial.trial.reference.references
    out = []
    with roster.register(), trial.roster.area(a) as key:
        get = original if cfg else trial.trial.reference.references
        for uid, im, roof, g, ref, complete, grid in get(key, t):
            r = packet[uid]
            if cfg:
                q = signed[uid]
                exact = Polygon(q["ring"], q["holes"])
                if (
                    q["g"] != g
                    or not exact.equals(roof)
                    or exact.boundary.hausdorff_distance(roof.boundary) > 1e-8
                ):
                    raise ValueError("Survey and image outlines differ")
                roof = exact
            if trial.trial.reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Input registration changed")
            row = {
                **old.get(uid, {}),
                "id": uid,
                "panel": a,
                "tile": t,
                "complete": bool(complete),
                "group": trial.shape_group(ref),
                "chosen": r["chosen"],
                "valleyCheck": r["valleyCheck"],
            }
            for v in (*trial.VERSIONS, AERIAL, MEASURED):
                if v in row:
                    continue
                same = next((k for k in trial.VERSIONS if k in row and r[k] == r[v]), None)
                row[v] = (
                    row[same]
                    if same
                    else trial.trial.v45.score_graph(r[v], roof, g, ref, complete, grid)
                )
            out.append(row)
    if len(out) != len(packet):
        raise ValueError("Scoring roster changed")
    return out


def score():
    lock = json.loads((OUT / "drawing-seal.json").read_bytes())
    if any(lock[k] != v for k, v in signature().items()) or lock["drawings"] != model.DIGEST(
        OUT / "drawings.json.gz"
    ):
        raise ValueError("Unsealed valley model")
    for prefix, path in (
        ("scores", trial.OUT / "scores.json.gz"),
        ("sealed", OUT / "drawings.json.gz"),
    ):
        groups = defaultdict(list)
        for r in saved(path):
            groups[r["panel"], r["tile"]].append(r)
        for (a, t), rows in groups.items():
            compressed(WORK / f"{prefix}-{a}-{t}.json.gz", rows)
    with ProcessPoolExecutor(6, initializer=data.init) as pool:
        rows = [r for rs in pool.map(grade, groups) for r in rs]
    compressed(OUT / "scores.json.gz", rows)
    print("Scored", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("baseline", "draw", "score"))
    stage = p.parse_args().stage
    if stage == "baseline":
        with ProcessPoolExecutor(5, initializer=data.init) as pool:
            list(pool.map(baseline_new, roster.active_tiles()))
    elif stage == "draw":
        freeze()
    else:
        score()
