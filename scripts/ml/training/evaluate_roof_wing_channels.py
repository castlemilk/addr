"""Freeze v47 and new roof graphs on original pixels before opening fresh-line annotations."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from shapely.geometry import Polygon

from .. import roof_wing_layout_model as model
from ..scene_training import atomic_json
from . import roof_wing_channel_roster as roster
from .prepare_parallel_folds import compressed, saved

base = roster.base
prior = roster.prior
OUT, WORK = roster.OUT, roster.WORK
AERIAL, MEASURED = "v48 aerial", "v48 aerial and registered heights"
VERSIONS = ((base.AERIAL, AERIAL), (base.MEASURED, MEASURED))


def signature():
    paths = dict(
        card=model.CARD,
        training=OUT / "operating-points.json",
        optical=OUT / "pixel-training.json",
        fit=Path(__file__).with_name("calibrate_roof_wing_layouts.py"),
        eval=__file__,
        roster=roster.__file__,
        reference=base.trial.v45.__file__,
        previous=prior.OUT / "drawing-seal.json",
    )
    for a, s in roster.SHEETS.items():
        for f in (
            "source.json",
            "height-sources.json",
            "footprints.json.gz",
            "footprint-registration.json.gz",
        ):
            paths[a + "/" + f] = s.out / f
    return {k: model.DIGEST(v) for k, v in paths.items()}


def draw(job):
    a, t = job
    records = {r["id"]: r for r in saved(WORK / f"source-{a}-{t}.json.gz")}
    out = []
    with roster.registered(), base.roster.area(a) as key:
        grid = (
            None
            if a == "human"
            else (
                base.data.tile_surface(t)
                if a in base.trial.roster.registry.SHEETS
                else base.trial.roster.registry.previous.tile_surface(a, t)
            )
        )
        for uid, im, roof, g in base.trial.frames.frames(key, t):
            r = records[uid]
            if base.trial.reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Image, scale or footprint registration changed")
            h = base.data.surface(grid, uid, roof, g) if grid is not None else None
            row = {k: r[k] for k in ("id", "panel", "tile", "g", "input")}
            row["changes"] = {}
            for (old, new), src, early in zip(
                VERSIONS, (None, h), (base.prior.AERIAL, base.prior.MEASURED), strict=True
            ):
                if src is None and new == MEASURED:
                    row[old] = row[base.AERIAL]
                    row[new] = row[AERIAL]
                    row["changes"][new] = row["changes"][AERIAL]
                    continue
                graph = (
                    base.trial.compact(model.parent_shape.revise(im, roof, g, r[early], src))
                    if a in roster.SHEETS
                    else r[old]
                )
                row[old] = graph
                prediction = model.revise(im, roof, g, graph, src)
                row[new] = base.trial.compact(prediction)
                row["changes"][new] = prediction["wingChannels"]
            out.append(row)
    if len(out) != len(records):
        raise ValueError("Missing registered roof")
    compressed(WORK / f"pred-{a}-{t}.json.gz", dict(checkpoint=model.DIGEST(model.CARD), rows=out))


def freeze():
    model.registered()
    groups = defaultdict(list)
    if (
        model.DIGEST(prior.OUT / "drawings.json.gz")
        != json.loads((prior.OUT / "drawing-seal.json").read_bytes())["drawings"]
    ):
        raise ValueError("v47 archive changed")
    for r in saved(prior.OUT / "drawings.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    for a, cfg in roster.SHEETS.items():
        for t in roster.tiles(cfg):
            batch = saved(base.WORK / f"baseline-{a}-{t}.json.gz")
            if batch["checkpoint"] != model.DIGEST(model.parent_shape.previous.CARD):
                raise ValueError("Wrong v46.1 inputs for v47")
            groups[a, t] = batch["rows"]
    ids = [r["id"] for grp in groups.values() for r in grp]
    fit = json.loads((OUT / "training.json").read_bytes())
    if len(set(ids)) != len(ids) or set(ids).intersection(
        fit["trainingIds"] + fit["calibrationIds"]
    ):
        raise ValueError("Building leakage")
    for (a, t), rs in groups.items():
        compressed(WORK / f"source-{a}-{t}.json.gz", rs)
    with ProcessPoolExecutor(6, initializer=base.data.init) as pool:
        list(pool.map(draw, groups))
    records = []
    for a, t in groups:
        batch = saved(WORK / f"pred-{a}-{t}.json.gz")
        if batch["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Mixed evaluated weights")
        records.extend(batch["rows"])
    with TemporaryDirectory(dir=WORK) as tmp:
        p = Path(tmp) / "graphs.gz"
        compressed(p, records)
        lock = dict(
            **signature(),
            drawings=model.DIGEST(p),
            roofs=len(records),
            fresh=sum(r["panel"] in roster.SHEETS for r in records),
        )
        file = OUT / "drawing-seal.json"
        if file.exists() and lock != json.loads(file.read_bytes()):
            raise ValueError("Published drawings differ")
        p.replace(OUT / "drawings.json.gz")
        atomic_json(file, lock)
    print("Sealed", lock["roofs"], lock["fresh"], flush=True)


def grade(job):
    a, t = job
    records = {r["id"]: r for r in saved(WORK / f"sealed-{a}-{t}.json.gz")}
    earlier = (
        {}
        if a in roster.SHEETS
        else {r["id"]: r for r in saved(WORK / f"old-scores-{a}-{t}.json.gz")}
    )
    cfg = (
        roster.SHEETS.get(a)
        or (prior.SHEET if a == prior.AREA else None)
        or base.roster.SHEETS.get(a)
        or base.trial.roster.PANELS.get(a)
        or (base.prior.confirm.SHEET if a == base.prior.confirm.AREA else None)
        or (base.trial.v45.roster.SHEET if a == base.trial.v45.roster.FRESH else None)
    )
    reserved = {r["id"]: r for r in saved(cfg.out / "footprints.json.gz")[t]} if cfg else {}
    reader = base.trial.reference.references
    out = []
    with roster.registered(), base.roster.area(a) as key:
        read = reader if cfg else base.trial.reference.references
        for uid, im, roof, g, ref, complete, grid in read(key, t):
            r = records[uid]
            if cfg:
                q = reserved[uid]
                p = Polygon(q["ring"], q["holes"])
                if (
                    q["g"] != g
                    or not p.equals(roof)
                    or p.boundary.hausdorff_distance(roof.boundary) > 1e-8
                ):
                    raise ValueError("Survey coordinates differ")
                roof = p
            if base.trial.reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Roof registration differs")
            row = dict(
                id=uid,
                panel=a,
                tile=t,
                complete=bool(complete),
                group=base.shape_group(ref),
                changes=r["changes"],
            )
            for old, new in VERSIONS:
                row[old] = (
                    earlier[uid][old]
                    if uid in earlier and a != "human"
                    else base.trial.v45.score_graph(r[old], roof, g, ref, complete, grid)
                )
                if r[new] == r[old]:
                    row[new] = row[old]
                elif new == MEASURED and r[new] == r[AERIAL]:
                    row[new] = row[AERIAL]
                else:
                    row[new] = base.trial.v45.score_graph(r[new], roof, g, ref, complete, grid)
            out.append(row)
    if len(out) != len(records):
        raise ValueError("Score roster changed")
    return out


def score():
    stamp = json.loads((OUT / "drawing-seal.json").read_bytes())
    if stamp["drawings"] != model.DIGEST(OUT / "drawings.json.gz") or any(
        stamp[k] != v for k, v in signature().items()
    ):
        raise ValueError("Unsealed evaluation")
    for path, prefix in (
        (prior.OUT / "scores.json.gz", "old-scores"),
        (OUT / "drawings.json.gz", "sealed"),
    ):
        groups = defaultdict(list)
        for r in saved(path):
            groups[r["panel"], r["tile"]].append(r)
        for (a, t), rows in groups.items():
            compressed(WORK / f"{prefix}-{a}-{t}.json.gz", rows)
    with ProcessPoolExecutor(6, initializer=base.data.init) as pool:
        scored = [r for rs in pool.map(grade, groups) for r in rs]
    compressed(OUT / "scores.json.gz", scored)
    print("Scored", len(scored), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("draw", "score"))
    if p.parse_args().stage == "draw":
        freeze()
    else:
        score()
