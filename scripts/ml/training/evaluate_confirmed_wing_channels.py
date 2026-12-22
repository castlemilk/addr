"""Freeze and verify the second valley check on a third geographically separate survey sheet."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from shapely.geometry import Polygon

from .. import roof_confirmed_wing_channels as model
from ..scene_training import atomic_json
from . import confirmed_wing_roster as roster
from .prepare_parallel_folds import compressed, saved

first = roster.first
base = first.base
OUT, WORK = roster.OUT, roster.WORK
AERIAL, MEASURED = "v48.1 aerial", "v48.1 aerial and registered heights"
VERSIONS = ((base.AERIAL, first.AERIAL, AERIAL), (base.MEASURED, first.MEASURED, MEASURED))


def signature():
    inputs = dict(
        model=model.CARD,
        prior=first.OUT / "drawing-seal.json",
        calibration=OUT / "calibration.json",
        fit=Path(__file__).with_name("fit_confirmed_wing_channels.py"),
        source=roster.__file__,
        eval=__file__,
        metric=base.trial.v45.__file__,
    )
    for name in (
        "footprints.json.gz",
        "footprint-registration.json.gz",
        "source.json",
        "height-sources.json",
    ):
        inputs[name] = OUT / name
    return {k: model.DIGEST(v) for k, v in inputs.items()}


def draw(job):
    a, t = job
    stored = saved(WORK / f"in-{a}-{t}.json.gz")
    rs = {r["id"]: r for r in stored}
    out = []
    with roster.registered(), base.roster.area(a) as key:
        tile = (
            None
            if a == "human"
            else (
                base.data.tile_surface(t)
                if a in base.trial.roster.registry.SHEETS
                else base.trial.roster.registry.previous.tile_surface(a, t)
            )
        )
        for uid, im, roof, g in base.trial.frames.frames(key, t):
            r = rs[uid]
            if base.trial.reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Unregistered confirmation photograph")
            height = base.data.surface(tile, uid, roof, g) if tile is not None else None
            if a == roster.AREA:
                r["changes"] = {}
            r["channelReview"] = {}
            for (old, trial, new), parent, source in zip(
                VERSIONS, (base.prior.AERIAL, base.prior.MEASURED), (None, height), strict=True
            ):
                if source is None and new == MEASURED:
                    r[old], r[trial], r[new] = r[base.AERIAL], r[first.AERIAL], r[AERIAL]
                    r["changes"][trial] = r["changes"][first.AERIAL]
                    r["changes"][new] = r["changes"][AERIAL]
                    r["channelReview"][new] = r["channelReview"][AERIAL]
                    continue
                if a == roster.AREA:
                    r[old] = base.trial.compact(
                        model.previous.parent_shape.revise(im, roof, g, r[parent], source)
                    )
                    gr = model.previous.revise(im, roof, g, r[old], source)
                    r[trial] = base.trial.compact(gr)
                    r["changes"][trial] = gr["wingChannels"]
                if r["changes"][trial]:
                    before = {**r[trial], "wingChannels": r["changes"][trial]}
                    after = model.revise(im, roof, g, r[old], before, source)
                    r[new] = base.trial.compact(after)
                    r["changes"][new] = after["wingChannels"]
                    r["channelReview"][new] = after["wingChannelReview"]
                else:
                    r[new] = r[trial]
                    r["changes"][new] = []
                    r["channelReview"][new] = []
            out.append(r)
    if len(out) != len(stored):
        raise ValueError("Changed confirmation roster")
    compressed(WORK / f"draw-{a}-{t}.json.gz", dict(hash=model.DIGEST(model.CARD), rows=out))


def freeze():
    model.registered()
    groups = defaultdict(list)
    sealed = json.loads((first.OUT / "drawing-seal.json").read_bytes())
    if sealed["drawings"] != model.DIGEST(first.OUT / "drawings.json.gz"):
        raise ValueError("v48 archive differs")
    for r in saved(first.OUT / "drawings.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    for t in first.roster.tiles(roster.SHEET):
        packet = saved(base.WORK / f"baseline-{roster.AREA}-{t}.json.gz")
        if packet["checkpoint"] != model.DIGEST(base.prior.model.CARD):
            raise ValueError("Wrong baseline")
        groups[roster.AREA, t] = packet["rows"]
    fit = json.loads((first.OUT / "training.json").read_bytes())
    ids = [r["id"] for rs in groups.values() for r in rs]
    if len(ids) != len(set(ids)) or set(ids).intersection(
        fit["trainingIds"] + fit["calibrationIds"]
    ):
        raise ValueError("Leaked building")
    for (a, t), rs in groups.items():
        compressed(WORK / f"in-{a}-{t}.json.gz", rs)
    with ProcessPoolExecutor(6, initializer=base.data.init) as pool:
        list(pool.map(draw, groups))
    records = []
    for a, t in groups:
        part = saved(WORK / f"draw-{a}-{t}.json.gz")
        if part["hash"] != model.DIGEST(model.CARD):
            raise ValueError("Mixed trial")
        records.extend(part["rows"])
    with TemporaryDirectory(dir=WORK) as tmp:
        p = Path(tmp) / "all.gz"
        compressed(p, records)
        mark = dict(
            **signature(),
            drawings=model.DIGEST(p),
            roofs=len(records),
            fresh=sum(r["panel"] == roster.AREA for r in records),
        )
        lock = OUT / "drawing-seal.json"
        if lock.exists() and json.loads(lock.read_bytes()) != mark:
            raise ValueError("Published confirmation is immutable")
        p.replace(OUT / "drawings.json.gz")
        atomic_json(lock, mark)
    print("Sealed", len(records), mark["fresh"], flush=True)


def grade(job):
    a, t = job
    by = {r["id"]: r for r in saved(WORK / f"sealed-{a}-{t}.json.gz")}
    old = {} if a == roster.AREA else {r["id"]: r for r in saved(WORK / f"prior-{a}-{t}.json.gz")}
    cfg = (
        roster.SHEET
        if a == roster.AREA
        else first.roster.SHEETS.get(a)
        or (first.prior.SHEET if a == first.prior.AREA else None)
        or base.roster.SHEETS.get(a)
        or base.trial.roster.PANELS.get(a)
        or (base.prior.confirm.SHEET if a == base.prior.confirm.AREA else None)
        or (base.trial.v45.roster.SHEET if a == base.trial.v45.roster.FRESH else None)
    )
    signed = {r["id"]: r for r in saved(cfg.out / "footprints.json.gz")[t]} if cfg else {}
    original = base.trial.reference.references
    out = []
    with roster.registered(), base.roster.area(a) as key:
        read = original if cfg else base.trial.reference.references
        for uid, im, roof, g, ref, complete, grid in read(key, t):
            r = by[uid]
            if cfg:
                q = signed[uid]
                exact = Polygon(q["ring"], q["holes"])
                if (
                    q["g"] != g
                    or not exact.equals(roof)
                    or exact.boundary.hausdorff_distance(roof.boundary) > 1e-8
                ):
                    raise ValueError("Unregistered survey")
                roof = exact
            if base.trial.reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Unregistered photo")
            row = {
                **old.get(uid, {}),
                "id": uid,
                "tile": t,
                "panel": a,
                "group": base.shape_group(ref),
                "changes": r["changes"],
                "complete": bool(complete),
                "review": {v: len(q) for v, q in r["channelReview"].items()},
            }
            versions = [v for group in VERSIONS for v in group]
            for v in versions:
                if v in row and a != "human":
                    continue
                same = next((k for k in versions if k != v and k in row and r[k] == r[v]), None)
                row[v] = (
                    row[same]
                    if same
                    else base.trial.v45.score_graph(r[v], roof, g, ref, complete, grid)
                )
            out.append(row)
    if len(out) != len(by):
        raise ValueError("Incomplete scoring")
    return out


def score():
    lock = json.loads((OUT / "drawing-seal.json").read_bytes())
    if lock["drawings"] != model.DIGEST(OUT / "drawings.json.gz") or any(
        lock[k] != v for k, v in signature().items()
    ):
        raise ValueError("Unsealed predictions")
    for prefix, path in (
        ("prior", first.OUT / "scores.json.gz"),
        ("sealed", OUT / "drawings.json.gz"),
    ):
        groups = defaultdict(list)
        for r in saved(path):
            groups[r["panel"], r["tile"]].append(r)
        for (a, t), rs in groups.items():
            compressed(WORK / f"{prefix}-{a}-{t}.json.gz", rs)
    with ProcessPoolExecutor(6, initializer=base.data.init) as pool:
        result = [r for rs in pool.map(grade, groups) for r in rs]
    compressed(OUT / "scores.json.gz", result)
    print("Scored", len(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("draw", "score"))
    if p.parse_args().stage == "draw":
        freeze()
    else:
        score()
