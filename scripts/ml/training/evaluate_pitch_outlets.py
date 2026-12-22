"""Blind second confirmation, including the complete earlier comparison as a regression panel."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .. import pitch_outlet_model as model
from ..scene_training import atomic_json
from . import evaluate_connected_pitches as old
from . import fit_pitch_outlets as fit
from . import pitch_outlet_roster as geo
from .prepare_parallel_folds import compressed, saved

OUT, WORK = geo.OUT, geo.WORK
BEFORE, V50, AFTER, STUDY = old.BEFORE, old.AFTER, "v50.1", "v50.1 pitched study"
VERSIONS = (BEFORE, V50, AFTER, STUDY)


def receipt():
    paths = dict(
        engine=model.CARD,
        parent=old.model.CARD,
        previous=old.OUT / "drawing-seal.json",
        training=OUT / "training.json",
        fit=fit.__file__,
        evaluation=__file__,
        reserve=geo.__file__,
        judge=old.judge.__file__,
        comparison=old.__file__,
        source=OUT / "source.json",
        footprints=OUT / "footprints.json.gz",
        registration=OUT / "footprint-registration.json.gz",
    )
    return {k: model.DIGEST(p) for k, p in paths.items()}


def baseline(tile):
    with (
        geo.area(geo.KEY),
        patch.multiple(old, WORK=WORK),
        patch.object(old.roster, "KEY", geo.KEY),
    ):
        # Preserve both the first and second sheet when registering the raw inputs.
        with patch.object(old.roster, "SHEET", geo.SHEET):
            old.baselines(tile)


def draw(job):
    p, t = job
    src = {r["id"]: r for r in saved(WORK / f"inputs-{p}-{t}.gz")}
    out = []
    card = model.registered()
    parent = model.parent.registered()
    with geo.area(p), old.roster.area(p) as k:
        for uid, im, roof, g in old.prior.original.base.trial.frames.frames(k, t):
            r = src[uid]
            if old.fingerprint(im, roof, g) != r["input"] or r["g"] != g:
                raise ValueError("Mismatched original aerial")
            before = r[BEFORE]
            options = model.parent.options(im, roof, g, before)
            trial = model.parent.decision(im, roof, g, before, options, parent)
            if V50 in r and old.compact(trial) != r[V50]:
                raise ValueError("v50 cannot reproduce its frozen output")
            auto, study = model.decisions(im, roof, g, before, options, trial, card)
            out.append(
                {
                    **r,
                    V50: old.compact(trial),
                    AFTER: old.compact(auto),
                    STUDY: old.compact(study),
                    "actions": auto["aerialValleyChanges"],
                    "studyActions": study["aerialValleyChanges"],
                }
            )
    if set(src) != {r["id"] for r in out}:
        raise ValueError("Partial tile")
    print(p, t, len(out), sum(bool(r["actions"]) for r in out), flush=True)
    return out


def freeze():
    prev = saved(old.OUT / "drawings.json.gz")
    if (
        model.DIGEST(old.OUT / "drawings.json.gz")
        != json.loads((old.OUT / "drawing-seal.json").read_bytes())["drawings"]
    ):
        raise ValueError("Changed v50 archive")
    rows = [{k: r[k] for k in ("id", "panel", "tile", "g", "input", BEFORE, V50)} for r in prev]
    footprints = saved(OUT / "footprints.json.gz")
    for tile, rs in footprints.items():
        if not rs:
            continue
        data = saved(WORK / f"baseline-{tile}.gz")
        if data["checkpoint"] != model.DIGEST(model.parent.previous.CARD) or {
            r["id"] for r in data["rows"]
        } != {r["id"] for r in rs}:
            raise ValueError("Wrong independent aerial baseline")
        for r in data["rows"]:
            graph = r.pop("graph")
            rows.append({**r, BEFORE: graph})
    train = json.loads((OUT / "training.json").read_bytes())
    occupied = set(train["trainingIds"] + train["calibrationIds"])
    for path in (
        old.OUT / "training.json",
        old.OUT / "branch-training.json",
        old.prior.OUT / "training.json",
        old.prior.OUT / "selection-training.json",
        old.prior.OUT / "calibration.json",
        old.prior.original.OUT / "training.json",
        old.prior.original.OUT / "endpoint-training.json",
        old.prior.original.OUT / "slope-training.json",
    ):
        doc = json.loads(path.read_bytes())
        for key in ("trainingIds", "calibrationIds", "epochIds", "ids"):
            occupied.update(doc.get(key, []))
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) & occupied:
        raise ValueError("Training and score roofs overlap")
    groups = defaultdict(list)
    for r in rows:
        groups[r["panel"], r["tile"]].append(r)
    for (p, t), rs in groups.items():
        compressed(WORK / f"inputs-{p}-{t}.gz", rs)
    with ProcessPoolExecutor(4, initializer=old.init) as pool:
        drawn = [r for rs in pool.map(draw, groups) for r in rs]
    with TemporaryDirectory(dir=WORK) as tmp:
        dest = Path(tmp) / "output.gz"
        compressed(dest, drawn)
        seal = dict(
            drawings=model.DIGEST(dest),
            roofs=len(drawn),
            fresh=sum(r["panel"] == geo.KEY for r in drawn),
            files=receipt(),
        )
        lock = OUT / "drawing-seal.json"
        if lock.exists() and json.loads(lock.read_bytes()) != seal:
            raise ValueError("Different sealed drawings")
        dest.replace(OUT / "drawings.json.gz")
        atomic_json(lock, seal)
    print("Sealed", len(drawn), flush=True)


def grade(job):
    with geo.area(job[0]), patch.multiple(old, WORK=WORK, VERSIONS=VERSIONS):
        return old.grade(job)


def score():
    seal = json.loads((OUT / "drawing-seal.json").read_bytes())
    if seal["files"] != receipt() or seal["drawings"] != model.DIGEST(OUT / "drawings.json.gz"):
        raise ValueError("Unsealed drawings")
    groups = defaultdict(list)
    for r in saved(OUT / "drawings.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    for (p, t), rs in groups.items():
        compressed(WORK / f"sealed-{p}-{t}.gz", rs)
    with ProcessPoolExecutor(4, initializer=old.init) as pool:
        rows = [r for rs in pool.map(grade, groups) for r in rs]
    earlier = {r["id"]: r for r in saved(old.OUT / "scores.json.gz")}
    if len(rows) != seal["roofs"] or any(
        r[k] != earlier[r["id"]][k] for r in rows if r["id"] in earlier for k in (BEFORE, V50)
    ):
        raise ValueError("Historical scores changed")
    compressed(OUT / "scores.json.gz", rows)
    print("Scored", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("baseline", "draw", "score"))
    stage = p.parse_args().stage
    if stage == "baseline":
        with ProcessPoolExecutor(4, initializer=old.init) as pool:
            list(pool.map(baseline, [k for k, v in saved(OUT / "footprints.json.gz").items() if v]))
    elif stage == "draw":
        freeze()
    else:
        score()
