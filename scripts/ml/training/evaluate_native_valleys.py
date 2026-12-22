"""Seal and compare native aerial decisions on a new survey, three previous areas and local edits."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from .. import native_valley_model as model
from ..scene_training import atomic_json
from . import evaluate_aerial_valley_branches as original
from . import native_valley_roster as geo
from .prepare_parallel_folds import compressed, saved

OUT, WORK = geo.OUT, geo.WORK
BEFORE, AFTER = original.BEFORE, "v49.1 aerial"
GUARD = "v49.1 removal only"
fresh = geo.KEY


def fresh_jobs():
    return [t for t, rows in saved(OUT / "footprints.json.gz").items() if rows]


def baseline(tile):
    spec = geo.SHEET
    with geo.context(), geo.earlier.area(fresh) as key:
        rows = [
            dict(
                id=uid,
                panel=fresh,
                tile=tile,
                g=g,
                input=original.base.trial.reference.old.run.batch.fingerprint(im, roof, g),
                **{BEFORE: original.compact(model.base.previous.predict(im, roof, g))},
            )
            for uid, im, roof, g in original.base.trial.frames.frames(key, tile)
        ]
    if {r["id"] for r in rows} != {r["id"] for r in saved(spec.out / "footprints.json.gz")[tile]}:
        raise ValueError("Baseline roster changed")
    compressed(
        WORK / ("baseline-" + tile + ".json.gz"),
        dict(model=model.DIGEST(model.base.previous.CARD), rows=rows),
    )
    print("baseline", tile, len(rows), flush=True)


def draw(job):
    a, t, rows = job
    src = {r["id"]: r for r in rows}
    out = []
    policy = model.registered()["policy"]
    with geo.context(), geo.earlier.area(a) as key:
        for uid, im, roof, g in original.base.trial.frames.frames(key, t):
            r = src[uid]
            if original.base.trial.reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Different photographed roof")
            items = model.prepare(im, roof, g, r[BEFORE])
            new, act = model.decode(roof, g, r[BEFORE], *items, policy)
            guard, _ = model.remove(r[BEFORE], *items[:4], policy)
            out.append(
                {
                    **r,
                    AFTER: original.compact(new),
                    GUARD: original.compact(guard),
                    "actions": act,
                    "proposals": [q["points"] for q in items[0] if not q["uid"]],
                }
            )
    if len(out) != len(src):
        raise ValueError("Partial inference")
    print(a, t, len(out), sum(bool(r["actions"]) for r in out), flush=True)
    return out


def receipt():
    paths = dict(
        model=model.CARD,
        weights=model.optical.IMAGE,
        code=__file__,
        reader=model.optical.__file__,
        engine=model.__file__,
        train=OUT / "training.json",
        photoTrainingSource=OUT / "photo-training-source.py.gz",
        selector=OUT / "selection-training.json",
        fitSelector=Path(__file__).with_name("fit_native_valley_ranker.py"),
        calibration=OUT / "calibration.json",
        fit=Path(__file__).with_name("calibrate_native_valleys.py"),
        roster=geo.__file__,
        source=OUT / "source.json",
        footprints=OUT / "footprints.json.gz",
        registration=OUT / "footprint-registration.json.gz",
        prior=original.OUT / "drawing-seal.json",
        score=original.base.trial.v45.__file__,
    )
    return {k: model.DIGEST(v) for k, v in paths.items()}


def freeze():
    if (
        model.DIGEST(original.OUT / "drawings.json.gz")
        != json.loads((original.OUT / "drawing-seal.json").read_bytes())["drawings"]
    ):
        raise ValueError("Archive changed")
    rows = [
        {k: r[k] for k in ("id", "panel", "tile", "g", "input", BEFORE)}
        for r in saved(original.OUT / "drawings.json.gz")
    ]
    for t in fresh_jobs():
        packet = saved(WORK / ("baseline-" + t + ".json.gz"))
        if packet["model"] != model.DIGEST(model.base.previous.CARD):
            raise ValueError("Wrong baseline")
        rows.extend(packet["rows"])
    groups = defaultdict(list)
    for r in rows:
        groups[r["panel"], r["tile"]].append(r)
    ids = [r["id"] for r in rows]
    fit = json.loads((OUT / "training.json").read_bytes())
    if (
        hashlib.sha256(
            gzip.decompress((OUT / "photo-training-source.py.gz").read_bytes())
        ).hexdigest()
        != fit["code"]
    ):
        raise ValueError("Changed original patch training recipe")
    cal = json.loads((OUT / "calibration.json").read_bytes())
    all_fit = set(fit["trainingIds"] + fit["epochIds"] + cal["ids"])
    all_fit.update(json.loads((OUT / "selection-training.json").read_bytes())["trainingIds"])
    for manifest in ("training.json", "slope-training.json", "endpoint-training.json"):
        parent = json.loads((original.OUT / manifest).read_bytes())
        for k in ("trainingIds", "epochIds", "calibrationIds"):
            all_fit.update(parent.get(k, []))
    if len(set(ids)) != len(ids) or set(ids) & all_fit:
        raise ValueError("Test building in model development")
    with ProcessPoolExecutor(5, initializer=original.base.data.init) as pool:
        frozen = [
            r
            for group in pool.map(draw, [(a, t, rs) for (a, t), rs in groups.items()])
            for r in group
        ]
    tmp = WORK / "signed-native.gz"
    compressed(tmp, frozen)
    record = dict(
        files=receipt(),
        drawings=model.DIGEST(tmp),
        roofs=len(frozen),
        fresh=sum(r["panel"] == fresh for r in frozen),
    )
    lock = OUT / "drawing-seal.json"
    if lock.is_file() and json.loads(lock.read_bytes()) != record:
        raise ValueError("Previous drawing seal differs")
    tmp.replace(OUT / "drawings.json.gz")
    atomic_json(lock, record)
    print("Sealed", len(frozen), "roofs", flush=True)


def grade(job):
    with geo.context(), patch.multiple(original, OUT=OUT, WORK=WORK, AFTER=AFTER):
        result = original.grade(job)
        if not any(any(a["action"] != "withhold" for a in r["actions"]) for r in result):
            for r in result:
                r[GUARD] = r[AFTER]
            return result
        with patch.object(original, "AFTER", GUARD):
            control = {r["id"]: r[GUARD] for r in original.grade(job)}
        for r in result:
            r[GUARD] = control[r["id"]]
        return result


def score():
    seal = json.loads((OUT / "drawing-seal.json").read_bytes())
    if model.DIGEST(OUT / "drawings.json.gz") != seal["drawings"] or receipt() != seal["files"]:
        raise ValueError("Unsealed drawing")
    rows = saved(OUT / "drawings.json.gz")
    groups = defaultdict(list)
    for r in rows:
        groups[r["panel"], r["tile"]].append(r)
    for (a, t), rs in groups.items():
        compressed(WORK / f"draw-{a}-{t}.json.gz", {"rows": rs})
    with ProcessPoolExecutor(5, initializer=original.base.data.init) as pool:
        scores = [r for group in pool.map(grade, groups) for r in group]
    earlier = {r["id"]: r[BEFORE] for r in saved(original.OUT / "scores.json.gz")}
    if len(scores) != seal["roofs"] or any(
        r[BEFORE] != earlier[r["id"]] for r in scores if r["panel"] != fresh
    ):
        raise ValueError("The before scores changed")
    compressed(OUT / "scores.json.gz", scores)
    print("Scored", len(scores), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("baseline", "draw", "score"))
    stage = p.parse_args().stage
    if stage == "baseline":
        with ProcessPoolExecutor(5, initializer=original.base.data.init) as workers:
            list(workers.map(baseline, fresh_jobs()))
    elif stage == "draw":
        freeze()
    else:
        score()
