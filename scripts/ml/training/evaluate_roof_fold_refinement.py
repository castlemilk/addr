"""Freeze paired v45/v46 predictions before opening any new survey line or face labels."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from shapely.geometry import Polygon

from .. import roof_fold_refinement as model
from ..scene_training import atomic_json
from . import roof_fold_refinement_roster as roster
from .prepare_parallel_folds import compressed, saved

OUT, WORK = roster.OUT, roster.WORK
v45 = roster.previous
VERSIONS = (v45.VERSIONS[1], "v46 aerial", v45.VERSIONS[3], "v46 aerial and registered heights")
frames = roster.registry.previous.earlier.last.previous.frames.roster
reference = v45.old.old.first.old.first
compact = v45.old.compact


def manifest():
    files = {
        "model": model.CARD,
        "weights": model.WEIGHTS,
        "gables": model.GABLE_WEIGHTS,
        "pairs": model.PAIR_WEIGHTS,
        "previous": v45.OUT / "first-drawing-seal.json",
        "previousDrawings": v45.OUT / "drawings.json.gz",
        "scoring": __file__,
        "roster": roster.__file__,
        "metric": v45.__file__,
        "metres": v45.spans.__file__,
    }
    for name in (
        "training",
        "calibration",
        "gable-training",
        "pair-training",
        "cap-calibration",
        "release-calibration",
    ):
        files[name] = OUT / (name + ".json")
    for name in (
        "fit_roof_fold_refinement",
        "fit_roof_gable_recovery",
        "fit_roof_fold_pairs",
        "calibrate_roof_fold_refinement",
        "calibrate_roof_gable_recovery",
    ):
        files[name] = Path(__file__).with_name(name + ".py")
    for area, cfg in roster.PANELS.items():
        for name in (
            "source.json",
            "height-sources.json",
            "footprints.json.gz",
            "footprint-registration.json.gz",
        ):
            files[area + "/" + name] = cfg.out / name
    return {k: model.DIGEST(v) for k, v in files.items()}


def draw(job):
    a, t = job
    if a in roster.PANELS:
        cfg = roster.PANELS[a]
        packet = saved(cfg.work / f"drawing-{a}-{t}.json.gz")
        if packet["checkpoint"] != model.DIGEST(v45.model.previous.previous.CARD):
            raise ValueError("Unverified fresh predecessor")
        records = packet["rows"]
    else:
        records = saved(WORK / f"input-{a}-{t}.json.gz")
    inp = {r["id"]: r for r in records}
    rows = []
    with roster.area(a) as key:
        data = roster.registry.previous.earlier
        tile = (
            None
            if a == "human"
            else data.tile_surface(t)
            if a in roster.registry.SHEETS
            else roster.registry.previous.tile_surface(a, t)
        )
        for uid, im, roof, g in frames.frames(key, t):
            r = inp[uid]
            if reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Changed source pixels or roof")
            surface = data.surface(tile, uid, roof, g) if tile is not None else None
            row = dict(id=uid, panel=a, tile=t, input=r["input"], g=g, decisions={})
            for i, src in enumerate((None, surface)):
                before, after = VERSIONS[2 * i : 2 * i + 2]
                if i == 1 and src is None:
                    row[before] = row[VERSIONS[0]]
                    row[after] = row[VERSIONS[1]]
                    row["decisions"][after] = row["decisions"][VERSIONS[1]]
                    continue
                if a in roster.PANELS:
                    older = v45.model.previous.revise(
                        im, roof, g, r[v45.old.old.NEW if i else v45.old.old.NATIVE], src
                    )
                    base = v45.model.revise(im, roof, g, older, src)
                else:
                    base = r[before]
                new = model.revise(im, roof, g, base, src)
                row[before] = compact(base)
                row[after] = compact(new)
                row["decisions"][after] = new["foldRefinement"]
            rows.append(row)
    if len(rows) != len(inp):
        raise ValueError("Lost test roof")
    compressed(
        WORK / f"prediction-{a}-{t}.json.gz", dict(checkpoint=model.DIGEST(model.CARD), rows=rows)
    )


def freeze():
    oldproof = json.loads((v45.OUT / "first-drawing-seal.json").read_bytes())
    if model.DIGEST(v45.OUT / "drawings.json.gz") != oldproof["drawings"]:
        raise ValueError("v45 changed")
    groups = defaultdict(list)
    for r in saved(v45.OUT / "drawings.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    for (a, t), rows in groups.items():
        compressed(WORK / f"input-{a}-{t}.json.gz", rows)
    jobs = list(groups) + [(a, t) for a, cfg in roster.PANELS.items() for t in cfg.tiles]
    with ProcessPoolExecutor(6, initializer=roster.registry.previous.earlier.init) as pool:
        list(pool.map(draw, jobs))
    rows = []
    for a, t in jobs:
        pack = saved(WORK / f"prediction-{a}-{t}.json.gz")
        if pack["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Mixed checkpoints")
        rows.extend(pack["rows"])
    ids = {r["id"] for r in rows}
    train = json.loads((OUT / "training.json").read_bytes())
    prior = json.loads((v45.old.laser.OUT / "fit.json").read_bytes())["ids"]
    if len(ids) != len(rows) or ids.intersection(
        train["trainingIds"] + train["calibrationIds"] + prior
    ):
        raise ValueError("Evaluation shares a physical training roof")
    for a, cfg in roster.PANELS.items():
        if {r["id"] for r in rows if r["panel"] == a} != {
            q["id"] for rs in saved(cfg.out / "footprints.json.gz").values() for q in rs
        }:
            raise ValueError("Fresh roster changed")
    with TemporaryDirectory(dir=WORK) as temp:
        path = Path(temp) / "drawings.gz"
        compressed(path, rows)
        seal = dict(
            **manifest(),
            drawings=model.DIGEST(path),
            roofs=len(rows),
            fresh=sum(r["panel"] in roster.PANELS for r in rows),
        )
        lock = OUT / "first-drawing-seal.json"
        if lock.exists() and json.loads(lock.read_bytes()) != seal:
            raise ValueError("Frozen predictions changed")
        path.replace(OUT / "drawings.json.gz")
        atomic_json(lock, seal)
    print("Frozen", len(rows), "roofs", flush=True)


def grade(job):
    a, t = job
    inp = {r["id"]: r for r in saved(WORK / f"prediction-{a}-{t}.json.gz")["rows"]}
    cfg = roster.PANELS.get(a) or (v45.roster.SHEET if a == v45.roster.FRESH else None)
    recorded = {r["id"]: r for r in saved(cfg.out / "footprints.json.gz")[t]} if cfg else {}
    original = reference.references
    rows = []
    with roster.area(a) as key:
        reader = original if cfg else reference.references
        for uid, im, roof, g, ref, complete, grid in reader(key, t):
            r = inp[uid]
            if cfg:
                s = recorded[uid]
                pr = Polygon(s["ring"], s["holes"])
                if (
                    g != s["g"]
                    or not pr.equals(roof)
                    or pr.boundary.hausdorff_distance(roof.boundary) > 1e-8
                ):
                    raise ValueError("Wrong survey footprint")
                roof = pr
            if reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Mismatched reference image")
            row = dict(id=uid, panel=a, tile=t, complete=bool(complete), decisions=r["decisions"])
            for before, after in zip(VERSIONS[::2], VERSIONS[1::2], strict=True):
                row[before] = (
                    row[VERSIONS[0]]
                    if before == VERSIONS[2] and r[before] == r[VERSIONS[0]]
                    else v45.score_graph(r[before], roof, g, ref, complete, grid)
                )
                row[after] = (
                    row[before]
                    if r[before] == r[after]
                    else v45.score_graph(r[after], roof, g, ref, complete, grid)
                )
            rows.append(row)
    if len(inp) != len(rows):
        raise ValueError("Missing grade")
    return rows


def score():
    proof = json.loads((OUT / "first-drawing-seal.json").read_bytes())
    if (
        any(proof[k] != v for k, v in manifest().items())
        or model.DIGEST(OUT / "drawings.json.gz") != proof["drawings"]
    ):
        raise ValueError("Drawings must be frozen first")
    groups = defaultdict(list)
    for r in saved(OUT / "drawings.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    for (a, t), rs in groups.items():
        compressed(WORK / f"prediction-{a}-{t}.json.gz", dict(rows=rs))
    with ProcessPoolExecutor(6, initializer=roster.registry.previous.earlier.init) as pool:
        scores = [r for rows in pool.map(grade, groups) for r in rows]
    earlier = {r["id"]: r for r in saved(v45.OUT / "scores.json.gz")}
    if any(
        r[b] != earlier[r["id"]][b] for r in scores if r["id"] in earlier for b in VERSIONS[::2]
    ):
        raise ValueError("v45 scores must reproduce on every existing roof")
    compressed(OUT / "scores.json.gz", scores)
    print("Scored", len(scores), "including both new survey areas", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("draw", "score"))
    if p.parse_args().stage == "draw":
        freeze()
    else:
        score()
