"""Freeze aerial-only predictions before scoring new surveys, a replay and local annotations."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from shapely.geometry import Polygon

from .. import aerial_valley_model as model
from ..scene_training import atomic_json
from . import aerial_valley_roster as roster
from .prepare_parallel_folds import compressed, saved
from .train_valley_branches import matching

old, base = roster.previous, roster.base
OUT, WORK = roster.ROOT, roster.WORK
BEFORE, AFTER = old.AERIAL, "v49 aerial"
REPLAY = old.roster.AREA


def receipt():
    paths = dict(
        model=model.CARD,
        training=OUT / "training.json",
        calibration=OUT / "calibration.json",
        endpoints=OUT / "endpoint-training.json",
        slopes=OUT / "slope-training.json",
        fitSlopes=Path(__file__).with_name("train_aerial_roof_slopes.py"),
        fitEndpoints=Path(__file__).with_name("train_aerial_valley_axes.py"),
        evaluation=__file__,
        roster=roster.__file__,
        scorer=base.trial.v45.__file__,
        v48_1=old.OUT / "drawing-seal.json",
        fit=Path(__file__).with_name("fit_aerial_valleys.py"),
    )
    for key, sheet in roster.SHEETS.items():
        for name in ("footprints.json.gz", "source.json", "footprint-registration.json.gz"):
            paths[key + "/" + name] = sheet.out / name
    return {k: model.DIGEST(v) for k, v in paths.items()}


def compact(graph):
    return base.trial.compact(graph)


def draw(job):
    a, t = job
    source = {r["id"]: r for r in saved(WORK / f"input-{a}-{t}.json.gz")}
    result = []
    with roster.area(a) as key:
        for uid, photo, roof, g in base.trial.frames.frames(key, t):
            r = source[uid]
            if base.trial.reference.old.run.batch.fingerprint(photo, roof, g) != r["input"]:
                raise ValueError("Mismatched original pixels")
            card = model.registered()
            rows, rx, x = model.observations(photo, roof, g, r[BEFORE])
            form, prob = model.probabilities(rx, x, model.heads(card["sha256"]["weights"]))
            graph, actions = model.revise_graph(
                r[BEFORE], roof, g, rows, form, prob, card["policy"]
            )
            result.append(
                {
                    **r,
                    AFTER: compact(graph),
                    "actions": actions,
                    "form": form.tolist(),
                    "proposals": [q["points"] for q in rows if q["uid"] is None],
                }
            )
    if len(result) != len(source):
        raise ValueError("Unregistered or missing roof")
    compressed(
        WORK / f"draw-{a}-{t}.json.gz", dict(checkpoint=model.DIGEST(model.CARD), rows=result)
    )
    print(a, t, len(result), sum(bool(r["actions"]) for r in result), flush=True)


def freeze():
    model.registered()
    seal = json.loads((old.OUT / "drawing-seal.json").read_bytes())
    if model.DIGEST(old.OUT / "drawings.json.gz") != seal["drawings"]:
        raise ValueError("v48.1 drawing changed")
    groups = defaultdict(list)
    for a, t in roster.jobs():
        data = saved(WORK / f"baseline-{a}-{t}.json.gz")
        if data["checkpoint"] != model.DIGEST(old.model.CARD):
            raise ValueError("Wrong baseline")
        for r in data["rows"]:
            g = r.pop("graph")
            groups[a, t].append({**r, BEFORE: g})
    for row in saved(old.OUT / "drawings.json.gz"):
        if row["panel"] in ("human", REPLAY):
            groups[row["panel"], row["tile"]].append(
                {k: row[k] for k in ("id", "g", "tile", "panel", "input", BEFORE)}
            )
    ids = [r["id"] for group in groups.values() for r in group]
    tr = json.loads((OUT / "training.json").read_bytes())
    endpoints = json.loads((OUT / "endpoint-training.json").read_bytes())
    slopes = json.loads((OUT / "slope-training.json").read_bytes())
    training = set(
        tr["trainingIds"]
        + tr["calibrationIds"]
        + endpoints["trainingIds"]
        + endpoints["epochIds"]
        + slopes["trainingIds"]
        + slopes["epochIds"]
    )
    if len(ids) != len(set(ids)) or set(ids) & training:
        raise ValueError("A test building appears in development or repeated in the holdout")
    for (a, t), rs in groups.items():
        compressed(WORK / f"input-{a}-{t}.json.gz", rs)
    with ProcessPoolExecutor(5, initializer=base.data.init) as pool:
        list(pool.map(draw, groups))
    rows = []
    for a, t in groups:
        record = saved(WORK / f"draw-{a}-{t}.json.gz")
        if record["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Mixed predictions")
        rows.extend(record["rows"])
    with TemporaryDirectory(dir=WORK) as folder:
        p = Path(folder) / "rows.gz"
        compressed(p, rows)
        record = dict(
            drawings=model.DIGEST(p),
            files=receipt(),
            roofs=len(rows),
            fresh=sum(r["panel"] in roster.SHEETS for r in rows),
        )
        target = OUT / "drawing-seal.json"
        if target.exists() and json.loads(target.read_bytes()) != record:
            raise ValueError("Already frozen with different results")
        p.replace(OUT / "drawings.json.gz")
        atomic_json(target, record)
    print("Frozen", record["roofs"], "roofs including", record["fresh"], "fresh", flush=True)


def grade(job):
    a, t = job
    rows = {r["id"]: r for r in saved(WORK / f"draw-{a}-{t}.json.gz")["rows"]}
    cfg = roster.SHEETS.get(a) or (old.roster.SHEET if a == REPLAY else None)
    signed = {r["id"]: r for r in saved(cfg.out / "footprints.json.gz")[t]} if cfg else {}
    original = base.trial.reference.references
    output = []
    with roster.area(a) as key:
        reader = original if cfg else base.trial.reference.references
        for uid, im, roof, g, ref, complete, grid in reader(key, t):
            r = rows[uid]
            if cfg:
                source = signed[uid]
                shape = Polygon(source["ring"], source["holes"])
                if (
                    not roof.equals(shape)
                    or roof.boundary.hausdorff_distance(shape.boundary) > 1e-8
                    or source["g"] != g
                ):
                    raise ValueError("Incorrect survey registration")
                roof = shape
            if base.trial.reference.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Different survey photo")
            result = dict(
                id=uid,
                panel=a,
                tile=t,
                group=base.shape_group(ref),
                complete=bool(complete),
                actions=r["actions"],
            )
            result[BEFORE] = base.trial.v45.score_graph(r[BEFORE], roof, g, ref, complete, grid)
            result[AFTER] = (
                result[BEFORE]
                if not r["actions"]
                else base.trial.v45.score_graph(r[AFTER], roof, g, ref, complete, grid)
            )
            truth = np.array(ref["valley"]).reshape(-1, 2, 2) * g
            pts = np.array(r["proposals"]).reshape(-1, 2, 2) * g
            reached = set(np.flatnonzero(matching(truth, pts).any(1)).tolist())
            b, n = result[BEFORE]["valley"], result[AFTER]["valley"]
            result["newlyMatched"] = sorted(set(n["matches"]) - set(b["matches"]))
            result["lostMatches"] = sorted(set(b["matches"]) - set(n["matches"]))
            missing = set(range(len(truth))) - set(n["matches"])
            result["missedWithProposal"] = sorted(missing & reached)
            result["missedWithoutProposal"] = sorted(missing - reached)
            output.append(result)
    if len(output) != len(rows):
        raise ValueError("Partial survey result")
    return output


def score():
    lock = json.loads((OUT / "drawing-seal.json").read_bytes())
    if model.DIGEST(OUT / "drawings.json.gz") != lock["drawings"] or receipt() != lock["files"]:
        raise ValueError("Unsealed drawing")
    groups = defaultdict(list)
    for r in saved(OUT / "drawings.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    # Score exactly the sealed rows, including on a rerun after temporary data were cleared.
    for (a, t), rs in groups.items():
        compressed(
            WORK / f"draw-{a}-{t}.json.gz", dict(checkpoint=model.DIGEST(model.CARD), rows=rs)
        )
    with ProcessPoolExecutor(5, initializer=base.data.init) as pool:
        rows = [r for group in pool.map(grade, groups) for r in group]
    replay = {r["id"]: r for r in saved(old.OUT / "scores.json.gz")}
    for r in rows:
        if r["panel"] in ("human", REPLAY) and r[BEFORE] != replay[r["id"]][BEFORE]:
            raise ValueError("Earlier scoring changed")
    if len(rows) != lock["roofs"]:
        raise ValueError("Incomplete test roster")
    compressed(OUT / "scores.json.gz", rows)
    print("Scored", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("draw", "score"))
    if p.parse_args().stage == "draw":
        freeze()
    else:
        score()
