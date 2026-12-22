"""Check the exposed end of a canopy-corrected ridge against the photographed eave."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point

from .. import vicmap_ridge_stops as stops
from .. import vicmap_visible_ridge_end as visible
from . import fit_vicmap_ridge_stops as learned
from . import learn_vicmap_ridge_continuation as trial

OUT = trial.OUT / "paired-end"


def implications(k, r, row, rule):
    if not row["edits"]:
        return dict(row, exposedEnds=[])
    im, roof, g = trial.fit.field.photo_roof(k, r)
    frame, sp = trial.model.Frame(im, roof, g), stops.StopPhoto(im, roof, g)
    lines, changes = list(row["after"]), []
    for move in row["edits"]:
        slot, end = move["slot"], 1 - move["end"]
        line = lines[slot]
        if any(inferred["end"] == end for inferred in line.get("inferredEnds", [])):
            continue
        op = visible.scan(frame, sp, learned.weights(), lines, slot, end)
        if visible.accepted(op, rule):
            points = list(line["points"])
            points[end] = op["tip"]
            lines[slot] = dict(line, points=points, exposedEaveEnd=op)
            changes.append(dict(slot=slot, **op))
    return dict(row, after=lines, exposedEnds=changes)


def controls(job):
    cv2.setNumThreads(1)
    k, r, phase = job
    im, roof, g = trial.fit.field.photo_roof(k, r)
    marks = trial.fit.field.labels(k, r)
    rng = np.random.default_rng(trial.trials.seed("exposed-eave/" + phase + "/" + r["id"]))
    # Keep photographic pixels fixed. Give the mapped footprint a plausible outward
    # offset so its edge alone cannot recover the held-back survey endpoint.
    offset = float(rng.choice([0.0, 0.20, 0.40, 0.60]))
    rim = roof.buffer(offset / g, join_style=2) if offset else roof
    if rim.geom_type != "Polygon":
        return []
    frame, sp = trial.model.Frame(im, rim, g), stops.StopPhoto(im, rim, g)
    w = learned.weights()
    result = []
    for i, m in enumerate(marks):
        if m["kind"] != "ridge" or len(m["points"]) != 2:
            continue
        p = trial.model.path(m)
        length = np.linalg.norm(p[0] - p[1]) * g
        if length < 4.0:
            continue
        for end in (0, 1):
            tip = p[end]
            axis = (tip - p[1 - end]) * g / length
            at_eave = roof.boundary.distance(Point(tip)) * g < 0.45
            options = [("true-stop", 0.0)]
            if at_eave:
                options.append(("shortened", float(rng.uniform(0.40, 1.20))))
            for group, shift in options:
                if len(result) >= 14:
                    return result
                lines = list(marks)
                shortened = p.copy()
                shortened[end] -= axis * shift / g
                lines[i] = dict(m, points=shortened.tolist())
                op = visible.scan(frame, sp, w, lines, i, end)
                result.append((group, shift, op))
    return result


def measure(cases, rule):
    rows = {}
    for group, shift, op in cases:
        r = rows.setdefault(group, Counter())
        use = visible.accepted(op, rule)
        error = abs(shift - op["distanceM"]) if use else shift
        r["ends"] += 1
        r["adjusted"] += int(use)
        r["beforeM"] += shift
        r["afterM"] += error
        r["improved"] += int(error < shift - 0.12)
        r["worse"] += int(error > shift + 0.12)
    return {k: {n: round(x, 4) for n, x in v.items()} for k, v in rows.items()}


def run_controls(group, phase):
    with ProcessPoolExecutor(6) as pool:
        return [
            case
            for cases in pool.map(controls, [(k, r, phase) for k, r in group], chunksize=3)
            for case in cases
        ]


def fingerprint():
    return {
        k: trial.fit.old.sha(f)
        for k, f in dict(
            tree=trial.OUT / "seal.json",
            code=Path(visible.__file__),
            workflow=Path(__file__),
            stationModel=learned.OUT / "training.json",
            stationWeights=learned.OUT / "stop-weights.npz",
        ).items()
    }


def calibrate():
    OUT.mkdir(parents=True, exist_ok=True)
    group = trial.groups()["dev"]
    cases = run_controls(group, "dev")
    rows = []
    for contrast in (0.045, 0.075, 0.11):
        for score in (0.36, 0.52, 0.68):
            for gain in (0.0, 0.12, 0.24):
                rule = dict(contrast=contrast, score=score, gain=gain)
                metrics = measure(cases, rule)
                cut, real = metrics["shortened"], metrics["true-stop"]
                utility = cut["beforeM"] - cut["afterM"] - 3.0 * real["afterM"]
                rows.append(dict(rule=rule, metrics=metrics, utility=utility))
    best = max(rows, key=lambda q: (q["utility"], -q["metrics"]["true-stop"]["adjusted"]))
    if best["utility"] <= 0:
        best = dict(rule=dict(contrast=1.1, score=1.1, gain=1.1), utility=0)
    trial.corpus.save(
        OUT / "selection.json",
        dict(inputs=fingerprint(), devRoofs=len(group), selected=best, trials=rows),
    )
    print("Photographic endpoint choice", best, flush=True)


def policy():
    p = trial.read(OUT / "selection.json")
    if p["inputs"] != fingerprint():
        raise ValueError("Exposed-end model or selection changed")
    return p["selected"]["rule"]


def predict(uid):
    base = trial.predict(uid)
    r = next(
        x for x in trial.corpus.records(trial.fit.old.parent("corpus.jsonl")) if x["id"] == uid
    )
    return implications("predict", r, base, policy())


def bindings():
    return {k: trial.fit.old.sha(OUT / k) for k in ("selection.json", "drawings.jsonl")}


def freeze():
    if trial.read(trial.OUT / "seal.json") != trial.bindings():
        raise ValueError("Canopy comparison changed")
    rule = policy()
    by_id = {r["id"]: (k, r) for group in ("historic", "fresh") for k, r in trial.groups()[group]}
    rows = trial.corpus.records(trial.OUT / "drawings.jsonl")
    result = [implications(*by_id[q["id"]], q, rule) for q in rows]
    trial.corpus.jsonl(OUT / "drawings.jsonl", result)
    trial.corpus.save(OUT / "seal.json", bindings())
    print("Exposed end adjusted:", sum(len(q["exposedEnds"]) for q in result), flush=True)


def confirm():
    """Use more real, unseen images for the controlled exposed-end comparison."""
    if trial.read(OUT / "seal.json") != bindings():
        raise ValueError("Unsealed drawings")
    reg = trial.read(trial.OUT / "enrollment.json")
    known = [x for part in reg.values() for x in part]
    ids, chips = {x["id"] for x in known}, {x["chip"] for x in known}
    cells = sorted({x["cell"] for x in reg["fresh"]})
    pool = [
        r
        for r in trial.corpus.records(trial.corpus.SURVEY / "test.jsonl")
        if r["source"] == "Swiss roof survey"
        and r["spatialGroup"] in cells
        and r["id"] not in ids
        and r["image"]["sha256"] not in chips
        and trial.roofs.sources.viable(r)
    ]
    enrolled = []
    for c in cells:
        opts = trial.roofs.source.order(
            [r for r in pool if r["spatialGroup"] == c], "clear-opposite-eave/"
        )
        for r in opts:
            if r["id"] in ids or r["image"]["sha256"] in chips:
                continue
            enrolled.append(r)
            ids.add(r["id"])
            chips.add(r["image"]["sha256"])
            if sum(x["spatialGroup"] == c for x in enrolled) == 3:
                break
    group = [("ch-eave-confirmation", r) for r in enrolled]
    scores = measure(run_controls(group, "independent"), policy())
    trial.corpus.save(
        OUT / "exposed-end-controls.json",
        dict(
            photos=[dict(id=r["id"], chip=r["image"]["sha256"]) for r in enrolled], metrics=scores
        ),
    )
    print("Exposed end controls", len(group), scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["calibrate", "freeze", "confirm", "predict"])
    p.add_argument("id", nargs="?")
    a = p.parse_args()
    if a.mode == "predict":
        print(json.dumps(predict(a.id), allow_nan=False))
    else:
        {"calibrate": calibrate, "freeze": freeze, "confirm": confirm}[a.mode]()
