"""Calibrate new straight face-intersection cuts against independent surveyed buildings."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import roof_measured_seams as seams
from ..scene_training import atomic_json
from . import fit_measured_valleys as legacy
from . import fit_simple_valleys as fit
from . import simple_valley_roster as roster
from .prepare_parallel_folds import saved
from .valley_span_metrics import measure


def shifted(graph, offset):
    def move(p):
        return (np.asarray(p) - offset).tolist()

    return {
        **graph,
        "lines": [{**q, "points": move(q["points"])} for q in graph["lines"]],
        "visibleSeams": [],
        "roofFaces": [
            {**f, "ring": move(f["ring"]), "holes": [move(h) for h in f["holes"]]}
            for f in graph["roofFaces"]
        ],
    }


def sample(job):
    tile = roster.tile_surface(job[1])
    rows = []
    for r in saved(fit.dev.path(job))["rows"]:
        view = fit.development_view(r, tile)
        if view is None:
            continue
        prof, roof, offset = view
        g = prof.g
        graph = shifted(r["current"], offset)
        refs = ((np.array(r["ref"]["valley"]).reshape(-1, 2, 2) - offset) * g).tolist()
        preds = [
            (np.asarray(q["points"]) * g).tolist() for q in graph["lines"] if q["kind"] == "valley"
        ]
        base = measure(refs, preds)
        results = []
        for p, s in seams.proposals(prof, roof, graph):
            if s < 0.34 or len(results) >= 2:
                break
            trial = seams.install(graph, roof, p, g, s)
            if trial is None:
                continue
            graph = trial
            preds.append((np.asarray(graph["lines"][-1]["points"]) * g).tolist())
            m = measure(refs, preds)
            results.append(
                dict(
                    score=s,
                    hits=len(m["matches"]) - len(base["matches"]),
                    full=len(m["whole"]) - len(base["whole"]),
                    coverage=m["coveredM"] - base["coveredM"],
                )
            )
            base = m
        rows.extend(results)
    return rows


def calibrate():
    fitting = fit.dev.split()
    trained = json.loads((legacy.OUT / "fit.json").read_bytes())["ids"]
    fitting_ids = {r["id"] for r in fitting["train"]}
    tested = {r["id"] for r in saved(roster.previous.OUT / "drawings.json.gz")} | {
        r["id"] for group in saved(fit.OUT / "footprints.json.gz").values() for r in group
    }
    if set(trained) & (tested | {r["id"] for r in fitting["calibration"]}):
        raise ValueError("Inherited height weights overlap calibration or evaluation")
    jobs = [j for j in fit.dev.batches() if j[0] == "calibration"]
    with ProcessPoolExecutor(7, initializer=roster.init) as pool:
        rows = [q for group in pool.map(sample, jobs) for q in group]

    def summary(t):
        kept = [r for r in rows if r["score"] >= t]
        hits = sum(r["hits"] for r in kept)
        return dict(
            lines=len(kept),
            hits=hits,
            extra=len(kept) - hits,
            length=sum(r["coverage"] for r in kept),
            full=sum(r["full"] for r in kept),
        )

    good = []
    for t in np.arange(0.35, 0.985, 0.015):
        s = summary(t)
        if s["hits"] >= 3 and s["hits"] >= 2 * s["extra"]:
            good.append((s["hits"] - 1.35 * s["extra"] + 0.03 * s["length"], float(t)))
    threshold = max(good)[1] if good else 1.01
    doc = dict(
        threshold=threshold,
        limit=2,
        calibrationRoofs=len(fitting["calibration"]),
        measuredTrainingRoofs=len(trained),
        additionalPriorTrainingRoofs=len(set(trained) - fitting_ids),
        priorTrainingReceipt=fit.digest(legacy.OUT / "fit.json"),
        model=fit.digest(seams.terrain.CARD),
        code=fit.digest(seams.__file__),
        calibration=summary(threshold),
        considered=summary(0.34),
    )
    atomic_json(fit.OUT / "measured-seam-calibration.json", doc)
    print(doc, flush=True)


if __name__ == "__main__":
    calibrate()
