"""Replay the frozen automatic drawing on the 1,191 training marks. This is an in-sample diagnostic."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from .. import valley_edge_coverage
from .. import valley_edge_junction as model
from ..scene_training import atomic_json
from . import valley_edge_data as data
from . import valley_span_metrics as metric
from .prepare_parallel_folds import saved

KEYS = ("matched", "full", "bothEnds", "coveredM", "markedM")


def tile(job, *, higher_coverage=False):
    records = {
        r["id"]: r for r in saved(data.paths(*job)[1]) if any(q["hard"] for q in r["valleys"])
    }
    source = data.fit.train.dev.train.data.labels.crests
    folder, spec = source.bern_sets()[job[1]]
    total = np.zeros((2, len(KEYS)))
    n = 0
    gained = lost = repairs = 0
    for uid, im, roof, g, _, _ in source.registered_roofs(folder, job[1], spec):
        if uid not in records:
            continue
        r = records[uid]
        base, key = data.fit.run.batch.previous(uid, im, roof, g)
        if r["input"] != key:
            raise ValueError("The training photograph or footprint changed")
        graph = model.baseline.compute(
            im, roof, g, base, data.fit.run.options(uid, im, roof, g, base, key)
        )
        new = (valley_edge_coverage if higher_coverage else model).compute(im, roof, g, graph)
        marks = [
            ((np.array(q["points"]) * r["step"] + r["origin"]) * g).tolist() for q in r["valleys"]
        ]
        hard = {i for i, q in enumerate(r["valleys"]) if q["hard"]}
        scored = []
        for k, drawing in enumerate((graph, new)):
            strokes = [
                (np.array(q["points"]) * g).tolist()
                for q in drawing["lines"]
                if q["kind"] == "valley"
            ]
            score = metric.measure(marks, strokes)
            coverage = metric.coverage([marks[i] for i in sorted(hard)], strokes)["human"]
            hits, full, both = (
                hard.intersection(score[key]) for key in ("matches", "whole", "precise")
            )
            total[k] += np.array(
                [len(hits), len(full), len(both), coverage["matchedM"], coverage["totalM"]]
            )
            scored.append((hits, full))
        gained += len(scored[1][0] - scored[0][0])
        lost += len(scored[0][0] - scored[1][0])
        repairs += len(scored[1][1] - scored[0][1])
        n += len(hard)
    return n, gained, lost, repairs, total


def main(higher_coverage=False):
    trial = valley_edge_coverage if higher_coverage else model
    dest = data.OUT / "coverage" if higher_coverage else data.OUT
    version = "v36.1" if higher_coverage else "v36"
    with ProcessPoolExecutor(4, initializer=data.fit.train.dev.init) as pool:
        rows = list(
            pool.map(
                partial(tile, higher_coverage=higher_coverage),
                [j for j in data.jobs() if j[0] == "train"],
            )
        )
    n, gained, lost, full = (sum(q[i] for q in rows) for i in range(4))
    assert n == 1191
    total = sum(r[4] for r in rows)
    report = dict(
        checkpoint=model.digest(trial.CARD),
        hardTargets=n,
        hardRoofs=577,
        newlyMatched=gained,
        lostMatches=lost,
        newlyFull=full,
        cohort="in-sample replay of the frozen deployed trial",
        totals={
            v: {**dict(zip(KEYS, s.round(4).tolist(), strict=True)), "missed": n - int(s[0])}
            for v, s in zip(("v35.1", version), total, strict=True)
        },
    )
    atomic_json(dest / "training-replay.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coverage", action="store_true")
    main(p.parse_args().coverage)
