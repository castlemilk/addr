"""Fit the junction tolerance on independent roof drawings with surveyed continuation and stop labels."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import crest_junction as junction
from . import learn_crest_tips as learn

tip, old, roofs = learn.tip, learn.old, learn.roofs


def examples(job):
    r, base, marks = job
    cv2.setNumThreads(1)
    img, shell, g = old.fit.field.photo_roof(roofs.ROLE, r)
    f = tip.geom.Frame(img, shell, g)
    rows = []
    for i, ln in enumerate(base):
        if ln["kind"] != "ridge" or len(ln["points"]) != 2:
            continue
        coords = tip.geom.base.path(ln) * g
        for end in (0, 1):
            target = old.trials.target_error(coords, end, marks, g)
            if target is None:
                continue
            outgoing = coords[end] - coords[1 - end]
            outgoing /= max(1e-8, np.linalg.norm(outgoing))
            span = tip.geom.span_at(f.roof, coords.mean(0), outgoing, f.reach)
            if span is None or span[1] - (coords[end] - coords.mean(0)) @ outgoing < 0.50:
                continue
            err = target - coords[end]
            stop = np.linalg.norm(err) <= 0.5
            continuation = err @ outgoing >= 0.8 and abs(tip.geom.cross(err, outgoing)) <= 0.5
            if stop or continuation:
                rows.append((g, stop, junction.contacts(f, base, i, end)))
    return rows


def train():
    evidence = {}
    for k in ("train", "dev"):
        src = {
            r["id"]: r["lines"] for r in old.corpus.records(learn.WORK / (k + "-baseline.jsonl"))
        }
        marks = learn.learn.references(k)
        jobs = [(r, src[r["id"]], marks[r["id"]]) for r in roofs.photos(k)]
        with ProcessPoolExecutor(5) as pool:
            evidence[k] = [q for batch in pool.map(examples, jobs, chunksize=3) for q in batch]
    ledger = []
    for m in (0.18, 0.27, 0.36, 0.45, 0.55, 0.68, 0.82):
        rule = dict(metres=m, pixels=2)
        measures = {}
        for k, trials in evidence.items():
            c = Counter()
            for g, stop, contacts in trials:
                c["trueStops" if stop else "trueContinuations"] += 1
                if junction.supported(contacts, g, rule):
                    c["preserved" if stop else "blocked"] += 1
            measures[k] = dict(c)
        ledger.append(dict(rule=rule, results=measures))

    def gain(row, k):
        v = row["results"][k]
        return v.get("preserved", 0) - 2.0 * v.get("blocked", 0)

    fitting = sorted(
        ledger, key=lambda row: (gain(row, "train"), -row["rule"]["metres"]), reverse=True
    )[:4]
    best = max(
        fitting, key=lambda row: (gain(row, "dev"), gain(row, "train"), -row["rule"]["metres"])
    )
    junction.OUT.mkdir(exist_ok=True)
    old.corpus.save(
        junction.OUT / "junctions.json",
        dict(
            rule=best["rule"],
            evidence=ledger,
            selected=best,
            engine=tip.whole.sha(Path(junction.__file__)),
            trainer=tip.whole.sha(Path(__file__)),
            tips=tip.whole.sha(tip.OUT / "selection.json"),
            registration=tip.whole.sha(roofs.OUT / "enrollment.json"),
        ),
    )
    print("Calibrated junctions", best, flush=True)


if __name__ == "__main__":
    train()
