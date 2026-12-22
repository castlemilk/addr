"""Identify remaining marked valleys that have any geometrically matching model proposal."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..scene_training import atomic_json
from . import evaluate_confirmed_wing_channels as confirmation
from . import evaluate_roof_wing_channels as run
from .prepare_parallel_folds import compressed, saved
from .train_valley_branches import matching


def grade(job):
    a, t, confirmed = job
    trial = confirmation if confirmed else run
    versions = [(v[0], v[-1]) for v in trial.VERSIONS]
    rows = {r["id"]: r for r in saved(trial.WORK / f"sealed-{a}-{t}.json.gz")}
    scores = {r["id"]: r for r in saved(trial.WORK / f"audit-ref-{a}-{t}.json.gz")}
    original = run.base.trial.reference.references
    out = []
    with trial.roster.registered(), run.base.roster.area(a) as key:
        read = original if a != "human" else run.base.trial.reference.references
        tile = run.base.data.tile_surface(t) if a != "human" else None
        for uid, im, roof, g, ref, _complete, _ in read(key, t):
            if (
                run.base.trial.reference.old.run.batch.fingerprint(im, roof, g)
                != rows[uid]["input"]
            ):
                raise ValueError("Wrong audit image")
            truth = np.array(ref["valley"]).reshape(-1, 2, 2) * g
            result = dict(id=uid, panel=a, group=scores[uid]["group"])
            for old, new in versions:
                if new == trial.MEASURED and tile is None:
                    continue
                missed = sorted(set(range(len(truth))) - set(scores[uid][new]["valley"]["matches"]))
                if len(missed) != scores[uid][new]["valley"]["missed"]:
                    raise ValueError("Different reference IDs")
                if not missed:
                    result[new] = dict(missed=[], withProposal=[], withoutProposal=[])
                    continue
                base = rows[uid][old]
                h = run.base.data.surface(tile, uid, roof, g) if new == trial.MEASURED else None
                obs = run.model.channels.Evidence(im, roof, g, h)
                offers, _ = run.model.channels.geometry.proposals(obs, base)
                paths = [q["points"] for q in offers]
                for layout in run.model.gables.layouts(roof, g):
                    new_graph = run.model.gables.drawing(roof, g, base, layout)
                    if new_graph is None or not run.model.valid(new_graph, roof, g):
                        continue
                    paths.extend(
                        q["points"]
                        for q in new_graph["lines"]
                        if q.get("source") == "projecting gable" and q["kind"] == "valley"
                    )
                pairs = matching(truth[missed], np.array(paths).reshape(-1, 2, 2) * g)
                has = [m for m, ok in zip(missed, pairs.any(1), strict=True) if ok]
                result[new] = dict(
                    missed=missed, withProposal=has, withoutProposal=sorted(set(missed) - set(has))
                )
            out.append(result)
    return out


def main(confirmed=False):
    trial = confirmation if confirmed else run
    areas = (confirmation.roster.AREA, "human") if confirmed else (*run.roster.SHEETS, "human")
    seal = json.loads((trial.OUT / "drawing-seal.json").read_bytes())
    if seal["drawings"] != run.model.DIGEST(trial.OUT / "drawings.json.gz"):
        raise ValueError("Unsealed drawings")
    groups = defaultdict(list)
    for r in saved(trial.OUT / "scores.json.gz"):
        if r["panel"] in areas:
            groups[r["panel"], r["tile"]].append(r)
    for (a, t), items in groups.items():
        compressed(trial.WORK / f"audit-ref-{a}-{t}.json.gz", items)
    with ProcessPoolExecutor(5, initializer=run.base.data.init) as pool:
        rows = [r for rs in pool.map(grade, [(a, t, confirmed) for a, t in groups]) for r in rs]
    if {r["id"] for r in rows} != {r["id"] for group in groups.values() for r in group}:
        raise ValueError("Incomplete miss audit")
    totals = {}
    for label, sub in (
        ("new survey roofs", [r for r in rows if r["panel"] != "human"]),
        ("local human edits", [r for r in rows if r["panel"] == "human"]),
    ):
        totals[label] = {}
        for versions in trial.VERSIONS:
            v = versions[-1]
            ss = [r[v] for r in sub if v in r]
            if ss:
                totals[label][v] = {
                    k: sum(len(r[k]) for r in ss)
                    for k in ("missed", "withProposal", "withoutProposal")
                }
    atomic_json(
        trial.OUT / "missed-valley-audit.json",
        dict(groups=totals, roofs=rows, seal=run.model.DIGEST(trial.OUT / "drawing-seal.json")),
    )
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirmation",
        action="store_true",
        help="Audit the third sheet and local edits for v48.1.",
    )
    main(parser.parse_args().confirmation)
