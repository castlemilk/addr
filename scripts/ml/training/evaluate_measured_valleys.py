"""Freeze measured new branches before comparing them with the v36.1 benchmark and a new survey."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from .. import measured_valley_branches as model
from ..scene_training import atomic_json
from . import evaluate_missing_valleys as aerial
from . import fit_measured_valleys as fit
from .prepare_parallel_folds import compressed, saved

data = fit.data
old = data.roster.old
OUT = data.OUT
V = ("v36.1", "v37.1")
AREAS = ("human", *fit.EVAL)
DRAW = OUT / "drawings.json.gz"
SEAL = OUT / "drawing-seal.json"


def jobs():
    return [job for a in AREAS for job in data.jobs(a)]


def identity():
    model.registered()
    return dict(
        model=fit.DIGEST(model.CARD),
        aerial=fit.DIGEST(aerial.SEAL),
        developments=[fit.DIGEST(OUT / p) for p in ("fit.json", "calibration.json")],
        source=[fit.DIGEST(p) for p in (data.MANIFEST, data.SHAPES, data.DSM)],
        metric=fit.DIGEST(old.metric.__file__),
        scoring=fit.DIGEST(old.__file__),
        audit=fit.DIGEST(__file__),
    )


def assemble(job):
    area, t = job
    if area == "human":
        return [
            dict(
                id=q["id"],
                panel=area,
                tile=q["tile"],
                input=q["input"],
                g=q["g"],
                changes=q["changes"],
                candidates=q["candidates"],
                **{V[0]: q[V[0]], V[1]: q[aerial.V[1]]},
            )
            for (a, _), q in aerial.drawings().items()
            if a == "human"
        ]
    cfg, w = model.registered()
    rows, x, _ = fit.read(*job)
    scores = model.probabilities(x, w)
    per = np.split(scores, np.cumsum([len(r["options"]) for r in rows])[:-1])
    inputs = {r["id"]: (r, s) for r, s in zip(rows, per, strict=True)}
    bases = data.data.base(*job)
    out = []
    for uid, im, roof, g in data.frames(area, t):
        r, ss = inputs[uid]
        before = bases[uid]["base"]
        if (
            old.run.batch.fingerprint(im, roof, g) != r["input"]
            or r["input"] != bases[uid]["input"]
        ):
            raise ValueError("Registered frame differs")
        opts = r["options"]
        take = model.raw.select(opts, ss, g, cfg["threshold"], cfg["limit"])
        after = model.apply(before, roof, g, opts, ss, take)
        changes = after["missingValleyChanges"]
        aerial.check_additions(before, after, changes, take, roof, g)
        out.append(
            dict(
                id=uid,
                panel=area,
                tile=t,
                input=r["input"],
                g=g,
                changes=changes,
                candidates=[
                    {**q, "score": round(float(s), 6)} for q, s in zip(opts, ss, strict=True)
                ],
                **{V[0]: old.compact(before), V[1]: old.compact(after)},
            )
        )
    return out


@cache
def drawings():
    if json.loads(SEAL.read_bytes()) != {**identity(), "drawings": fit.DIGEST(DRAW)}:
        raise ValueError("Drawings or frozen detector differ")
    return {(r["panel"], r["id"]): r for r in saved(DRAW)}


def seal(workers):
    if SEAL.exists():
        drawings()
        return
    dev = {
        u
        for fn in ("fit.json", "calibration.json")
        for u in json.loads((OUT / fn).read_bytes())["ids"]
    }
    known = aerial.drawings()
    fresh = {r["id"] for block in saved(data.SHAPES).values() for r in block}
    earlier = {u for _, u in known}
    if fresh & earlier or (fresh | earlier) & dev:
        raise ValueError("Reserved roofs overlap")
    with ProcessPoolExecutor(workers, initializer=old.run.train.dev.init) as pool:
        rows = [r for block in pool.map(assemble, jobs()) for r in block]
    ids = {(q["panel"], q["id"]) for q in rows}
    if ids != set(known) | {(data.AREA, u) for u in fresh} or len(ids) != len(rows):
        raise ValueError("Incomplete measured comparison")
    for q in rows:
        key = (q["panel"], q["id"])
        if key in known and q[V[0]] != known[key][V[0]]:
            raise ValueError("Archived baseline changed")
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawings": fit.DIGEST(DRAW)})
    print("Sealed", len(rows), "paired drawings", flush=True)


def grade(job):
    a, t = job
    return old.grade((a, t, None), frozen=drawings(), versions=V, source_files=data.files)


def score(workers):
    with ProcessPoolExecutor(workers, initializer=old.run.train.dev.init) as pool:
        rows = [r for block in pool.map(grade, jobs()) for r in block]
    graphs = drawings()
    scored = {(r["panel"], r["id"]): r for r in rows}
    if len(rows) != len(graphs) or set(scored) != set(graphs):
        raise ValueError("Incomplete scored comparison")
    panels = {}
    for a in AREAS:
        sub = [r for r in rows if r["panel"] == a]
        panel = {v: old.summary(sub, v) for v in V}
        if (
            a != data.AREA
            and panel[V[0]]
            != json.loads((aerial.OUT / "comparison.json").read_bytes())["panels"][a][V[0]]
        ):
            raise ValueError("Archived metrics differ")
        panel.update(
            added=sum(len(r["changes"]) for r in sub),
            gained=sum(len(set(r[V[1]]["matches"]) - set(r[V[0]]["matches"])) for r in sub),
            lost=sum(len(set(r[V[0]]["matches"]) - set(r[V[1]]["matches"])) for r in sub),
        )
        panels[a] = panel
    grouped = {}
    for r in saved(aerial.OUT / "diagnosed-branches.json.gz"):
        grouped.setdefault(r["roof"], []).append(r)
    out = []
    for uid, marked in grouped.items():
        r = scored["confirmation", uid]
        q = graphs["confirmation", uid]
        truth = [z["points"] for z in marked]
        candidates = dict(old.run.old.compare("valley", truth, q["candidates"], q["g"]))
        added = dict(old.run.old.compare("valley", truth, q["changes"], q["g"]))
        for i, k in enumerate(marked):
            j = k["index"]
            out.append(
                dict(
                    group=k["group"],
                    roof=uid,
                    reference=j,
                    metres=k["length"],
                    has_candidate=i in candidates,
                    matched=j in r[V[1]]["matches"],
                    full=j in r[V[1]]["whole"],
                    stroke=q["changes"][added[i]]["id"] if i in added else "",
                    source=q["changes"][added[i]]["evidence"] if i in added else "",
                )
            )
    diagnostic = {
        k: {
            n: sum(int(q[n]) for q in out if q["group"] == k)
            for n in ("has_candidate", "matched", "full")
        }
        for k in ("absent", "skipped")
    }
    with (OUT / "diagnosed-outcomes.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    with (OUT / "per-roof.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "panel",
                "tile",
                "roof",
                "version",
                "marked",
                "full",
                "covered_metres",
                "marked_metres",
                "missed",
                "false",
                "unconfirmed",
                "new_strokes",
            )
        )
        for r in rows:
            for v in V:
                m = r[v]
                w.writerow(
                    (
                        r["panel"],
                        r["tile"],
                        r["id"],
                        v,
                        m["marked"],
                        len(m["whole"]),
                        m["coveredM"],
                        m["markedM"],
                        m["missed"],
                        m["false"],
                        m["unconfirmed"],
                        len(r["changes"]) if v == V[1] else 0,
                    )
                )
    compressed(OUT / "scores.json.gz", rows)
    atomic_json(
        OUT / "comparison.json", dict(panels=panels, diagnosed=diagnostic, seal=fit.DIGEST(SEAL))
    )
    print(
        "Measured comparisons",
        {
            k: (
                [(q[v]["fullValleys"], q[v]["coveredM"], q[v]["missed"], q[v]["false"]) for v in V],
                q["gained"],
            )
            for k, q in panels.items()
        },
        diagnostic,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("seal", "score"))
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    if a.action == "seal":
        seal(a.workers)
    else:
        score(a.workers)
