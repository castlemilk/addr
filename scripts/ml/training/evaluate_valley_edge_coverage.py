"""Confirm the higher-recall valley drawing on a third unopened sheet and replay the earlier panels."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
from shapely.geometry import LineString

from .. import valley_edge_coverage as model
from ..scene_training import atomic_json
from . import evaluate_valley_edge_routes as first
from . import valley_edge_confirmation as new
from .prepare_parallel_folds import compressed, saved

V = ("v35.1", "v36.1")
OUT = new.OUT
DRAW, SEAL = OUT / "drawings.json.gz", OUT / "drawing-seal.json"


def files(area):
    return (
        (new.WORK, new.MANIFEST, new.SHAPES)
        if area == "confirmation"
        else first.data.roster.files(area)
    )


def jobs():
    return [*first.jobs(), *(("confirmation", t, None) for t in new.TILES)]


def identity():
    model.registered()
    return dict(
        model=model.first.digest(model.CARD),
        first=model.first.digest(first.SEAL),
        training=model.first.digest(OUT / "training.json"),
        sources=[model.first.digest(p) for p in (new.MANIFEST, new.SHAPES)],
        evaluation=model.first.digest(__file__),
        metric=model.first.digest(first.prior.metric.__file__),
    )


def assemble(job):
    a, t, _ = job
    frames = (
        first.prior.sources(job)
        if a == "human"
        else (
            (*r, {})
            for r in (new.frames(t) if a == "confirmation" else first.data.roster.frames(a, t))
        )
    )
    previous = first.drawings() if a != "confirmation" else {}
    result = []
    for uid, im, roof, g, _ in frames:
        raw, key = first.prior.run.batch.previous(uid, im, roof, g)
        base = model.first.baseline.compute(
            im, roof, g, raw, first.prior.run.options(uid, im, roof, g, raw, key)
        )
        after, opts = model.compute(im, roof, g, base, compare=True)
        old, end = (first.prior.compact(q) for q in (base, after))
        if previous and (previous[a, uid][V[0]] != old or previous[a, uid]["input"] != key):
            raise ValueError("Baseline or registered photo differs from the first comparison")
        if end["apexes"] != old["apexes"] or [
            (q["id"], q["kind"], q["points"]) for q in old["lines"] if q["kind"] != "valley"
        ] != [(q["id"], q["kind"], q["points"]) for q in end["lines"] if q["kind"] != "valley"]:
            raise ValueError("Unrelated roof features changed")
        if len(set(q["id"] for q in end["lines"])) != len(end["lines"]) or any(
            not roof.buffer(0.035 / g).covers(LineString(q["points"]))
            for q in after["valleyEdgeChanges"]
        ):
            raise ValueError("Invalid line geometry")
        result.append(
            dict(
                panel=a,
                tile=t,
                id=uid,
                input=key,
                g=g,
                changes=after["valleyEdgeChanges"],
                candidates=[{"points": q["points"]} for q in opts],
                **{V[0]: old, V[1]: end},
            )
        )
    print("Drew", a, t, len(result), flush=True)
    return result


@cache
def drawings():
    if first.prior.earlier.read(SEAL) != {**identity(), "drawings": model.first.digest(DRAW)}:
        raise ValueError("Frozen coverage drawing changed")
    return {(r["panel"], r["id"]): r for r in saved(DRAW)}


def seal(workers):
    if SEAL.exists():
        drawings()
        return
    former = first.drawings()
    fresh = [q["id"] for block in saved(new.SHAPES).values() for q in block]
    used = (
        {u for _, u in former}
        | {u for _, u in first.previous.drawings()}
        | first.data.splits()["train"]
        | first.data.splits()["validation"]
    )
    if len(set(fresh)) != len(fresh) or set(fresh) & used:
        raise ValueError("Confirmation roof not independent")
    with ProcessPoolExecutor(workers, initializer=first.prior.run.train.dev.init) as pool:
        rows = [r for block in pool.map(assemble, jobs()) for r in block]
    expected = set(former) | {("confirmation", u) for u in fresh}
    if len(expected) != len(rows) or {(r["panel"], r["id"]) for r in rows} != expected:
        raise ValueError("Incomplete comparison")
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawings": model.first.digest(DRAW)})
    print("Sealed", dict(Counter(r["panel"] for r in rows)), flush=True)


def grade(job):
    return first.prior.grade(job, frozen=drawings(), versions=V, source_files=files)


def score(workers):
    with ProcessPoolExecutor(workers, initializer=first.prior.run.train.dev.init) as pool:
        rows = [r for block in pool.map(grade, jobs()) for r in block]
    if {(r["panel"], r["id"]) for r in rows} != set(drawings()) or len(rows) != len(drawings()):
        raise ValueError("Incomplete paired score")
    cohorts = {
        "Mooroolbark": ("human",),
        "first 918": ("northeast", "southeast"),
        "northeast": ("northeast",),
        "southeast": ("southeast",),
        "confirmation": ("confirmation",),
    }
    panels = {}
    for name, areas in cohorts.items():
        sub = [r for r in rows if r["panel"] in areas]
        panels[name] = {v: first.prior.summary(sub, v) for v in V}
        panels[name].update(
            changed=sum(bool(r["changes"]) for r in sub),
            actions=dict(Counter(q["family"] for r in sub for q in r["changes"])),
            missedWithCandidate=sum(r["missedWithCandidate"] for r in sub),
        )
    former = first.prior.earlier.read(first.OUT / "comparison.json")["panels"]
    for k in ("Mooroolbark", "northeast", "southeast"):
        if panels[k][V[0]] != former[k][V[0]]:
            raise ValueError("Previous benchmark changed")
    keys = ("fullValleys", "coveredM", "missed", "false", "bothEnds")
    pairs = []
    for t in new.TILES:
        group = [r for r in rows if r["panel"] == "confirmation" and r["tile"] == t]
        a, b = (first.prior.summary(group, v) for v in V)
        pairs.append([b[k] - a[k] for k in keys])
    rng = np.random.default_rng(36146)
    boot = np.array(pairs)[rng.integers(len(pairs), size=(3000, len(pairs)))].sum(1)
    ci = dict(zip(keys, np.percentile(boot, [2.5, 97.5], axis=0).T.round(2).tolist(), strict=True))
    compressed(OUT / "scores.json.gz", rows)
    atomic_json(
        OUT / "comparison.json",
        dict(panels=panels, confirmationTilePaired95=ci, seal=model.first.digest(SEAL)),
    )
    with (OUT / "per-roof.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "group",
                "tile",
                "roof",
                "version",
                "full",
                "covered_m",
                "marked_m",
                "missed",
                "confirmed_false",
                "unconfirmed",
                "both_ends",
            )
        )
        for r in rows:
            for v in V:
                q = r[v]
                writer.writerow(
                    (
                        r["panel"],
                        r["tile"],
                        r["id"],
                        v,
                        len(q["whole"]),
                        q["coveredM"],
                        q["markedM"],
                        q["missed"],
                        q["false"],
                        q["unconfirmed"],
                        len(q["precise"]),
                    )
                )
    print(panels, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "score"))
    p.add_argument("--workers", type=int, default=9)
    a = p.parse_args()
    (seal if a.stage == "seal" else score)(a.workers)
