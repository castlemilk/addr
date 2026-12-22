"""Seal paired photographic valley drawings before opening the local edits and fresh roof surveys."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
from shapely.geometry import LineString

from .. import valley_edge_junction as model
from ..scene_training import atomic_json
from . import evaluate_full_line_guard as previous
from . import valley_edge_data as data
from .prepare_parallel_folds import compressed, saved

prior = previous.earlier
V = ("v35.1", "v36")
OUT = data.OUT
DRAW, SEAL = OUT / "drawings.json.gz", OUT / "drawing-seal.json"


def jobs():
    return [
        ("human", "", None),
        *((a, t, None) for a, (_, tiles) in data.roster.AREAS.items() for t in tiles),
    ]


def identity():
    model.registered()
    return dict(
        model=model.digest(model.CARD),
        training=model.digest(OUT / "training.json"),
        baseline=model.digest(model.baseline.CARD),
        localBaseline=model.digest(previous.SEAL),
        sources={a: [model.digest(p) for p in data.roster.files(a)[1:]] for a in data.roster.AREAS},
        metrics=model.digest(prior.metric.__file__),
        evaluation=model.digest(__file__),
    )


def assemble(job):
    area, tile, _ = job
    archived = previous.drawings() if area == "human" else {}
    frames = (
        prior.sources(job)
        if area == "human"
        else ((*r, {}) for r in data.roster.frames(area, tile))
    )
    group = []
    for uid, im, roof, g, _ in frames:
        base, key = prior.run.batch.previous(uid, im, roof, g)
        raw = prior.run.options(uid, im, roof, g, base, key)
        graph = model.baseline.compute(im, roof, g, base, raw)
        after, options = model.compute(im, roof, g, graph, compare=True)
        old, new = prior.compact(graph), prior.compact(after)
        if area == "human" and (
            archived[area, uid]["input"] != key or archived[area, uid][V[0]] != old
        ):
            raise ValueError("The local baseline differs from the signed original")
        if old["apexes"] != new["apexes"] or any(
            [(q["id"], q["points"]) for q in old["lines"] if q["kind"] == k]
            != [(q["id"], q["points"]) for q in new["lines"] if q["kind"] == k]
            for k in ("ridge", "hip")
        ):
            raise ValueError("Unrelated roof structure moved")
        if len({q["id"] for q in new["lines"]}) != len(new["lines"]) or any(
            not roof.buffer(0.035 / g).covers(LineString(q["points"]))
            for q in after["valleyEdgeChanges"]
        ):
            raise ValueError("Invalid new stroke")
        group.append(
            dict(
                id=uid,
                panel=area,
                tile=tile,
                input=key,
                g=g,
                changes=after["valleyEdgeChanges"],
                candidates=[{"points": q["points"]} for q in options],
                **{V[0]: old, V[1]: new},
            )
        )
    print("Drew", area, tile, len(group), flush=True)
    return group


@cache
def drawings():
    if prior.earlier.read(SEAL) != {**identity(), "drawings": model.digest(DRAW)}:
        raise ValueError("Frozen model or paired drawings changed")
    return {(r["panel"], r["id"]): r for r in saved(DRAW)}


def seal(workers):
    if SEAL.exists():
        drawings()
        return
    ids = {
        a: {r["id"] for rows in saved(data.roster.files(a)[2]).values() for r in rows}
        for a in data.roster.AREAS
    }
    development = data.splits()["train"] | data.splits()["validation"]
    history = {uid for _, uid in previous.drawings()}
    used = set()
    for group in ids.values():
        if group & (used | development | history):
            raise ValueError("An evaluation roof was previously used")
        used.update(group)
    with ProcessPoolExecutor(workers, initializer=prior.run.train.dev.init) as pool:
        rows = [r for block in pool.map(assemble, jobs()) for r in block]
    local = {uid for (a, uid) in previous.drawings() if a == "human"}
    planned = {("human", u) for u in local} | {(a, u) for a, users in ids.items() for u in users}
    if {(r["panel"], r["id"]) for r in rows} != planned or len(planned) != len(rows):
        raise ValueError("Paired evaluation differs from the reserved roster")
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawings": model.digest(DRAW)})
    print("Sealed", dict(Counter(r["panel"] for r in rows)), flush=True)


def grade(job):
    r = prior.grade(job, frozen=drawings(), versions=V, source_files=data.roster.files)
    print("Graded", job[:2], len(r), flush=True)
    return r


def score(workers):
    with ProcessPoolExecutor(workers, initializer=prior.run.train.dev.init) as pool:
        rows = [r for group in pool.map(grade, jobs()) for r in group]
    if {(r["panel"], r["id"]) for r in rows} != set(drawings()) or len(rows) != len(drawings()):
        raise ValueError("References and sealed rows disagree")
    panels = {}
    for key, areas in {
        "Mooroolbark": ("human",),
        **{a: (a,) for a in data.roster.AREAS},
        "fresh": tuple(data.roster.AREAS),
    }.items():
        panel = [r for r in rows if r["panel"] in areas]
        panels[key] = {v: prior.summary(panel, v) for v in V}
        panels[key].update(
            changed=sum(bool(r["changes"]) for r in panel),
            actions=dict(Counter(q["family"] for r in panel for q in r["changes"])),
            missedWithCandidate=sum(r["missedWithCandidate"] for r in panel),
        )
    if (
        panels["Mooroolbark"][V[0]]
        != prior.earlier.read(previous.OUT / "comparison.json")["panels"]["Mooroolbark"][V[0]]
    ):
        raise ValueError("Local baseline no longer reproduces")
    rng = np.random.default_rng(3618)
    samples = []
    keys = ("coveredM", "fullValleys", "missed", "false", "bothEnds")
    for area, (_, tiles) in data.roster.AREAS.items():
        delta = []
        for tile in tiles:
            block = [r for r in rows if r["panel"] == area and r["tile"] == tile]
            a, b = (prior.summary(block, v) for v in V)
            delta.append([b[k] - a[k] for k in keys])
        idx = rng.integers(len(tiles), size=(3000, len(tiles)))
        samples.append(np.array(delta)[idx].sum(1))
    ci = dict(
        zip(keys, np.percentile(sum(samples), [2.5, 97.5], axis=0).T.round(2).tolist(), strict=True)
    )
    compressed(OUT / "scores.json.gz", rows)
    atomic_json(
        OUT / "comparison.json", dict(seal=model.digest(SEAL), panels=panels, tilePaired95=ci)
    )
    with (OUT / "per-roof.csv").open("w") as f:
        keys = (
            "marked",
            "missed",
            "false",
            "unconfirmed",
            "markedM",
            "coveredM",
            "unsupportedM",
            "correctFaces",
            "referenceFaces",
        )
        writer = csv.writer(f)
        writer.writerow(("group", "tile", "roof", "version", *keys, "full", "bothEnds"))
        for r in rows:
            for version in V:
                q = r[version]
                writer.writerow(
                    (
                        r["panel"],
                        r["tile"],
                        r["id"],
                        version,
                        *(q[k] for k in keys),
                        len(q["whole"]),
                        len(q["precise"]),
                    )
                )
    print(panels, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "grade"))
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    (seal if args.stage == "seal" else score)(args.workers)
