"""Compare the protected drawing with both frozen baselines and a new northern survey sheet."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np

from .. import valley_full_line_guard as guard
from ..scene_training import atomic_json
from . import evaluate_full_valley_lines as earlier
from . import full_line_guard_roster as north
from .prepare_parallel_folds import compressed, saved

OUT = north.OUT
V = (earlier.BEFORE, earlier.AFTER, "v35.1")
DRAW, SEAL = OUT / "drawings.json.gz", OUT / "drawing-seal.json"


def sources(a):
    return (north.WORK, north.MANIFEST, north.SHAPES) if a == "confirmation" else earlier.files(a)


def jobs():
    return [*earlier.jobs(), *(("confirmation", tile, None) for tile in north.TILES)]


def identity():
    guard.registered()
    return dict(
        model=earlier.model.earlier.digest(guard.CARD),
        first=earlier.model.earlier.digest(earlier.SEAL),
        areas=[earlier.model.earlier.digest(p) for p in (north.MANIFEST, north.SHAPES)],
        training=earlier.model.earlier.digest(OUT / "training.json"),
    )


def assemble(job):
    area, tile, _ = job
    original = earlier.drawings() if area != "confirmation" else {}
    frames = (
        ((*r, {}) for r in north.frames(tile)) if area == "confirmation" else earlier.sources(job)
    )
    out = []
    for uid, im, roof, g, _ in frames:
        base, key = earlier.run.batch.previous(uid, im, roof, g)
        raw = earlier.run.options(uid, im, roof, g, base, key)
        trial, after, options = guard.compute(im, roof, g, base, raw, compare=True)
        mid, end = earlier.compact(trial), earlier.compact(after)
        if original and (original[area, uid]["input"] != key or original[area, uid][V[1]] != mid):
            raise ValueError("Replayed v35 drawing differs from the frozen comparison")
        if any(
            not roof.buffer(0.051 / g).covers(guard.parent.LineString(q["points"]))
            for q in after["valleySpanChanges"]
        ):
            raise ValueError("Changed line left the roof")
        if [(q["id"], q["points"]) for q in base["lines"] if q["kind"] != "valley"] != [
            (q["id"], q["points"]) for q in after["lines"] if q["kind"] != "valley"
        ] or base["apexes"] != after["apexes"]:
            raise ValueError("Another fold or apex changed")
        out.append(
            dict(
                id=uid,
                tile=tile,
                panel=area,
                input=key,
                g=g,
                changes=after["valleySpanChanges"],
                candidates=[dict(points=q["points"]) for q in options],
                **{V[0]: earlier.compact(base), V[1]: mid, V[2]: end},
            )
        )
    return out


@cache
def drawings():
    if earlier.earlier.read(SEAL) != {**identity(), "drawing": earlier.model.earlier.digest(DRAW)}:
        raise ValueError("Protected drawings changed")
    return {(r["panel"], r["id"]): r for r in saved(DRAW)}


def seal(workers):
    if SEAL.exists():
        drawings()
        return
    with ProcessPoolExecutor(workers, initializer=earlier.run.train.dev.init) as pool:
        rows = [r for group in pool.map(assemble, jobs()) for r in group]
    eligible = {(r["panel"], r["id"]) for r in rows}
    new = {r["id"] for r in rows if r["panel"] == "confirmation"}
    prior = {uid for _, uid in earlier.roster()} | set(
        earlier.earlier.read(earlier.OUT / "training.json")["trainingIds"]
        + earlier.earlier.read(earlier.OUT / "training.json")["validationIds"]
    )
    all_new = {q["id"] for block in saved(north.SHAPES).values() for q in block}
    if (
        new != all_new
        or new & prior
        or len(rows) != len(eligible)
        or len(rows) != len(new) + len(earlier.roster())
    ):
        raise ValueError("The confirmation roofs are missing or repeated")
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawing": earlier.model.earlier.digest(DRAW)})
    print(Counter(r["panel"] for r in rows), flush=True)


def grade(job):
    return earlier.grade(job, frozen=drawings(), versions=V, source_files=sources)


def score(workers):
    with ProcessPoolExecutor(workers, initializer=earlier.run.train.dev.init) as pool:
        rows = [r for group in pool.map(grade, jobs()) for r in group]
    if {(r["panel"], r["id"]) for r in rows} != set(drawings()) or len(rows) != len(drawings()):
        raise ValueError("Missing paired score")
    panels = {}
    for name, areas in {**earlier.PANELS, "new confirmation": ("confirmation",)}.items():
        group = [r for r in rows if r["panel"] in areas]
        panels[name] = {v: earlier.summary(group, v) for v in V}
        panels[name]["changed"] = sum(bool(r["changes"]) for r in group)
        panels[name]["byAction"] = dict(Counter(q["family"] for r in group for q in r["changes"]))
        panels[name]["missedWithCandidate"] = sum(r["missedWithCandidate"] for r in group)
    old = earlier.earlier.read(earlier.OUT / "comparison.json")["panels"]
    for name in old:
        for v in V[:2]:
            if old[name][v] != panels[name][v]:
                raise ValueError("Earlier benchmark did not reproduce")
    cf = [r for r in rows if r["panel"] == "confirmation"]
    tile_totals = []
    for t in north.TILES:
        group = [r for r in cf if r["tile"] == t]
        sums = [earlier.summary(group, v) for v in (V[0], V[-1])]
        tile_totals.append(
            [sums[1][k] - sums[0][k] for k in ("coveredM", "fullValleys", "missed", "false")]
        )
    samples = np.array(tile_totals)[
        np.random.default_rng(35121).integers(len(north.TILES), size=(3000, len(north.TILES)))
    ].sum(axis=1)
    ci = dict(
        zip(
            ("coveredM", "fullValleys", "missed", "false"),
            np.percentile(samples, [2.5, 97.5], axis=0).T.round(3).tolist(),
            strict=True,
        )
    )
    compressed(OUT / "scores.json.gz", rows)
    atomic_json(
        OUT / "comparison.json",
        dict(seal=earlier.model.earlier.digest(SEAL), panels=panels, confirmationDifference95=ci),
    )
    with (OUT / "per-roof.csv").open("w") as f:
        fields = (
            "panel",
            "roof",
            "version",
            "missed",
            "false",
            "unconfirmed",
            "coveredM",
            "markedM",
            "full",
            "bothEnds",
            "correctFaces",
            "referenceFaces",
        )
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            for v in V:
                q = r[v]
                writer.writerow(
                    dict(
                        panel=r["panel"],
                        roof=r["id"],
                        version=v,
                        full=len(q["whole"]),
                        bothEnds=len(q["precise"]),
                        **{k: q[k] for k in fields if k in q and k != "bothEnds"},
                    )
                )
    print(json_summary(panels), flush=True)


def json_summary(panels):
    return {
        n: {
            v: [q[v][k] for k in ("missed", "false", "fullValleys", "coveredM", "correctFaces")]
            for v in V
        }
        for n, q in panels.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "grade"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    (seal if args.stage == "seal" else score)(args.workers)
