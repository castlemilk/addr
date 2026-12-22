"""Freeze the joined roof trial, then confirm it on additional tiles and the previous panels."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

from .. import roof_join_network as model
from ..scene_training import atomic_json
from . import evaluate_roof_plane_network as earlier
from . import roof_join_confirmation as further
from . import roof_plane_roster as roster
from .prepare_parallel_folds import compressed, saved

OUT, WORK = further.OUT, further.WORK
EXTRA = "further"
AFTER = "v38.1"
RGB = "v38.1 aerial"
DIGEST = model.DIGEST


def tasks():
    return [*earlier.tasks(), *((EXTRA, t) for t in further.TILES)]


def versions(area):
    result = (earlier.BEFORE, earlier.AFTER, AFTER)
    return (*result, *earlier.RGB, RGB) if area in (EXTRA, roster.FRESH) else result


@contextmanager
def inputs(area):
    if area != EXTRA:
        yield area
        return
    names = ("OUT", "WORK", "TILES", "MANIFEST", "SHAPES", "HEIGHTS")
    keep = {k: getattr(roster, k) for k in names}
    further.configure()
    try:
        yield roster.FRESH
    finally:
        for k, v in keep.items():
            setattr(roster, k, v)


def draw(job):
    area, t = job
    if area == EXTRA:
        doc = saved(WORK / f"parent-{t}.json.gz")
        if (doc["parent"], doc["aerial"]) != (
            DIGEST(model.measured.CARD),
            DIGEST(model.aerial.CARD),
        ):
            raise ValueError("New comparison baseline differs")
        bases = {
            r["id"]: {
                earlier.BEFORE: r["measured"],
                earlier.RGB[0]: r["aerial"],
                "input": r["input"],
            }
            for r in doc["rows"]
        }
    else:
        bases = {r["id"]: r for r in saved(roster.WORK / f"sealed-{area}-{t}.json.gz")}
    records = []
    with inputs(area) as a:
        if a != "human":
            z, cell, ties = roster.surface(a, t)
        for uid, im, roof, g in roster.frames(a, t):
            base = bases[uid]
            sig = earlier.old.run.batch.fingerprint(im, roof, g)
            if base["input"] != sig:
                raise ValueError("Changed input photograph")
            field = model.plane.field_model.infer(im, roof, g)
            item = dict(panel=area, tile=t, id=uid, g=g, input=sig)
            modes = [(earlier.BEFORE, earlier.AFTER, AFTER, a != "human")]
            if area in (EXTRA, roster.FRESH):
                modes.append((*earlier.RGB, RGB, False))
            for pv, sv, v, use_height in modes:
                surface = (
                    (z, roster.prior.grid_origin(ties[uid], roof, g, cell), cell)
                    if use_height
                    else None
                )
                full = model.plane.predict(im, roof, g, surface=surface, field=field)
                previous = earlier.old.compact(full)
                if sv in base and previous != base[sv]:
                    raise ValueError("Earlier plane prediction differs from sealed layer")
                graph = model.choose(im, roof, g, base[pv], full, field)
                item.update(
                    {
                        pv: base[pv],
                        sv: previous,
                        v: earlier.old.compact(graph),
                        v + " layout": graph["layout"],
                        v + " seams": graph.get("visibleSeams", []),
                        v + " source": graph["source"],
                    }
                )
            records.append(item)
    if len(records) != len(bases):
        raise ValueError("Missing roof")
    compressed(
        WORK / f"paired-{area}-{t}.json.gz", dict(checkpoint=DIGEST(model.CARD), rows=records)
    )
    print("Paired", area, t, len(records), flush=True)


def seal():
    rows = []
    for a, t in tasks():
        doc = saved(WORK / f"paired-{a}-{t}.json.gz")
        if doc["checkpoint"] != DIGEST(model.CARD):
            raise ValueError("Mismatched joined-surface weights")
        rows.extend(doc["rows"])
    old = {r["id"] for r in saved(earlier.DRAW)}
    fresh = {r["id"] for block in saved(OUT / "footprints.json.gz").values() for r in block}
    trained = json.loads((OUT / "training.json").read_bytes())
    ids = {r["id"] for r in rows}
    if (
        len(ids) != len(rows)
        or old & fresh
        or old | fresh != ids
        or ids & set(trained["trainIds"] + trained["validationIds"])
    ):
        raise ValueError("Physical building split overlap")
    compressed(OUT / "drawings.json.gz", rows)
    atomic_json(
        OUT / "drawing-seal.json",
        dict(
            checkpoint=DIGEST(model.CARD),
            drawings=DIGEST(OUT / "drawings.json.gz"),
            training=DIGEST(OUT / "training.json"),
            earlier=DIGEST(earlier.SEAL),
            fresh=DIGEST(OUT / "footprints.json.gz"),
            metric=DIGEST(earlier.old.metric.__file__),
            grading=DIGEST(earlier.__file__),
            roofs=len(rows),
            further=len(fresh),
        ),
    )
    print(
        "Sealed",
        len(rows),
        "buildings including",
        len(fresh),
        "further roofs before scoring",
        flush=True,
    )


def grade(job):
    area, t = job
    rows = {r["id"]: r for r in saved(WORK / f"frozen-{area}-{t}.json.gz")}
    with inputs(area) as a:
        result = earlier.grade((a, t), frozen=rows, versions=versions(area))
    return [{**r, "panel": area} for r in result]


def score(workers):
    f = json.loads((OUT / "drawing-seal.json").read_bytes())
    if any(
        f[k] != DIGEST(path)
        for k, path in (
            ("checkpoint", model.CARD),
            ("drawings", OUT / "drawings.json.gz"),
            ("fresh", OUT / "footprints.json.gz"),
            ("grading", earlier.__file__),
        )
    ):
        raise ValueError("Frozen scoring bundle differs")
    tiles = {}
    for r in saved(OUT / "drawings.json.gz"):
        tiles.setdefault((r["panel"], r["tile"]), []).append(r)
    for (area, t), rows in tiles.items():
        compressed(WORK / f"frozen-{area}-{t}.json.gz", rows)
    with ProcessPoolExecutor(workers, initializer=earlier.old.run.train.dev.init) as pool:
        records = [r for block in pool.map(grade, tasks()) for r in block]
    compressed(OUT / "scores.json.gz", records)
    report = {}
    for a in (*roster.PANELS, EXTRA):
        group = [r for r in records if r["panel"] == a]
        report[a] = dict(roofs=len(group), **{v: earlier.totals(group, v) for v in versions(a)})
    with (OUT / "per-roof.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "panel",
                "tile",
                "roof",
                "version",
                "kind",
                "marked",
                "matched",
                "drawn",
                "missed",
                "false",
                "unconfirmed",
                "full lines",
                "covered metres",
                "marked metres",
            ]
        )
        for r in records:
            for v in versions(r["panel"]):
                for k in ("ridge", "hip", "valley", "apex", "faces"):
                    d = r[v].get(k, {})
                    w.writerow(
                        [
                            r["panel"],
                            r["tile"],
                            r["id"],
                            v,
                            k,
                            *[
                                d.get(s)
                                for s in (
                                    "marked",
                                    "matched",
                                    "drawn",
                                    "missed",
                                    "contradicted",
                                    "unconfirmed",
                                )
                            ],
                            len(d["whole"]) if "whole" in d else None,
                            d.get("coveredM"),
                            d.get("markedM"),
                        ]
                    )
    original = {r["id"]: r for r in records if r["panel"] == "confirmation"}
    targets = saved(roster.prior.roster.OUT / "diagnosed-branches.json.gz")
    for key in ("absent", "skipped"):
        tally = dict(both=0, gained=0, lost=0, neither=0)
        for q in targets:
            if q["group"] == key:
                r = original[q["roof"]]
                b, c = (q["index"] in r[v]["valley"]["matches"] for v in (earlier.BEFORE, AFTER))
                tally["both" if b and c else "lost" if b else "gained" if c else "neither"] += 1
        report.setdefault("diagnosed", {})[key] = tally
    atomic_json(OUT / "comparison.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("draw", "seal", "score"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.stage == "draw":
        with ProcessPoolExecutor(a.workers, initializer=earlier.old.run.train.dev.init) as pool:
            list(pool.map(draw, tasks()))
    elif a.stage == "seal":
        seal()
    else:
        score(a.workers)
