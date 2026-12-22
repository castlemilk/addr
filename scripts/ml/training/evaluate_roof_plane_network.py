"""Freeze both drawings on identical inputs; judge full roof faces and typed folds afterwards."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely import union_all
from shapely.affinity import scale
from shapely.geometry import LineString, Polygon

from .. import roof_plane_network as model
from ..scene_training import atomic_json
from . import fit_roof_plane_network as fit
from . import roof_plane_roster as roster
from .prepare_parallel_folds import compressed, saved

old = roster.previous.old
first = old.run.old.first
BEFORE, AFTER = "v37.1", "v38"
RGB = ("v37 aerial", "v38 aerial")
DRAW, SEAL, SCORE = [
    roster.OUT / name for name in ("drawings.json.gz", "drawing-seal.json", "scores.json.gz")
]


def tasks():
    return [job for area in roster.PANELS for job in roster.jobs(area)]


def archive():
    grouped = {}
    for (a, u), r in roster.previous.drawings().items():
        grouped.setdefault((a, r["tile"]), []).append(
            dict(id=u, input=r["input"], measured=r[BEFORE])
        )
    for (a, t), rows in grouped.items():
        compressed(roster.WORK / f"archived-{a}-{t}.json.gz", rows)


def subset_versions(area):
    return (BEFORE, AFTER, *RGB) if area == roster.FRESH else (BEFORE, AFTER)


def draw(job):
    area, t = job
    fresh = area == roster.FRESH
    if fresh:
        doc = saved(roster.WORK / f"parent-{t}.json.gz")
        if doc["parent"] != fit.digest(roster.measured.CARD) or doc["aerial"] != fit.digest(
            roster.aerial.CARD
        ):
            raise ValueError("Previous checkpoint changed")
        base = {r["id"]: r for r in doc["rows"]}
    else:
        base = {r["id"]: r for r in saved(roster.WORK / f"archived-{area}-{t}.json.gz")}
    if area != "human":
        height, cell, ties = roster.surface(area, t)
    out = []
    for uid, photo, roof, g in roster.frames(area, t):
        parent = base[uid]
        signed = old.run.batch.fingerprint(photo, roof, g)
        if signed != parent["input"]:
            raise ValueError("Comparison imagery differs")
        field = model.field_model.infer(photo, roof, g)
        surface = (
            None
            if area == "human"
            else (height, roster.prior.grid_origin(ties[uid], roof, g, cell), cell)
        )
        graph = model.predict(photo, roof, g, surface=surface, field=field)
        r = dict(
            panel=area,
            tile=t,
            id=uid,
            g=g,
            input=signed,
            layout=graph["layout"],
            source=graph["source"],
        )
        r[BEFORE], r[AFTER] = parent["measured"], old.compact(graph)
        if fresh:
            r[RGB[0]] = parent["aerial"]
            r[RGB[1]] = old.compact(model.predict(photo, roof, g, field=field))
        out.append(r)
    if set(q["id"] for q in out) != set(base):
        raise ValueError(f"Incomplete roof comparison in {job}")
    compressed(
        roster.WORK / f"paired-{area}-{t}.json.gz",
        dict(checkpoint=fit.digest(model.CARD), rows=out),
    )
    print("Paired", area, t, len(out), flush=True)


def identity():
    model.registered()
    return dict(
        checkpoint=fit.digest(model.CARD),
        parent=fit.digest(roster.previous.SEAL),
        original=fit.digest(roster.MANIFEST),
        footprints=fit.digest(roster.SHAPES),
        heights=fit.digest(roster.HEIGHTS),
        training=fit.digest(roster.OUT / "training.json"),
        metric=fit.digest(old.metric.__file__),
    )


def seal():
    lines = []
    for a, t in tasks():
        d = saved(roster.WORK / f"paired-{a}-{t}.json.gz")
        if d["checkpoint"] != fit.digest(model.CARD):
            raise ValueError("A different model produced this tile")
        lines += d["rows"]
    expect = {u for _, u in roster.previous.drawings()} | {
        r["id"] for b in saved(roster.SHAPES).values() for r in b
    }
    train = json.loads((roster.OUT / "training.json").read_bytes())
    ids = {r["id"] for r in lines}
    if (
        ids != expect
        or len(lines) != len(ids)
        or ids & set(train["trainIds"] + train["validationIds"])
    ):
        raise ValueError("Duplicated, missing or non-independent evaluation roof")
    compressed(DRAW, lines)
    atomic_json(SEAL, {**identity(), "drawings": fit.digest(DRAW), "roofs": len(lines)})
    print("Sealed", len(lines), "buildings before scoring", flush=True)


def references(area, t):
    if area == "human":
        status = {obj["id"]: done for _, _, obj, _, done, _ in old.human_cases(Path("data"))}
        for uid, im, roof, g, refs in old.run.human.references((area, t, "")):
            yield uid, im, roof, g, refs, status[uid], None
        return
    folder, manifest, shapes = roster.files(area)
    spec = json.loads(manifest.read_bytes())["tiles"][t]
    ids = {q["id"]: q for q in saved(shapes)[t]}
    for uid, im, roof, g, shift, tri in fit.labels.crests.registered_roofs(folder, t, spec):
        if uid not in ids:
            continue
        q = ids[uid]
        if not Polygon(q["ring"], q["holes"]).equals(roof) or q["g"] != g:
            raise ValueError("Reference outline differs from the frozen input")
        yield (
            uid,
            im,
            roof,
            g,
            fit.labels.swiss_lines(tri, g, shift),
            True,
            first.reference_grid(im, roof, g, shift, tri),
        )


def structural_audit(graph, roof, g):
    fs = {f["id"]: Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]}
    borders = {k: f.boundary.buffer(0.025 / g) for k, f in fs.items()}
    fails = 0
    for q in graph["lines"]:
        a = q.get("faces") or []
        line = LineString(q["points"])
        if (
            len(set(a)) != 2
            or len(a) != 2
            or any(
                k not in fs or line.intersection(borders[k]).length < 0.99 * line.length for k in a
            )
        ):
            fails += 1
    gap = union_all(list(fs.values())).symmetric_difference(roof).area * g * g
    return dict(lines=len(graph["lines"]), withoutTwoFaces=fails, layoutGapM2=round(gap, 4))


def grade(job, *, frozen=None, versions=None):
    a, t = job
    # All panels were frozen together. Read only this tile of the sealed set in each worker.
    if frozen is None:
        frozen = {r["id"]: r for r in saved(roster.WORK / f"sealed-{a}-{t}.json.gz")}
    out = []
    for uid, im, roof, g, refs, complete, grid in references(a, t):
        row = frozen[uid]
        if old.run.batch.fingerprint(im, roof, g) != row["input"]:
            raise ValueError("Wrong survey registration")
        item = dict(panel=a, tile=t, id=uid, complete=bool(complete))
        for v in versions or subset_versions(a):
            graph = row[v]
            geom = first.measure_folds(refs, graph, g, complete)
            for kind in ("ridge", "hip", "valley"):
                truth = (np.asarray(refs[kind]).reshape(-1, 2, 2) * g).tolist()
                pred = [
                    (np.asarray(q["points"]) * g).tolist()
                    for q in graph["lines"]
                    if q["kind"] == kind
                ]
                spans = old.metric.measure(truth, pred)
                geom[kind].update(
                    whole=spans["whole"],
                    matches=spans["matches"],
                    unsupportedM=spans["unsupportedM"],
                )
            faces = first.ref_faces(graph)
            if grid is None:
                h = [(np.array(p) * g, k) for k in ("ridge", "hip", "valley") for p in refs[k]]
                f = first.face_agreement(
                    h,
                    scale(roof, g, g, origin=(0, 0)),
                    [scale(p, g, g, origin=(0, 0)) for p in faces],
                )
                geom["faces"] = dict(
                    marked=f["closed_regions"],
                    matched=f["matched_at_half_overlap"],
                    drawn=len(faces),
                )
            else:
                geom["faces"] = first.face_score(grid, faces, g)
            geom["structure"] = structural_audit(graph, roof, g)
            item[v] = geom
        out.append(item)
    if len(out) != len(frozen):
        raise ValueError("Missing roof references")
    print("Scored", a, t, len(out), flush=True)
    return out


def totals(rows, v):
    result = {}
    for k in ("ridge", "hip", "valley", "apex", "faces", "structure"):
        records = [r[v][k] for r in rows if k in r[v]]
        keys = sorted(set().union(*(d.keys() for d in records)))
        result[k] = {
            key: round(sum(d.get(key) or 0 for d in records), 3)
            for key in keys
            if key not in ("whole", "matches", "precise", "errorsM")
            and any(isinstance(d.get(key), (int, float)) for d in records)
        }
        if k in ("ridge", "hip", "valley"):
            result[k]["full"] = sum(len(d["whole"]) for d in records)
    return result


def score(workers):
    spec = json.loads(SEAL.read_bytes())
    if spec != {**identity(), "drawings": fit.digest(DRAW), "roofs": spec["roofs"]}:
        raise ValueError("Frozen paired predictions changed")
    tiles = {}
    for r in saved(DRAW):
        tiles.setdefault((r["panel"], r["tile"]), []).append(r)
    for (a, t), rows in tiles.items():
        compressed(roster.WORK / f"sealed-{a}-{t}.json.gz", rows)
    with ProcessPoolExecutor(workers, initializer=old.run.train.dev.init) as pool:
        records = [r for group in pool.map(grade, tasks()) for r in group]
    compressed(SCORE, records)
    result = {}
    for a in roster.PANELS:
        rows = [r for r in records if r["panel"] == a]
        result[a] = dict(roofs=len(rows), **{v: totals(rows, v) for v in subset_versions(a)})
    targets = saved(roster.prior.roster.OUT / "diagnosed-branches.json.gz")
    original = {r["id"]: r for r in records if r["panel"] == "confirmation"}
    for group in sorted({q["group"] for q in targets}):
        tally = dict(both=0, gained=0, lost=0, neither=0)
        for q in targets:
            if q["group"] != group:
                continue
            row = original[q["roof"]]
            b, c = (q["index"] in row[v]["valley"]["matches"] for v in (BEFORE, AFTER))
            tally["both" if b and c else "lost" if b else "gained" if c else "neither"] += 1
        result.setdefault("diagnosed", {})[group] = tally
    atomic_json(roster.OUT / "comparison.json", result)
    with (roster.OUT / "per-roof.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "panel",
                "tile",
                "roof",
                "version",
                "feature",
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
            for v in subset_versions(r["panel"]):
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
                                d.get(x)
                                for x in (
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
    print("Scored independent roofs", len(records), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("archive", "draw", "seal", "score"))
    p.add_argument("--workers", default=7, type=int)
    p.add_argument("--panel", choices=(*roster.PANELS, "earlier", "all"), default="all")
    a = p.parse_args()
    if a.stage == "archive":
        archive()
    elif a.stage == "draw":
        work = [
            j
            for j in tasks()
            if a.panel == "all"
            or (a.panel == "earlier" and j[0] != roster.FRESH)
            or j[0] == a.panel
        ]
        with ProcessPoolExecutor(a.workers, initializer=old.run.train.dev.init) as pool:
            list(pool.map(draw, work))
    elif a.stage == "seal":
        seal()
    else:
        score(a.workers)
