"""Seal source-only drawings, then compare their valley lengths and face closures with the references."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from shapely.affinity import scale
from shapely.geometry import Polygon

from .. import valley_full_span as model
from ..evaluate_valleys import human_cases
from ..scene_training import atomic_json
from . import valley_span_metrics as metric
from . import valley_span_roster as source
from .prepare_parallel_folds import compressed, saved

OUT = source.OUT
run, earlier = source.run, source.earlier
BEFORE, LAST, AFTER = "v33.2", "v34.2", "v35"
VERSIONS = (BEFORE, LAST, AFTER)
DRAW, SEAL = OUT / "drawings.json.gz", OUT / "drawing-seal.json"
PANELS = {
    "Mooroolbark": ("human",),
    "previous surveys": ("prior-north", "prior-south", "prior-east"),
    "fresh west": ("fresh-west",),
    "fresh east": ("fresh-east",),
    "fresh surveys": ("fresh-west", "fresh-east"),
}


def files(area):
    domain, name = area.split("-")
    if domain == "fresh":
        return source.files(name)
    if name == "east":
        return earlier.DATA, earlier.MANIFEST, earlier.SHAPES
    return run.source.files(name)


def jobs():
    areas = [*PANELS["previous surveys"], *PANELS["fresh surveys"]]
    return [
        ("human", "", None),
        *((a, t, None) for a in areas for t in earlier.read(files(a)[1])["tiles"]),
    ]


def sources(job):
    area, tile, _ = job
    if area in ("human", "mapped"):
        yield from run.batch.inputs(job)
    else:
        folder, manifest, shapes = files(area)
        for uid, im, roof, g in run.source.source.frames(
            "Bern", tile, folder=folder, manifest=manifest, swiss_shapes=shapes
        ):
            yield uid, im, roof, g, {}


def identity():
    model.registered()
    return dict(
        model=model.earlier.digest(model.CARD),
        baseline=model.field.parent.registered(),
        previous=earlier.guard.registered(),
        previousOptions=run.feature_key(),
        earlierTest=earlier.guard.digest(earlier.SEAL),
        signedAndPrior=earlier.guard.digest(run.SEAL),
        evaluationPlan=earlier.guard.digest(OUT / "evaluation-plan.json"),
        metrics=earlier.guard.digest(metric.__file__),
        newSources={
            a: [earlier.guard.digest(p) for p in source.files(a)[1:]] for a in source.AREAS
        },
    )


def compact(graph):
    return {k: graph[k] for k in ("lines", "roofFaces", "apexes")}


def assemble(job):
    area, tile, _ = job
    cfg, weights = model.registered()
    earlier_cfg, gate = model.policy.registered()
    rows = []
    for uid, im, roof, g, meta in sources(job):
        if roof is None:
            if area != "mapped":
                raise ValueError("Missing reserved survey outline")
            rows.append(
                dict(id=uid, tile=tile, panel=area, **meta, status="outline requires review")
            )
            continue
        base, key = run.batch.previous(uid, im, roof, g)
        raw = run.options(uid, im, roof, g, base, key)
        layer, candidates = model.compute(im, roof, g, base, raw, cfg, weights)
        changes = layer["valleySpanChanges"]
        if [(q["id"], q["kind"], q["points"]) for q in layer["lines"] if q["kind"] != "valley"] != [
            (q["id"], q["kind"], q["points"]) for q in base["lines"] if q["kind"] != "valley"
        ] or layer["apexes"] != base["apexes"]:
            raise ValueError("Another fold type or apex was altered")
        if any(not roof.buffer(0.051 / g).covers(model.LineString(q["points"])) for q in changes):
            raise ValueError("A new valley left the roof or crossed a courtyard")
        if len(layer["lines"]) != len({q["id"] for q in layer["lines"]}):
            raise ValueError("Duplicate fold identity")
        if area == "mapped":

            def tally(graph, metres_per_pixel):
                v = [q for q in graph["lines"] if q["kind"] == "valley"]
                return dict(
                    valleys=len(v),
                    metres=round(
                        sum(model.LineString(q["points"]).length * metres_per_pixel for q in v), 4
                    ),
                    faces=len(graph["roofFaces"]),
                )

            rows.append(
                dict(
                    panel=area,
                    tile=tile,
                    id=uid,
                    **meta,
                    status="drawn",
                    g=g,
                    input=key,
                    changes=changes,
                    **{BEFORE: tally(base, g), AFTER: tally(layer, g)},
                )
            )
            continue
        raw34, _ = model.policy.draw(base, roof, g, raw, gate, earlier_cfg["rules"])
        mid = base if model.earlier.conflict(im, roof, g, raw34) else raw34
        rows.append(
            dict(
                panel=area,
                tile=tile,
                id=uid,
                input=key,
                g=g,
                changes=changes,
                candidates=[
                    {k: q[k] for k in ("family", "old", "points", "score")} for q in candidates
                ],
                **{v: compact(z) for v, z in zip(VERSIONS, (base, mid, layer), strict=True)},
            )
        )
    return rows


def roster():
    ids = {("human", uid) for panel, uid in run.draws() if panel == "human"}
    for area in (*PANELS["previous surveys"], *PANELS["fresh surveys"]):
        grouped = saved(files(area)[2])
        ids.update((area, r["id"]) for z in grouped.values() for r in z)
    return ids


def seal(workers):
    if SEAL.exists():
        drawings()
        return
    with ProcessPoolExecutor(workers, initializer=run.train.dev.init) as pool:
        rows = [r for block in pool.map(assemble, jobs()) for r in block]
    ids = {(r["panel"], r["id"]) for r in rows}
    fresh = {uid for area, uid in ids if area.startswith("fresh")}
    study = earlier.read(OUT / "training.json")
    prior = {uid for area, uid in ids if not area.startswith("fresh")} | set(
        study["trainingIds"] + study["validationIds"]
    )
    prior.update(uid for _, city, uid in run.old.drawings() if city == "Bern")
    prior.update(run.train.previous.draws())
    prior.update(run.train.previous.last.draws())
    if (
        ids != roster()
        or len(ids) != len(rows)
        or fresh & prior
        or len(fresh) != sum(r["panel"].startswith("fresh") for r in rows)
    ):
        raise ValueError("Missing or overlapping roofs in the independent comparison")
    compressed(DRAW, rows)
    atomic_json(SEAL, {**identity(), "drawings": model.earlier.digest(DRAW)})
    print("Sealed drawings", Counter(r["panel"] for r in rows), flush=True)


@cache
def drawings():
    if earlier.read(SEAL) != {**identity(), "drawings": model.earlier.digest(DRAW)}:
        raise ValueError("The sealed comparison changed")
    return {(r["panel"], r["id"]): r for r in saved(DRAW)}


def evaluate(row, roof, refs, complete, *, grid=None, human=None, versions=VERSIONS):
    g = row["g"]
    truth = (np.asarray(refs["valley"]).reshape(-1, 2, 2) * g).tolist()
    out = dict(panel=row["panel"], id=row["id"], tile=row["tile"], changes=row["changes"])
    records = {}
    for v in versions:
        graph = row[v]
        # Hash the graph contents logically. Identical versions share the same measurements.
        key = (
            tuple((q["kind"], model.line_key(q["points"])) for q in graph["lines"]),
            tuple(
                (
                    f["id"],
                    tuple(map(tuple, f["ring"])),
                    tuple(tuple(map(tuple, h)) for h in f["holes"]),
                )
                for f in graph["roofFaces"]
            ),
        )
        if key not in records:
            s = run.old.first.measure_folds(refs, graph, g, complete)["valley"]
            pred = [
                (np.asarray(q["points"]) * g).tolist()
                for q in graph["lines"]
                if q["kind"] == "valley"
            ]
            rest = metric.measure(truth, pred)
            faces = run.old.first.ref_faces(graph)
            if human is None:
                f = run.old.first.face_score(grid, faces, g)
                closed, marked = f["matched"], f["marked"]
            else:
                f = run.old.first.face_agreement(
                    human,
                    scale(roof, xfact=g, yfact=g, origin=(0, 0)),
                    [scale(p, xfact=g, yfact=g, origin=(0, 0)) for p in faces],
                )
                closed, marked = f["matched_at_half_overlap"], f["closed_regions"]
            records[key] = dict(
                missed=s["missed"],
                false=s["contradicted"],
                unconfirmed=s["unconfirmed"],
                coveredM=s["coveredM"],
                markedM=s["markedM"],
                marked=s["marked"],
                matches=rest["matches"],
                whole=rest["whole"],
                precise=rest["precise"],
                unsupportedM=rest["unsupportedM"],
                correctFaces=closed,
                referenceFaces=marked,
            )
        out[v] = records[key]
    missed = [p for i, p in enumerate(refs["valley"]) if i not in out[versions[-1]]["matches"]]
    out["missedWithCandidate"] = len(run.old.compare("valley", missed, row["candidates"], g))
    return out


def grade(job, *, frozen=None, versions=VERSIONS, source_files=files):
    area, tile, _ = job
    frozen = drawings() if frozen is None else frozen
    rows = []
    if area == "human":
        status = {obj["id"]: complete for _, _, obj, _, complete, _ in human_cases(Path("data"))}
        for uid, im, roof, g, truth in run.human.references(("human", "Mooroolbark", "")):
            r = frozen[area, uid]
            if run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("The signed local roof changed")
            h = [(np.array(p) * g, k) for k in ("ridge", "hip", "valley") for p in truth[k]]
            rows.append(evaluate(r, roof, truth, status[uid], human=h, versions=versions))
        return rows
    folder, manifest, shapes = source_files(area)
    ids = {r["id"]: r for r in saved(shapes)[tile]}
    labels = run.old.prior.data.labels
    for uid, im, roof, g, shift, tri in labels.crests.registered_roofs(
        folder, tile, earlier.read(manifest)["tiles"][tile]
    ):
        if uid not in ids:
            continue
        q = ids[uid]
        p = Polygon(q["ring"], q["holes"])
        r = frozen[area, uid]
        if (
            r["tile"] != tile
            or q["g"] != g
            or not p.equals(roof)
            or p.hausdorff_distance(roof) > 1e-9
            or run.batch.fingerprint(im, p, g) != r["input"]
        ):
            raise ValueError("Survey or aerial differs from the model's source")
        rows.append(
            evaluate(
                r,
                p,
                labels.swiss_lines(tri, g, shift),
                True,
                grid=run.old.first.reference_grid(im, p, g, shift, tri),
                versions=versions,
            )
        )
    return rows


def summary(rows, v):
    data = [r[v] for r in rows]
    return dict(
        roofs=len(rows),
        **{
            k: round(sum(q[k] for q in data), 4)
            for k in (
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
        },
        fullValleys=sum(len(q["whole"]) for q in data),
        bothEnds=sum(len(q["precise"]) for q in data),
    )


def area_interval(rows):
    """Resample whole aerial tiles within each new survey sheet, keeping each roof pair together."""
    fields = (
        "missed",
        "false",
        "coveredM",
        "fullValleys",
        "bothEnds",
        "correctFaces",
        "unsupportedM",
    )
    rng = np.random.default_rng(35115)
    draws = np.zeros((3000, len(fields)))
    for area in PANELS["fresh surveys"]:
        tiles = sorted({r["tile"] for r in rows if r["panel"] == area})
        values = []
        for tile in tiles:
            group = [r for r in rows if r["panel"] == area and r["tile"] == tile]
            a, b = [summary(group, v) for v in (BEFORE, AFTER)]
            values.append([b[k] - a[k] for k in fields])
        if not tiles:
            raise ValueError("A reserved survey area is missing")
        draws += np.asarray(values)[rng.integers(len(tiles), size=(len(draws), len(tiles)))].sum(
            axis=1
        )
    return {
        k: np.percentile(draws[:, i], [2.5, 97.5]).round(3).tolist() for i, k in enumerate(fields)
    }


def report(workers):
    with ProcessPoolExecutor(workers, initializer=run.train.dev.init) as pool:
        rows = [r for block in pool.map(grade, jobs()) for r in block]
    if len(rows) != len(drawings()) or {(r["panel"], r["id"]) for r in rows} != set(drawings()):
        raise ValueError("A reserved roof did not receive a score")
    panels = {}
    for name, areas in PANELS.items():
        part = [r for r in rows if r["panel"] in areas]
        panels[name] = {v: summary(part, v) for v in VERSIONS}
        panels[name].update(
            changedRoofs=sum(bool(r["changes"]) for r in part),
            actions=dict(Counter(a["family"] for r in part for a in r["changes"])),
            gained=sum(len(set(r[AFTER]["matches"]) - set(r[BEFORE]["matches"])) for r in part),
            lost=sum(len(set(r[BEFORE]["matches"]) - set(r[AFTER]["matches"])) for r in part),
            missedWithCandidate=sum(r["missedWithCandidate"] for r in part),
        )
        by_action = {}
        for family in model.FAMILIES:
            group = [r for r in part if r["changes"] and r["changes"][0]["family"] == family]
            if group:
                a, b = [summary(group, v) for v in (BEFORE, AFTER)]
                by_action[family] = dict(
                    roofs=len(group),
                    **{
                        k: round(b[k] - a[k], 4)
                        for k in (
                            "missed",
                            "false",
                            "fullValleys",
                            "bothEnds",
                            "coveredM",
                            "unsupportedM",
                            "correctFaces",
                        )
                    },
                )
        panels[name]["changeByAction"] = by_action
    legacy = earlier.read(earlier.OUT / "comparison.json")["panels"]
    for panel, oldpanel in (
        ("Mooroolbark", "Mooroolbark"),
        ("previous surveys", "all three survey areas"),
    ):
        for ver in (BEFORE, LAST):
            for new, old in (
                ("missed", "missed"),
                ("false", "contradicted"),
                ("coveredM", "coveredM"),
                ("correctFaces", "correctFaces"),
                ("bothEnds", "bothEndsWithinHalfMetre"),
            ):
                if panels[panel][ver][new] != legacy[oldpanel][ver][old]:
                    raise ValueError("Historical baseline score changed")
    compressed(OUT / "scores.json.gz", rows)
    atomic_json(
        OUT / "comparison.json",
        dict(seal=model.earlier.digest(SEAL), panels=panels, freshDifference95=area_interval(rows)),
    )
    flat = []
    for r in rows:
        for v in VERSIONS:
            q = r[v]
            flat.append(
                dict(
                    area=r["panel"],
                    roof=r["id"],
                    version=v,
                    **{k: x for k, x in q.items() if not isinstance(x, list)},
                    fullValleys=len(q["whole"]),
                    bothEnds=len(q["precise"]),
                )
            )
    with (OUT / "per-roof.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    print(panels, flush=True)


def mapped(workers):
    from .report_valley_endpoint_drawing import url

    jobs = run.batch.jobs("mapped")
    with ProcessPoolExecutor(workers, initializer=run.train.dev.init) as pool:
        rows = [r for block in pool.map(assemble, jobs) for r in block]
    expected = {(scene, uid, pfi) for _, scene, targets in jobs for uid, _, pfi in targets}
    if len(rows) != len(expected) or {(r["tile"], r["id"], r["pfi"]) for r in rows} != expected:
        raise ValueError("The suburb coverage roster changed")
    compressed(OUT / "mapped-drawings.json.gz", rows)
    ledger = []
    for r in rows:
        a = dict(
            address=r["address"],
            roof=r["id"],
            scene=r["tile"],
            source=r["source"],
            status=r["status"],
            viewer=url(r["tile"], r["id"], "valleyspan"),
        )
        if r["status"] == "drawn":
            a.update(
                action=",".join(c["family"] for c in r["changes"]),
                beforeM=r[BEFORE]["metres"],
                afterM=r[AFTER]["metres"],
                beforeValleys=r[BEFORE]["valleys"],
                afterValleys=r[AFTER]["valleys"],
                beforeFaces=r[BEFORE]["faces"],
                afterFaces=r[AFTER]["faces"],
            )
        ledger.append(a)
    with (OUT / "mooroolbark-addresses.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for q in ledger for k in q)))
        w.writeheader()
        w.writerows(sorted(ledger, key=lambda r: r["address"]))
    drawn = [r for r in rows if r["status"] == "drawn"]
    stats = dict(
        addresses=len(rows),
        drawn=len(drawn),
        changed=sum(bool(r["changes"]) for r in drawn),
        actions=dict(Counter(c["family"] for r in drawn for c in r["changes"])),
        **{
            v: {k: round(sum(r[v][k] for r in drawn), 4) for k in ("metres", "valleys", "faces")}
            for v in (BEFORE, AFTER)
        },
    )
    atomic_json(
        OUT / "mapped-summary.json",
        dict(
            **stats,
            model=identity()["model"],
            drawings=model.earlier.digest(OUT / "mapped-drawings.json.gz"),
        ),
    )
    print(stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "grade", "mapped"))
    cli.add_argument("--workers", type=int, default=6)
    args = cli.parse_args()
    {"seal": seal, "grade": report, "mapped": mapped}[args.stage](args.workers)
