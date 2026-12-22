"""Freeze v40 and the crest recovery model before scoring the new survey sheet."""

import argparse
import hashlib
import inspect
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import roof_crest_repair as model
from ..scene_training import atomic_json
from . import crest_repair_roster as roster
from .prepare_parallel_folds import compressed, saved

OUT, WORK, prior = roster.OUT, roster.WORK, roster.previous
BASE, NEW = prior.NEW, "v41 crest repair"
REVIEW = "v41 gable review proposal"
VERSIONS = (BASE, NEW, REVIEW)
CAMBRIDGE = "37ff5c02f77869d5"


def jobs():
    return prior.jobs() + [(roster.FRESH, t) for t in roster.TILES]


def fresh_parent(t):
    p = WORK / f"v40-{t}.json.gz"
    raw = saved(WORK / f"new-parents-{t}.json.gz")
    if raw["checkpoint"] != model.DIGEST(model.parent.parent.parent.parent.CARD):
        raise ValueError("Wrong registered aerial source")
    archive = {r["id"]: r for r in raw["rows"]}
    rows = []
    with roster.context(roster.FRESH) as a:
        for uid, im, roof, g in roster.frames.roster.frames(a, t):
            r = archive[uid]
            fingerprint = prior.first.old.run.batch.fingerprint(im, roof, g)
            if fingerprint != r["input"]:
                raise ValueError("Fresh image input changed")
            field = model.parent.plane.field_model.infer(im, roof, g)
            earlier = model.parent.parent_drawing(im, roof, g, field, r["previous"], r["graph"])
            base = model.parent.complete(im, roof, g, field, earlier, r["previous"])
            rows.append(
                dict(
                    id=uid,
                    input=fingerprint,
                    g=g,
                    **{
                        prior.BASE: prior.first.old.compact(earlier),
                        BASE: prior.first.old.compact(base),
                    },
                )
            )
    compressed(p, dict(parent=model.DIGEST(model.parent.CARD), rows=rows))
    print("Signed v40", t, len(rows), flush=True)


def candidate_signature():
    functions = (
        model.points,
        model.aligned,
        model.restore,
        model.descriptors,
        model.candidates,
        model.layout_agreement,
    )
    return dict(
        v40=model.DIGEST(model.parent.CARD),
        wings=model.DIGEST(model.wings.__file__),
        features=hashlib.sha256(
            "".join(inspect.getsource(f) for f in functions).encode()
        ).hexdigest(),
    )


def prepare_options(job):
    a, t = job
    if a == roster.FRESH:
        d = saved(WORK / f"v40-{t}.json.gz")
        if d["parent"] != model.DIGEST(model.parent.CARD):
            raise ValueError("Wrong v40")
        inputs = d["rows"]
    else:
        inputs = saved(prior.WORK / f"sealed-{a}-{t}.json.gz")
    path = WORK / f"unscored-options-{a}-{t}.json.gz"
    signature = candidate_signature()
    known = {r["id"]: r for r in inputs}
    if path.is_file():
        stored = saved(path)
        if stored["signature"] == signature and {r["id"]: r["input"] for r in stored["rows"]} == {
            uid: r["input"] for uid, r in known.items()
        }:
            return
    rows = []
    with roster.context(a) as key:
        for uid, im, roof, g in roster.frames.roster.frames(key, t):
            r = known[uid]
            if prior.first.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Unpaired roof")
            field = model.parent.plane.field_model.infer(im, roof, g)
            opts = model.candidates(im, roof, g, field, r[BASE], r[prior.BASE])
            rows.append(
                dict(
                    id=uid,
                    input=r["input"],
                    g=g,
                    options=[
                        [name, prior.first.old.compact(graph), x.tolist(), k.tolist()]
                        for name, graph, x, k in opts
                    ],
                )
            )
    if set(known) != {r["id"] for r in rows}:
        raise ValueError("Missing candidate drawings")
    compressed(path, dict(signature=signature, rows=rows))
    print("Prepared", a, t, len(rows), flush=True)


def draw(job):
    a, t = job
    card, heads = model.registered()
    d = saved(WORK / f"unscored-options-{a}-{t}.json.gz")
    if d["signature"] != candidate_signature():
        raise ValueError("Different wing candidates")
    rows = []
    for r in d["rows"]:
        opts = [
            (name, graph, np.asarray(x), np.array(k, dtype=int))
            for name, graph, x, k in r["options"]
        ]
        graph = model.select_drawing(opts, heads, card["policy"], r["g"])
        result = prior.first.old.compact(graph)
        review = prior.first.old.compact(graph.get("crestReview", graph))
        baseline = opts[0][1]
        rows.append(
            dict(
                id=r["id"],
                panel=a,
                tile=t,
                input=r["input"],
                g=r["g"],
                selected=graph["jointLayout"],
                reviewLayout=graph["crestReview"]["jointLayout"]
                if "crestReview" in graph
                else None,
                geometry={
                    v: prior.geometry_checks(q, r["g"])
                    for v, q in ((BASE, baseline), (NEW, result), (REVIEW, review))
                },
                **{BASE: baseline, NEW: result, REVIEW: review},
            )
        )
    compressed(
        WORK / f"trial-{a}-{t}.json.gz", dict(checkpoint=model.DIGEST(model.CARD), rows=rows)
    )
    print("Drew", a, t, len(rows), flush=True)


def signature():
    return {
        k: model.DIGEST(p)
        for k, p in dict(
            model=model.CARD,
            training=OUT / "training.json",
            source=OUT / "source.json",
            footprints=OUT / "footprints.json.gz",
            parentSeal=prior.OUT / "drawing-seal.json",
            eight=prior.OUT / "valley-audit.json",
            localCandidates=WORK / "unscored-options-human-Mooroolbark.json.gz",
            evaluator=__file__,
            surveyScorer=prior.first.__file__,
            coverageScorer=prior.first.old.metric.__file__,
        ).items()
    }


def seal():
    model.registered()
    previous = {r["id"]: r for r in saved(prior.OUT / "drawings.json.gz")}
    expected = {r["id"] for tile in saved(OUT / "footprints.json.gz").values() for r in tile}
    fit = json.loads((OUT / "training.json").read_bytes())
    rows = []
    for a, t in jobs():
        b = saved(WORK / f"trial-{a}-{t}.json.gz")
        if b["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Predictions used different weights")
        for r in b["rows"]:
            if a != roster.FRESH and (
                r["input"] != previous[r["id"]]["input"] or r[BASE] != previous[r["id"]][BASE]
            ):
                raise ValueError("The historical v40 comparator changed")
            rows.append(r)
    ids = {r["id"] for r in rows}
    if (
        len(ids) != len(rows)
        or ids != expected | set(previous)
        or expected & set(previous)
        or ids & set(fit["trainingIds"] + fit["validationIds"])
    ):
        raise ValueError("Roof roster mismatch")
    from pathlib import Path
    from tempfile import TemporaryDirectory

    first = OUT / "first-drawing-seal.json"
    with TemporaryDirectory(dir=WORK) as directory:
        pending = Path(directory) / "drawings.json.gz"
        compressed(pending, rows)
        receipt = dict(**signature(), roofs=len(rows), predictions=model.DIGEST(pending))
        if first.is_file():
            locked = json.loads(first.read_bytes())
            if any(
                locked[k] != receipt[k] for k in ("model", "predictions", "source", "footprints")
            ):
                raise ValueError("Drawings differ from the frozen first trial")
        pending.replace(OUT / "drawings.json.gz")
        if not first.is_file():
            atomic_json(first, receipt)
        atomic_json(OUT / "drawing-seal.json", receipt)
    print("Frozen", len(rows), "paired drawings", flush=True)


def verify():
    r = json.loads((OUT / "drawing-seal.json").read_bytes())
    if r != dict(
        **signature(), roofs=r["roofs"], predictions=model.DIGEST(OUT / "drawings.json.gz")
    ):
        raise ValueError("The drawing seal does not verify")


def grade(job):
    a, t = job
    frozen = {r["id"]: r for r in saved(WORK / f"sealed-{a}-{t}.json.gz")}
    with roster.context(a) as key:
        scores = prior.first.grade((key, t), frozen=frozen, versions=VERSIONS)
        if a == "human":
            for uid, _, _, g, ref, _, _ in prior.first.references(key, t):
                if uid != CAMBRIDGE:
                    continue
                target = np.asarray(ref["ridge"]) * g
                lens = np.linalg.norm(target[:, 1] - target[:, 0], axis=1)
                audit = dict(referenceLengthsM=lens.round(4).tolist(), gsd=g, kinds={})
                raw = next(
                    r
                    for r in saved(WORK / f"unscored-options-{a}-{t}.json.gz")["rows"]
                    if r["id"] == uid
                )
                bank = []
                for name, graph, _, _ in raw["options"]:
                    raw_spans = prior.first.old.metric.measure(
                        target.tolist(), (model.points(graph, "ridge") * g).tolist()
                    )
                    metrics = prior.first.first.measure_folds(ref, graph, g, False)
                    bank.append(
                        dict(
                            layout=name,
                            ridgeReferences=raw_spans["matches"],
                            matchedApexes=metrics["apex"]["matched"],
                            valleyMatches=metrics["valley"]["matched"],
                        )
                    )
                audit["unfilteredLayouts"] = bank
                for v in VERSIONS:
                    gph = frozen[uid][v]
                    preds = (model.points(gph, "ridge") * g).tolist()
                    spans = prior.first.old.metric.measure(target.tolist(), preds)
                    apex = np.asarray(ref["apex"]) * g
                    gp = model.points(gph, "apex") * g
                    gaps = np.linalg.norm(apex[:, None] - gp, axis=2).min(1, initial=np.inf)
                    audit["kinds"][v] = dict(
                        matched=spans["matches"],
                        full=spans["whole"],
                        material=prior.first.old.metric.measure(target[lens >= 1].tolist(), preds),
                        perRidge=[
                            dict(
                                reference=i,
                                markedM=round(float(lens[i]), 4),
                                matched=i in spans["matches"],
                                full=i in spans["whole"],
                                coveredM=prior.first.old.metric.measure([p.tolist()], preds)[
                                    "coveredM"
                                ],
                            )
                            for i, p in enumerate(target)
                        ],
                        nearestDrawnApexM=[
                            round(float(x), 3) if np.isfinite(x) else None for x in gaps
                        ],
                    )
                atomic_json(OUT / "cambridge-audit.json", audit)
    for r in scores:
        r["panel"] = a
        for v in VERSIONS:
            r[v]["structure"].update(frozen[r["id"]]["geometry"][v])
    return scores


def score(workers):
    verify()
    rows = saved(OUT / "drawings.json.gz")
    groups = {}
    for r in rows:
        groups.setdefault((r["panel"], r["tile"]), []).append(r)
    for (a, t), rs in groups.items():
        compressed(WORK / f"sealed-{a}-{t}.json.gz", rs)
    past = {r["id"]: r for r in saved(prior.OUT / "scores.json.gz")}
    with ProcessPoolExecutor(workers, initializer=prior.first.old.run.train.dev.init) as pool:
        result = [r for group in pool.map(grade, jobs()) for r in group]
    for r in result:
        if r["id"] in past and r[BASE] != past[r["id"]][BASE]:
            raise ValueError("Changed baseline scores")
    compressed(OUT / "scores.json.gz", result)
    panels = {
        "all": result,
        "human": [r for r in result if r["panel"] == "human"],
        "earlier surveys": [r for r in result if r["panel"] not in ("human", roster.FRESH)],
        roster.FRESH: [r for r in result if r["panel"] == roster.FRESH],
        "29 Cambridge Road": [r for r in result if r["id"] == CAMBRIDGE],
    }
    atomic_json(
        OUT / "comparison.json",
        {
            a: dict(roofs=len(rs), **{v: prior.first.totals(rs, v) for v in VERSIONS})
            for a, rs in panels.items()
        },
    )
    by_id = {r["id"]: r for r in result}
    changes = []
    for q in json.loads((prior.OUT / "valley-audit.json").read_bytes())["testChanges"]:
        if q["state"] == "lost":
            row = by_id[q["roof"]]
            d = {
                v: dict(
                    matched=q["reference"] in row[v]["valley"]["matches"],
                    full=q["reference"] in row[v]["valley"]["whole"],
                )
                for v in VERSIONS
            }
            changes.append({**q, **d})
    if len(changes) != 8 or any(r[BASE]["matched"] for r in changes):
        raise ValueError("Unexpected valley identifiers")
    atomic_json(OUT / "eight-valleys.json", changes)
    print("Scored", len(result), "roofs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("parents", "options", "draw", "seal", "score"))
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    if a.stage in ("parents", "options", "draw"):
        with ProcessPoolExecutor(a.workers, initializer=prior.first.old.run.train.dev.init) as pool:
            list(
                pool.map(fresh_parent, roster.TILES)
                if a.stage == "parents"
                else pool.map(prepare_options if a.stage == "options" else draw, jobs())
            )
    elif a.stage == "seal":
        seal()
    else:
        score(a.workers)
