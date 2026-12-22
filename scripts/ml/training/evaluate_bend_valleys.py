"""Freeze v41 and the bend/valley trial on identical photos before opening the new survey."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import roof_bend_valleys as model
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import bend_valley_roster as roster
from .prepare_parallel_folds import compressed, saved

OUT, WORK, previous = roster.OUT, roster.WORK, roster.previous
BASE, NEW = previous.NEW, "v42 ridge bends and valleys"
VERSIONS = (BASE, NEW)
first = previous.prior.first
CAMBRIDGE = previous.CAMBRIDGE


def jobs():
    return previous.jobs() + [(roster.FRESH, t) for t in roster.TILES]


def inputs(a, t):
    if a == roster.FRESH:
        b = saved(WORK / f"baseline-{t}.json.gz")
        if b["model"] != model.DIGEST(model.parent.CARD):
            raise ValueError("Unsigned fresh baseline")
        return b["rows"]
    return [
        r for r in saved(previous.OUT / "drawings.json.gz") if r["panel"] == a and r["tile"] == t
    ]


def draw(job):
    a, t = job
    source = inputs(a, t)
    by_id = {r["id"]: r for r in source}
    signature = model.DIGEST(model.CARD)
    target = WORK / f"trial-{a}-{t}.json.gz"
    rows = []
    with roster.context(a) as key:
        for uid, im, roof, g in roster.frames.roster.frames(key, t):
            r = by_id[uid]
            if r["input"] != first.old.run.batch.fingerprint(im, roof, g):
                raise ValueError("Changed native photo")
            v41 = r[BASE]
            if v41["lines"]:
                field = model.parent.parent.plane.field_model.infer(im, roof, g)
                trial = model.complete(
                    im,
                    roof,
                    g,
                    field,
                    {**v41, "jointLayout": r.get("selected", r.get("layout"))},
                    r[previous.BASE],
                )
            else:
                trial = v41
            v42 = first.old.compact(trial)
            rows.append(
                dict(
                    id=uid,
                    panel=a,
                    tile=t,
                    input=r["input"],
                    g=g,
                    layout=r.get("selected", r.get("layout")),
                    bends=trial.get("ridgeBends", []),
                    demoted=trial.get("valleysDemoted", []),
                    geometry={
                        v: previous.prior.geometry_checks(q, g)
                        for v, q in zip(VERSIONS, (v41, v42), strict=True)
                    },
                    **{BASE: v41, NEW: v42},
                )
            )
    if set(by_id) != {r["id"] for r in rows}:
        raise ValueError("Incomplete paired drawings")
    compressed(target, dict(checkpoint=signature, rows=rows))
    print(
        "Drew",
        a,
        t,
        len(rows),
        sum(len(r["bends"]) for r in rows),
        sum(len(r["demoted"]) for r in rows),
        flush=True,
    )


def signature():
    return {
        k: model.DIGEST(p)
        for k, p in dict(
            checkpoint=model.CARD,
            training=OUT / "training.json",
            source=OUT / "source.json",
            footprints=OUT / "footprints.json.gz",
            parentSeal=previous.OUT / "drawing-seal.json",
            parentModel=model.parent.CARD,
            trialScorer=__file__,
            eight=previous.OUT / "eight-valleys.json",
            scorer=first.__file__,
            lineScorer=first.old.metric.__file__,
        ).items()
    }


def seal():
    model.registered()
    old = {r["id"]: r for r in saved(previous.OUT / "drawings.json.gz")}
    fresh = {r["id"] for batch in saved(OUT / "footprints.json.gz").values() for r in batch}
    training = json.loads((OUT / "training.json").read_bytes())
    rows = []
    for a, t in jobs():
        d = saved(WORK / f"trial-{a}-{t}.json.gz")
        if d["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Changed model at inference")
        for r in d["rows"]:
            if a != roster.FRESH and (
                r["input"] != old[r["id"]]["input"] or r[BASE] != old[r["id"]][BASE]
            ):
                raise ValueError("v41 comparator changed")
            rows.append(r)
    ids = {r["id"] for r in rows}
    if (
        len(ids) != len(rows)
        or ids != set(old) | fresh
        or fresh & set(old)
        or ids & set(training["trainingIds"] + training["validationIds"])
    ):
        raise ValueError("Evaluation and development split mismatch")
    lock = OUT / "first-drawing-seal.json"
    with TemporaryDirectory(dir=WORK) as directory:
        p = Path(directory) / "drawings.json.gz"
        compressed(p, rows)
        receipt = dict(**signature(), predictions=model.DIGEST(p), roofs=len(rows))
        if lock.exists() and json.loads(lock.read_bytes()) != receipt:
            raise ValueError("First paired trial already sealed")
        p.replace(OUT / "drawings.json.gz")
        if not lock.exists():
            atomic_json(lock, receipt)
    print("Sealed", len(rows), "with", len(fresh), "new roofs", flush=True)


def verify():
    d = json.loads((OUT / "first-drawing-seal.json").read_bytes())
    if d != dict(
        **signature(), predictions=model.DIGEST(OUT / "drawings.json.gz"), roofs=d["roofs"]
    ):
        raise ValueError("Invalid seal")


def line_audit(ref, graph, kind, g):
    truth = (np.asarray(ref[kind]).reshape(-1, 2, 2) * g).tolist()
    preds = [q for q in graph["lines"] if q["kind"] == kind]
    pred = [(np.array(q["points"]) * g).tolist() for q in preds]
    return pred, dict(line_match_pairs(truth, pred)), preds


def cambridge(ref, row, g):
    truth = np.asarray(ref["ridge"]) * g
    out = {}
    for version in VERSIONS:
        graph = row[version]
        pred, matches, lines = line_audit(ref, graph, "ridge", g)
        metric = first.old.metric.measure(truth.tolist(), pred)
        lens = np.linalg.norm(truth[:, 1] - truth[:, 0], axis=1)
        details = []
        for i, mark in enumerate(truth):
            if lens[i] < 1:
                continue
            q = lines[matches[i]] if i in matches else None
            details.append(
                dict(
                    reference=i,
                    lengthM=float(lens[i]),
                    matched=q is not None,
                    full=i in metric["whole"],
                    coveredM=first.old.metric.measure([mark.tolist()], pred)["coveredM"],
                    prediction=q["points"] if q else None,
                    drawnM=float(np.linalg.norm(np.diff(q["points"], axis=0)) * g) if q else None,
                )
            )
        out[version] = dict(
            material=first.old.metric.measure(truth[lens >= 1].tolist(), pred), spans=details
        )
    return dict(versions=out, bends=row["bends"], gsd=g)


def grade(job):
    a, t = job
    rows = saved(WORK / f"sealed-{a}-{t}.json.gz")
    by_id = {r["id"]: r for r in rows}
    with roster.context(a) as key:
        scores = first.grade((key, t), frozen=by_id, versions=VERSIONS)
        history = {r["id"]: r for r in inputs(a, t)}
        for uid, _, _, g, ref, done, _ in first.references(key, t):
            r = by_id[uid]
            if uid == CAMBRIDGE:
                atomic_json(OUT / "cambridge.json", cambridge(ref, r, g))
            # Attribute newly drawn wrong valleys and genuine recoveries individually.
            audit = {}
            if done and (r["demoted"] or history[uid][previous.BASE]["lines"] != r[BASE]["lines"]):
                base40 = history[uid][previous.BASE]
                p40, m40, _ = line_audit(ref, base40, "valley", g)
                p41, m41, q41 = line_audit(ref, r[BASE], "valley", g)
                _, m42, _ = line_audit(ref, r[NEW], "valley", g)
                false = set(range(len(q41))) - set(m41.values())
                old_extras = sorted(set(range(len(p40))) - set(m40.values()))
                extras = sorted(false)
                pairs = line_match_pairs([p40[i] for i in old_extras], [p41[j] for j in extras])
                existing = {extras[j] for _, j in pairs}
                removed = {j for j, q in enumerate(q41) if q["id"] in r["demoted"]}
                audit = dict(
                    introducedExtras=len(false - existing),
                    previousExtrasRetired=len(old_extras) - len(existing),
                    introducedExtrasRemoved=len((false - existing) & removed),
                    incumbentExtrasRemoved=len(false & existing & removed),
                    hitsLost=len(set(m41) - set(m42)),
                    addedFalseIds=[q41[j]["id"] for j in sorted(false - existing)],
                    removedFalseIds=[q41[j]["id"] for j in sorted(false & removed)],
                )
            r["audit"] = audit
    for s in scores:
        r = by_id[s["id"]]
        s["panel"] = a
        s["valleyAudit"] = r["audit"]
        s["bends"] = r["bends"]
        for v in VERSIONS:
            s[v]["structure"].update(r["geometry"][v])
    return scores


def score(workers):
    verify()
    groups = {}
    for r in saved(OUT / "drawings.json.gz"):
        groups.setdefault((r["panel"], r["tile"]), []).append(r)
    for (a, t), rs in groups.items():
        compressed(WORK / f"sealed-{a}-{t}.json.gz", rs)
    with ProcessPoolExecutor(workers, initializer=roster.init) as pool:
        result = [r for group in pool.map(grade, jobs()) for r in group]
    past = {r["id"]: r for r in saved(previous.OUT / "scores.json.gz")}
    for r in result:
        if r["id"] in past and past[r["id"]][BASE] != r[BASE]:
            raise ValueError("Previous survey scores changed")
    compressed(OUT / "scores.json.gz", result)
    panels = {
        "29 Cambridge Road": [r for r in result if r["id"] == CAMBRIDGE],
        "Mooroolbark edits": [r for r in result if r["panel"] == "human"],
        "original 691 surveys": [
            r for r in result if r["panel"] not in ("human", roster.FRESH, previous.roster.FRESH)
        ],
        "previous 96 surveys": [r for r in result if r["panel"] == previous.roster.FRESH],
        "fresh 96 surveys": [r for r in result if r["panel"] == roster.FRESH],
        "all": result,
    }
    stats = {
        k: dict(
            roofs=len(rs),
            **{v: first.totals(rs, v) for v in VERSIONS},
            valleyAudit={
                i: sum(r["valleyAudit"].get(i, 0) for r in rs)
                for i in (
                    "introducedExtras",
                    "previousExtrasRetired",
                    "introducedExtrasRemoved",
                    "incumbentExtrasRemoved",
                    "hitsLost",
                )
            },
            bends=sum(len(r["bends"]) for r in rs),
        )
        for k, rs in panels.items()
    }
    atomic_json(OUT / "comparison.json", stats)
    lookup = {r["id"]: r for r in result}
    eight = []
    for q in json.loads((previous.OUT / "eight-valleys.json").read_bytes()):
        row = lookup[q["roof"]]
        idx = q["reference"]
        eight.append(
            dict(
                roof=q["roof"],
                reference=idx,
                lengthM=q["lengthM"],
                **{
                    v: dict(
                        matched=idx in row[v]["valley"]["matches"],
                        full=idx in row[v]["valley"]["whole"],
                    )
                    for v in VERSIONS
                },
            )
        )
    if len(eight) != 8 or not all(q[BASE]["matched"] for q in eight):
        raise ValueError("Bad historical branch identifiers")
    atomic_json(OUT / "eight-valleys.json", eight)
    print(
        "Scored",
        len(result),
        "roofs;",
        sum(r[NEW]["matched"] for r in eight),
        "of eight",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("draw", "seal", "score"))
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    if args.stage == "draw":
        with ProcessPoolExecutor(args.workers, initializer=roster.init) as pool:
            list(pool.map(draw, jobs()))
    elif args.stage == "seal":
        seal()
    else:
        score(args.workers)
