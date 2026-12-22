"""Reconfirm the protected-valley policy on a second independent survey sheet."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import roof_bend_valley_guard as model
from ..scene_training import atomic_json
from . import bend_guard_roster as roster
from . import evaluate_bend_valleys as former
from .prepare_parallel_folds import compressed, saved

OUT, WORK = roster.OUT, roster.WORK
BASE, NEW = former.BASE, "v42.1 protected valleys"
VERSIONS = BASE, NEW
first = former.first


def jobs():
    return former.jobs() + [(roster.FRESH, t) for t in roster.TILES]


def inputs(a, t):
    if a != roster.FRESH:
        return former.inputs(a, t)
    packet = saved(WORK / f"baseline-{t}.json.gz")
    if packet["model"] != model.DIGEST(model.parent.CARD):
        raise ValueError("Unsigned fresh v41")
    return packet["rows"]


def draw(job):
    a, t = job
    source = {r["id"]: r for r in inputs(a, t)}
    rows = []
    with roster.context(a) as key:
        for uid, im, roof, g in roster.previous.frames.roster.frames(key, t):
            r = source[uid]
            if r["input"] != first.old.run.batch.fingerprint(im, roof, g):
                raise ValueError("Unpaired native photo")
            before = r[BASE]
            family = r.get("selected", r.get("layout"))
            trial = before
            if before["lines"]:
                field = model.parent.parent.plane.field_model.infer(im, roof, g)
                trial = model.complete(
                    im, roof, g, field, {**before, "jointLayout": family}, r[former.previous.BASE]
                )
            after = first.old.compact(trial)
            rows.append(
                dict(
                    id=uid,
                    input=r["input"],
                    panel=a,
                    tile=t,
                    g=g,
                    layout=family,
                    bends=trial.get("ridgeBends", []),
                    demoted=trial.get("valleysDemoted", []),
                    **{BASE: before, NEW: after},
                )
            )
    if len(rows) != len(source):
        raise ValueError("Missing native roof")
    compressed(
        WORK / f"trial-{a}-{t}.json.gz", dict(checkpoint=model.DIGEST(model.CARD), rows=rows)
    )


def seal():
    model.registered()
    old = {r["id"]: r for r in saved(former.OUT / "drawings.json.gz")}
    train = json.loads((OUT / "training.json").read_bytes())
    new = {r["id"] for rs in saved(OUT / "footprints.json.gz").values() for r in rs}
    rows = []
    for a, t in jobs():
        d = saved(WORK / f"trial-{a}-{t}.json.gz")
        if d["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Model changed during capture")
        for r in d["rows"]:
            if a != roster.FRESH:
                past = old[r["id"]]
                if past["input"] != r["input"] or r[BASE] != past[BASE]:
                    raise ValueError("Changed v41 input")
            rows.append(r)
    ids = {r["id"] for r in rows}
    if (
        len(new) != 96
        or ids != set(old) | new
        or len(ids) != len(rows)
        or new & set(old)
        or ids & set(train["trainingIds"] + train["validationIds"])
    ):
        raise ValueError("Physical roofs overlap")
    lock = OUT / "first-drawing-seal.json"
    with TemporaryDirectory(dir=WORK) as td:
        pending = Path(td) / "drawings.json.gz"
        compressed(pending, rows)
        receipt = dict(**signature(), predictions=model.DIGEST(pending), roofs=len(rows))
        if lock.exists() and json.loads(lock.read_bytes()) != receipt:
            raise ValueError("First guard test is locked")
        pending.replace(OUT / "drawings.json.gz")
        if not lock.exists():
            atomic_json(lock, receipt)
    print("Sealed", len(rows), "paired drawings", flush=True)


def signature():
    return {
        k: model.DIGEST(p)
        for k, p in dict(
            model=model.CARD,
            previousTrial=former.OUT / "first-drawing-seal.json",
            training=OUT / "training.json",
            footprints=OUT / "footprints.json.gz",
            source=OUT / "source.json",
            scorer=__file__,
            surveyScorer=first.__file__,
            spans=first.old.metric.__file__,
        ).items()
    }


def grade(job):
    a, t = job
    by_id = {r["id"]: r for r in saved(WORK / f"sealed-{a}-{t}.json.gz")}
    historical = {r["id"]: r for r in inputs(a, t)}
    with roster.context(a) as key:
        scores = first.grade((key, t), frozen=by_id, versions=VERSIONS)
        checked = {}
        for uid, _, _, g, ref, done, _ in first.references(key, t):
            r = by_id[uid]
            p41, m41, lines = former.line_audit(ref, r[BASE], "valley", g)
            _, m42, _ = former.line_audit(ref, r[NEW], "valley", g)
            audit = dict(lostReferences=sorted(set(m41) - set(m42)))
            if uid == former.CAMBRIDGE:
                spans = former.cambridge(ref, {**r, former.NEW: r[NEW]}, g)
                spans["versions"][NEW] = spans["versions"].pop(former.NEW)
                human_joint = ref["ridge"][3][1]
                import numpy as np

                spans["jointErrorM"] = min(
                    (
                        float(np.linalg.norm(np.asarray(b["joint"]) - human_joint) * g)
                        for b in r["bends"]
                    ),
                    default=None,
                )
                atomic_json(OUT / "cambridge.json", spans)
            if done:
                p40, m40, _ = former.line_audit(
                    ref, historical[uid][former.previous.BASE], "valley", g
                )
                old = sorted(set(range(len(p40))) - set(m40.values()))
                false = sorted(set(range(len(p41))) - set(m41.values()))
                same = {
                    false[j]
                    for _, j in former.line_match_pairs(
                        [p40[i] for i in old], [p41[j] for j in false]
                    )
                }
                added = set(false) - same
                removed = {j for j, q in enumerate(lines) if q["id"] in r["demoted"]}
                audit.update(
                    addedFalse=len(added),
                    retiredFalse=len(old) - len(same),
                    removedAdded=len(added & removed),
                    removedOlder=len(same & removed),
                    remainingAddedIds=[lines[j]["id"] for j in sorted(added - removed)],
                )
            checked[uid] = audit
    for r in scores:
        row = by_id[r["id"]]
        r.update(panel=a, valleyAudit=checked[r["id"]], bends=row["bends"])
        for v in VERSIONS:
            r[v]["structure"].update(former.previous.prior.geometry_checks(row[v], row["g"]))
    return scores


def score(workers):
    receipt = json.loads((OUT / "first-drawing-seal.json").read_bytes())
    if receipt != dict(
        **signature(), predictions=model.DIGEST(OUT / "drawings.json.gz"), roofs=receipt["roofs"]
    ):
        raise ValueError("Guard predictions have changed")
    groups = {}
    for r in saved(OUT / "drawings.json.gz"):
        groups.setdefault((r["panel"], r["tile"]), []).append(r)
    for (a, t), rs in groups.items():
        compressed(WORK / f"sealed-{a}-{t}.json.gz", rs)
    with ProcessPoolExecutor(workers, initializer=roster.previous.init) as pool:
        rows = [r for batch in pool.map(grade, jobs()) for r in batch]
    old = {r["id"]: r for r in saved(former.OUT / "scores.json.gz")}
    for r in rows:
        if r["id"] in old and r[BASE] != old[r["id"]][BASE]:
            raise ValueError("Different v41 score")
    compressed(OUT / "scores.json.gz", rows)
    panels = {
        "29 Cambridge Road": [r for r in rows if r["id"] == former.CAMBRIDGE],
        "Mooroolbark edits": [r for r in rows if r["panel"] == "human"],
        "original 691 surveys": [
            r
            for r in rows
            if r["panel"]
            not in ("human", roster.FRESH, former.roster.FRESH, former.previous.roster.FRESH)
        ],
        "previous 96 surveys": [r for r in rows if r["panel"] == former.previous.roster.FRESH],
        "first new 96": [r for r in rows if r["panel"] == former.roster.FRESH],
        "fresh 96 surveys": [r for r in rows if r["panel"] == roster.FRESH],
        "all": rows,
    }
    stats = {
        k: dict(
            roofs=len(rs),
            bends=sum(len(r["bends"]) for r in rs),
            **{v: first.totals(rs, v) for v in VERSIONS},
            valleyAudit={
                s: sum(r["valleyAudit"].get(s, 0) for r in rs)
                for s in ("addedFalse", "retiredFalse", "removedAdded", "removedOlder")
            },
        )
        for k, rs in panels.items()
    }
    atomic_json(OUT / "comparison.json", stats)
    by_id = {r["id"]: r for r in rows}
    eight = []
    for q in json.loads((former.previous.OUT / "eight-valleys.json").read_bytes()):
        idx = q["reference"]
        r = by_id[q["roof"]]
        eight.append(
            dict(
                roof=q["roof"],
                reference=idx,
                lengthM=q["lengthM"],
                **{
                    v: dict(
                        matched=idx in r[v]["valley"]["matches"],
                        full=idx in r[v]["valley"]["whole"],
                    )
                    for v in VERSIONS
                },
            )
        )
    if len(eight) != 8 or not all(r[BASE]["matched"] for r in eight):
        raise ValueError("Lost historical identifiers")
    atomic_json(OUT / "eight-valleys.json", eight)
    print(
        "Confirmed",
        len(rows),
        "roofs,",
        sum(r[NEW]["matched"] for r in eight),
        "of eight recovered valleys",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("draw", "seal", "score"))
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    if args.stage == "draw":
        with ProcessPoolExecutor(args.workers, initializer=roster.previous.init) as pool:
            list(pool.map(draw, jobs()))
    elif args.stage == "seal":
        seal()
    else:
        score(args.workers)
