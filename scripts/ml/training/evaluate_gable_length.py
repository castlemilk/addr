"""Compare the partial-length verifier with v42.1, replay v43 and confirm on a different sheet."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import roof_gable_length as model
from ..scene_training import atomic_json
from . import evaluate_simple_valleys as first
from . import gable_length_roster as roster
from .prepare_parallel_folds import compressed, saved

OUT, WORK = roster.OUT, roster.WORK
OLD, NATIVE, NEW = first.BASE, "v43.1 aerial", "v43.1 aerial and registered heights"
VERSIONS = (OLD, NATIVE, NEW)
EXCLUDE = first.ORIGINAL | {roster.FRESH}


def source(a, t):
    if a in (roster.FRESH, roster.earlier.FRESH):
        folder = WORK if a == roster.FRESH else roster.earlier.WORK
        pack = saved(folder / f"baseline-{t}.json.gz")
        if pack["model"] != model.DIGEST(model.parent.CARD):
            raise ValueError("Invalid ancestral model")
        return pack["rows"]
    return first.old.inputs(a, t)


def prepare():
    first.verify()
    tiles = {}
    for r in saved(first.OUT / "drawings.json.gz"):
        tiles.setdefault((r["panel"], r["tile"]), []).append(r)
    for (a, t), rows in tiles.items():
        compressed(WORK / f"previous-{a}-{t}.json.gz", rows)


def draw(job):
    a, t = job
    src = {r["id"]: r for r in source(a, t)}
    previous = (
        {} if a == roster.FRESH else {r["id"]: r for r in saved(WORK / f"previous-{a}-{t}.json.gz")}
    )
    identity = model.DIGEST(model.CARD)
    dest = WORK / f"drawing-{a}-{t}.json.gz"
    if dest.is_file() and saved(dest)["checkpoint"] == identity:
        return
    tile = roster.tile_surface(a, t) if a != "human" else None
    rows = []
    with roster.area(a) as key:
        for uid, photo, roof, g in roster.earlier.last.previous.frames.roster.frames(key, t):
            r = src[uid]
            signed = first.old.first.old.run.batch.fingerprint(photo, roof, g)
            if r["input"] != signed:
                raise ValueError("Changed photo")
            straight = {**r[first.old.BASE], "jointLayout": r.get("selected", r.get("layout"))}
            base = r[first.old.former.previous.BASE]
            surf = None if tile is None else roster.earlier.surface(tile, uid, roof, g)
            if a == roster.FRESH:
                field = (
                    model.parent.parent.plane.field_model.infer(photo, roof, g)
                    if straight["lines"]
                    else None
                )
                before = (
                    model.shape.prior.complete(photo, roof, g, field, straight, base)
                    if straight["lines"]
                    else straight
                )
                native = model.shape.complete(photo, roof, g, field, straight, base, checked=before)
                fused = model.shape.complete(
                    photo, roof, g, field, straight, base, surf, checked=before
                )
            else:
                last = previous[uid]
                if last["input"] != signed:
                    raise ValueError("v43 input changed")
                before = last[OLD]
                native = {
                    **last[first.NATIVE],
                    "gableJunctions": model.shape.drain_forks(last[first.NATIVE]["lines"], g),
                }
                fused = {**last[first.NEW], "gableJunctions": last["forks"]}
            after = model.revise(photo, roof, g, base, straight, before, native)
            measured = (
                after
                if surf is None
                else model.revise(photo, roof, g, base, straight, before, fused, surf)
            )
            layers = (before, after, measured)
            rows.append(
                dict(
                    id=uid,
                    panel=a,
                    tile=t,
                    g=g,
                    input=signed,
                    changes=measured["valleyLengthChanges"],
                    **{
                        v: first.old.first.old.compact(gr)
                        for v, gr in zip(VERSIONS, layers, strict=True)
                    },
                )
            )
    if len(rows) != len(src):
        raise ValueError("Missing packet")
    compressed(dest, dict(checkpoint=identity, rows=rows))
    print("Drew", a, t, len(rows), flush=True)


def signature():
    paths = dict(
        model=model.CARD,
        weights=model.WEIGHTS,
        training=OUT / "training.json",
        source=OUT / "source.json",
        inputs=OUT / "footprints.json.gz",
        heights=OUT / "height-sources.json",
        registration=OUT / "footprint-registration.json.gz",
        first=first.OUT / "first-drawing-seal.json",
        scoring=__file__,
        normalizer=roster.earlier.__file__,
        roster=roster.__file__,
        metric=first.old.first.old.metric.__file__,
    )
    return {k: model.DIGEST(path) for k, path in paths.items()}


def seal():
    sig = signature()
    rows = []
    previous = {r["id"]: r for r in saved(first.OUT / "drawings.json.gz")}
    fresh = {r["id"] for group in saved(OUT / "footprints.json.gz").values() for r in group}
    for a, t in roster.jobs():
        batch = saved(WORK / f"drawing-{a}-{t}.json.gz")
        if batch["checkpoint"] != sig["model"]:
            raise ValueError("Wrong checkpoint in prediction")
        for r in batch["rows"]:
            if a != roster.FRESH and (
                r[OLD] != previous[r["id"]][OLD] or r["input"] != previous[r["id"]]["input"]
            ):
                raise ValueError("Historical baseline differs")
            rows.append(r)
    train = json.loads((OUT / "training.json").read_bytes())
    ids = {r["id"] for r in rows}
    from . import fit_measured_valleys as laser_fit

    inherited = json.loads((laser_fit.OUT / "fit.json").read_bytes())
    if ids & set(inherited["ids"]):
        raise ValueError("A measured-verifier training building entered the evaluation")
    if (
        len(ids) != len(rows)
        or ids != set(previous) | fresh
        or fresh & set(previous)
        or ids & set(train["trainingIds"] + train["validationIds"])
    ):
        raise ValueError("Invalid splits")
    lock = OUT / "first-drawing-seal.json"
    with TemporaryDirectory(dir=WORK) as folder:
        p = Path(folder) / "frozen.gz"
        compressed(p, rows)
        receipt = dict(**sig, roofs=len(rows), predictions=model.DIGEST(p))
        if lock.exists() and json.loads(lock.read_bytes()) != receipt:
            raise ValueError("First predictions locked")
        p.replace(OUT / "drawings.json.gz")
        if not lock.exists():
            atomic_json(lock, receipt)
    print("Sealed", len(rows), flush=True)


def verify():
    r = json.loads((OUT / "first-drawing-seal.json").read_bytes())
    if r != dict(
        **signature(), predictions=model.DIGEST(OUT / "drawings.json.gz"), roofs=r["roofs"]
    ):
        raise ValueError("Sealed predictions are different")


def grade(job):
    a, t = job
    rows = {r["id"]: r for r in saved(WORK / f"sealed-{a}-{t}.json.gz")}
    with roster.area(a) as key:
        scores = first.old.first.grade((key, t), frozen=rows, versions=VERSIONS)
        by_id = {r["id"]: r for r in scores}
        for row in scores:
            row["panel"] = a
            r = rows[row["id"]]
            for v in VERSIONS:
                row[v]["structure"].update(
                    first.old.former.previous.prior.geometry_checks(r[v], r["g"])
                )
        if a not in EXCLUDE:
            for uid, _, _, g, refs, _, _ in first.old.first.references(key, t):
                false = {}
                for v in VERSIONS:
                    p, m, ls = first.old.former.line_audit(refs, rows[uid][v], "valley", g)
                    false[v] = [
                        (q["id"], pp)
                        for j, (q, pp) in enumerate(zip(ls, p, strict=True))
                        if j not in m.values()
                    ]
                by_id[uid]["falseBranches"] = false
                if uid == first.TARGET:
                    detail = {}
                    for v in VERSIONS:
                        p, m, _ = first.old.former.line_audit(refs, rows[uid][v], "valley", g)
                        details = []
                        for i, q in enumerate(refs["valley"]):
                            truth = [(np.asarray(q) * g).tolist()]
                            all_span = first.old.first.old.metric.measure(truth, p)
                            details.append(
                                dict(
                                    reference=i,
                                    lengthM=all_span["markedM"],
                                    coveredM=all_span["coveredM"],
                                    matched=i in m,
                                    full=i in m
                                    and bool(
                                        first.old.first.old.metric.measure(truth, [p[m[i]]])[
                                            "whole"
                                        ]
                                    ),
                                )
                            )
                        detail[v] = details
                    atomic_json(OUT / "28141ef5.json", detail)
    return scores


def summarize(rows):
    last = {r["id"]: r for r in saved(first.OUT / "scores.json.gz")}
    for r in rows:
        if r["id"] in last and r[OLD] != last[r["id"]][OLD]:
            raise ValueError("Historical v42.1 scoring changed")
    groups = {
        "Mooroolbark human edits": [r for r in rows if r["panel"] == "human"],
        "Original 691 surveys": [r for r in rows if r["panel"] not in EXCLUDE],
        "Earlier 288 surveys": [
            r for r in rows if r["panel"] in first.ORIGINAL - {"human", roster.earlier.FRESH}
        ],
        "First 96 survey roofs": [r for r in rows if r["panel"] == roster.earlier.FRESH],
        "Fresh survey roofs": [r for r in rows if r["panel"] == roster.FRESH],
        "28141EF5": [r for r in rows if r["id"] == first.TARGET],
        "29 Cambridge Road": [r for r in rows if r["id"] == first.old.former.CAMBRIDGE],
    }
    comp = {
        group: dict(roofs=len(rs), **{v: first.old.first.totals(rs, v) for v in VERSIONS})
        for group, rs in groups.items()
    }
    atomic_json(OUT / "comparison.json", comp)
    by_id = {r["id"]: r for r in rows}
    eight = []
    for b in json.loads((first.OUT / "eight-valleys.json").read_bytes()):
        r = by_id[b["roof"]]
        i = b["reference"]
        eight.append(
            dict(
                roof=r["id"],
                reference=i,
                **{
                    v: dict(
                        matched=i in r[v]["valley"]["matches"], full=i in r[v]["valley"]["whole"]
                    )
                    for v in VERSIONS
                },
            )
        )
    ledger = []
    for b in json.loads((first.OUT / "29-valley-audit.json").read_bytes()):
        r = by_id[b["roof"]]["falseBranches"]
        baseline = r[OLD]
        i = next(j for j, (uid, _) in enumerate(baseline) if uid == b["priorLine"])
        rec = dict(roof=b["roof"], priorLine=b["priorLine"])
        for v in (NATIVE, NEW):
            other = r[v]
            paired = dict(
                first.old.former.line_match_pairs([p for _, p in baseline], [p for _, p in other])
            )
            rec[v] = (
                other[paired[i]][0]
                if i in paired
                else next((uid for uid, _ in other if uid == b["priorLine"]), None)
            )
        ledger.append(rec)
    atomic_json(OUT / "eight-valleys.json", eight)
    atomic_json(OUT / "29-valley-audit.json", ledger)
    for r in rows:
        r.pop("falseBranches", None)
    compressed(OUT / "scores.json.gz", rows)
    with (OUT / "per-roof.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "panel",
                "roof",
                "model",
                "marked valleys",
                "missed",
                "confirmed false",
                "full",
                "covered metres",
                "marked metres",
            ]
        )
        for r in rows:
            for v in VERSIONS:
                s = r[v]["valley"]
                w.writerow(
                    [
                        r["panel"],
                        r["id"],
                        v,
                        s["marked"],
                        s["missed"],
                        s["contradicted"],
                        len(s["whole"]),
                        s["coveredM"],
                        s["markedM"],
                    ]
                )
    print(
        len(rows),
        "compared",
        sum(v[NEW]["matched"] for v in eight),
        "of eight retained",
        sum(v[NEW] is None for v in ledger),
        "of 29 cleared",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["draw", "seal", "score"])
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    if args.stage == "draw":
        prepare()
        with ProcessPoolExecutor(args.workers, initializer=roster.earlier.init) as pool:
            list(pool.map(draw, roster.jobs()))
    elif args.stage == "seal":
        seal()
    else:
        verify()
        tiles = {}
        for r in saved(OUT / "drawings.json.gz"):
            tiles.setdefault((r["panel"], r["tile"]), []).append(r)
        for (a, t), rows in tiles.items():
            compressed(WORK / f"sealed-{a}-{t}.json.gz", rows)
        with ProcessPoolExecutor(args.workers, initializer=roster.earlier.init) as pool:
            rs = [r for batch in pool.map(grade, roster.jobs()) for r in batch]
        summarize(rs)
