"""Draw the same roofs on the same inputs, seal a new survey sheet, then compare fold geometry."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import roof_simple_valleys as model
from ..scene_training import atomic_json
from . import simple_valley_roster as roster
from .prepare_parallel_folds import compressed, saved

old = roster.previous
OUT, WORK = roster.OUT, roster.WORK
BASE, NATIVE, NEW = old.NEW, "v43 aerial", "v43 aerial and registered heights"
VERSIONS = (BASE, NATIVE, NEW)
ORIGINAL = {
    "human",
    old.roster.FRESH,
    old.former.roster.FRESH,
    old.former.previous.roster.FRESH,
    roster.FRESH,
}
TARGET = "ID_28141EF5-E244-4B8B-A161-CA500F21F99A"


def signature():
    return {
        k: model.DIGEST(p)
        for k, p in dict(
            model=model.CARD,
            training=OUT / "training.json",
            footprint=OUT / "footprints.json.gz",
            source=OUT / "source.json",
            heights=OUT / "height-sources.json",
            registration=OUT / "footprint-registration.json.gz",
            predecessor=old.OUT / "first-drawing-seal.json",
            scorer=__file__,
            surveyScorer=old.first.__file__,
            spanMetric=old.first.old.metric.__file__,
        ).items()
    }


def prepare():
    signed = json.loads((old.OUT / "first-drawing-seal.json").read_bytes())
    if signed["predictions"] != model.DIGEST(old.OUT / "drawings.json.gz"):
        raise ValueError("Historic v42.1 drawings changed")
    by_tile = {}
    for r in saved(old.OUT / "drawings.json.gz"):
        by_tile.setdefault((r["panel"], r["tile"]), []).append(r)
    for (a, t), rows in by_tile.items():
        compressed(WORK / f"old-{a}-{t}.json.gz", rows)


def draw(job):
    a, t = job
    fresh = a == roster.FRESH
    if fresh:
        cache = saved(WORK / f"baseline-{t}.json.gz")
        if cache["model"] != model.DIGEST(model.parent.CARD):
            raise ValueError("Fresh parent changed")
        src = {r["id"]: r for r in cache["rows"]}
        historical = {}
    else:
        src = {r["id"]: r for r in old.inputs(a, t)}
        historical = {r["id"]: r for r in saved(WORK / f"old-{a}-{t}.json.gz")}
    sig = model.DIGEST(model.CARD)
    height_stamp = model.DIGEST(OUT / "height-sources.json")
    target = WORK / f"drawing-{a}-{t}.json.gz"
    if target.is_file():
        pack = saved(target)
        if pack["model"] == sig and pack["heights"] == height_stamp:
            return
    tile = None if a == "human" else roster.tile_surface(t)
    rows = []
    with roster.area(a) as key:
        for uid, im, roof, g in roster.last.previous.frames.roster.frames(key, t):
            r = src[uid]
            if old.first.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Different native aerial or roof")
            v41 = {**r[old.BASE], "jointLayout": r.get("selected", r.get("layout"))}
            v40 = r[old.former.previous.BASE]
            field = None
            if fresh and v41["lines"]:
                field = model.parent.parent.plane.field_model.infer(im, roof, g)
                reference = model.prior.complete(im, roof, g, field, v41, v40)
            else:
                reference = v41 if fresh else historical[uid][BASE]
            if not fresh and (
                historical[uid]["input"] != r["input"] or historical[uid][old.BASE] != r[old.BASE]
            ):
                raise ValueError("Historic predecessor changed")
            native = model.complete(im, roof, g, field, v41, v40, checked=reference)
            surface = None if tile is None else roster.surface(tile, uid, roof, g)
            fused = (
                native
                if surface is None
                else model.complete(im, roof, g, field, v41, v40, surface, checked=reference)
            )
            rows.append(
                dict(
                    id=uid,
                    panel=a,
                    tile=t,
                    g=g,
                    input=r["input"],
                    height=fused.get("heightSource"),
                    changes=fused["valleyChanges"],
                    forks=fused["gableJunctions"],
                    wing=fused.get("wingRepair"),
                    **{
                        k: old.first.old.compact(gr)
                        for k, gr in zip(VERSIONS, (reference, native, fused), strict=True)
                    },
                )
            )
    if len(rows) != len(src):
        raise ValueError("Missing photos")
    compressed(target, dict(model=sig, heights=height_stamp, rows=rows))
    print("Drew", a, t, len(rows), flush=True)


def seal():
    stamp = signature()
    fresh = {r["id"] for b in saved(OUT / "footprints.json.gz").values() for r in b}
    train = json.loads((OUT / "training.json").read_bytes())
    archive = {r["id"]: r for r in saved(old.OUT / "drawings.json.gz")}
    rows = []
    for a, t in roster.jobs():
        packet = saved(WORK / f"drawing-{a}-{t}.json.gz")
        if packet["model"] != stamp["model"] or packet["heights"] != stamp["heights"]:
            raise ValueError("Inconsistent checkpoint or source")
        for r in packet["rows"]:
            if a != roster.FRESH and r[BASE] != archive[r["id"]][BASE]:
                raise ValueError("Changed historic baseline")
            rows.append(r)
    ids = {r["id"] for r in rows}
    if (
        ids != set(archive) | fresh
        or len(ids) != len(rows)
        or len(fresh) != 96
        or fresh & set(archive)
        or ids & set(train["trainingIds"] + train["validationIds"])
    ):
        raise ValueError("Invalid building splits")
    lock = OUT / "first-drawing-seal.json"
    with TemporaryDirectory(dir=WORK) as d:
        path = Path(d) / "predictions.json.gz"
        compressed(path, rows)
        receipt = dict(**stamp, predictions=model.DIGEST(path), roofs=len(rows))
        if lock.exists() and receipt != json.loads(lock.read_bytes()):
            raise ValueError("First fresh test is already locked")
        path.replace(OUT / "drawings.json.gz")
        if not lock.exists():
            atomic_json(lock, receipt)
    print("Sealed", len(rows), "roofs", flush=True)


def verify():
    receipt = json.loads((OUT / "first-drawing-seal.json").read_bytes())
    if receipt != dict(
        **signature(), predictions=model.DIGEST(OUT / "drawings.json.gz"), roofs=receipt["roofs"]
    ):
        raise ValueError("Signed trial differs")


def grade(job):
    a, t = job
    rows = {r["id"]: r for r in saved(WORK / f"sealed-{a}-{t}.json.gz")}
    with roster.area(a) as key:
        results = old.first.grade((key, t), frozen=rows, versions=VERSIONS)
        for r in results:
            r["panel"] = a
            raw = rows[r["id"]]
            for v in VERSIONS:
                r[v]["structure"].update(
                    old.former.previous.prior.geometry_checks(raw[v], raw["g"])
                )
        if a in ORIGINAL and not any(r["id"] in (TARGET, old.former.CAMBRIDGE) for r in results):
            return results
        for uid, _, _, g, ref, _, _ in old.first.references(key, t):
            r = rows[uid]
            if uid == TARGET:
                detail = {}
                for v in VERSIONS:
                    pp, mm, lines = old.former.line_audit(ref, r[v], "valley", g)
                    detail[v] = []
                    for i, q in enumerate(ref["valley"]):
                        metrics = old.first.old.metric.measure([(np.asarray(q) * g).tolist()], pp)
                        trace = lines[mm[i]] if i in mm else None
                        detail[v].append(
                            dict(
                                reference=i,
                                matched=i in mm,
                                full=(
                                    i in mm
                                    and bool(
                                        old.first.old.metric.measure(
                                            [(np.asarray(q) * g).tolist()], [pp[mm[i]]]
                                        )["whole"]
                                    )
                                ),
                                markedM=metrics["markedM"],
                                coveredM=metrics["coveredM"],
                                drawnM=None
                                if trace is None
                                else float(np.linalg.norm(np.diff(trace["points"], axis=0)) * g),
                            )
                        )
                atomic_json(OUT / "28141ef5.json", detail)
            if uid == old.former.CAMBRIDGE:
                spans = old.former.cambridge(
                    ref, {old.former.BASE: r[NEW], old.former.NEW: r[BASE], "bends": []}, g
                )
                atomic_json(
                    OUT / "cambridge.json",
                    {
                        v: spans["versions"][key]
                        for v, key in ((NEW, old.former.BASE), (BASE, old.former.NEW))
                    },
                )
            if a not in ORIGINAL:
                cuts = {}
                for v in VERSIONS:
                    p, m, ls = old.former.line_audit(ref, r[v], "valley", g)
                    cuts[v] = [
                        dict(id=q["id"], p=pp)
                        for j, (q, pp) in enumerate(zip(ls, p, strict=True))
                        if j not in m.values()
                    ]
                next(x for x in results if x["id"] == uid)["falseLines"] = cuts
    return results


def summarize(rs):
    past = {r["id"]: r for r in saved(old.OUT / "scores.json.gz")}
    for r in rs:
        if r["id"] in past and r[BASE] != past[r["id"]][BASE]:
            raise ValueError("Historic scored baseline changed")
    blocks = {
        "Mooroolbark human edits": [r for r in rs if r["panel"] == "human"],
        "Original 691 surveys": [r for r in rs if r["panel"] not in ORIGINAL],
        "Earlier 288 surveys": [r for r in rs if r["panel"] in ORIGINAL - {"human", roster.FRESH}],
        "Fresh 96 surveys": [r for r in rs if r["panel"] == roster.FRESH],
        "28141EF5": [r for r in rs if r["id"] == TARGET],
        "29 Cambridge Road": [r for r in rs if r["id"] == old.former.CAMBRIDGE],
    }
    atomic_json(
        OUT / "comparison.json",
        {
            n: dict(roofs=len(rows), **{v: old.first.totals(rows, v) for v in VERSIONS})
            for n, rows in blocks.items()
        },
    )
    by_id = {r["id"]: r for r in rs}
    eight = []
    for q in json.loads((old.OUT / "eight-valleys.json").read_bytes()):
        r = by_id[q["roof"]]
        eight.append(
            dict(
                roof=q["roof"],
                reference=q["reference"],
                lengthM=q["lengthM"],
                **{
                    v: dict(
                        matched=q["reference"] in r[v]["valley"]["matches"],
                        full=q["reference"] in r[v]["valley"]["whole"],
                    )
                    for v in VERSIONS
                },
            )
        )
    atomic_json(OUT / "eight-valleys.json", eight)
    ledger = []
    with (old.OUT / "remaining-new-false-valleys.csv").open() as f:
        for q in csv.DictReader(f):
            if q["panel"] in ORIGINAL:
                continue
            r = by_id[q["roof"]]["falseLines"]
            b = r[BASE]
            idx = next(i for i, line in enumerate(b) if line["id"] == q["v41_line_id"])
            out = {"roof": q["roof"], "priorLine": b[idx]["id"]}
            for v in (NATIVE, NEW):
                new = r[v]
                match = dict(
                    old.former.line_match_pairs(
                        [line["p"] for line in b], [line["p"] for line in new]
                    )
                )
                # A shortened or relabelled line cannot hide a still-false replacement.
                out[v] = (
                    new[match[idx]]["id"]
                    if idx in match
                    else next((line["id"] for line in new if line["id"] == b[idx]["id"]), None)
                )
            ledger.append(out)
    if len(eight) != 8 or len(ledger) != 29:
        raise ValueError("Historical groups differ")
    atomic_json(OUT / "29-valley-audit.json", ledger)
    for r in rs:
        r.pop("falseLines", None)
    compressed(OUT / "scores.json.gz", rs)
    print(
        "Confirmed",
        len(rs),
        "roofs.",
        sum(q[NEW]["matched"] for q in eight),
        "retained;",
        sum(q[NEW] is None for q in ledger),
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
        with ProcessPoolExecutor(args.workers, initializer=roster.init) as pool:
            list(pool.map(draw, roster.jobs()))
    elif args.stage == "seal":
        seal()
    else:
        verify()
        buckets = {}
        for r in saved(OUT / "drawings.json.gz"):
            buckets.setdefault((r["panel"], r["tile"]), []).append(r)
        for (a, t), rows in buckets.items():
            compressed(WORK / f"sealed-{a}-{t}.json.gz", rows)
        with ProcessPoolExecutor(args.workers, initializer=roster.init) as pool:
            results = [r for part in pool.map(grade, roster.jobs()) for r in part]
        summarize(results)
