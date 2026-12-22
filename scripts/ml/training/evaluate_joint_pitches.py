"""Freeze full before/after layouts, then measure surveyed valleys and human edits."""

import argparse
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from shapely.geometry import Polygon

from .. import roof_joint_pitches as model
from . import evaluate_branch_planes as previous
from . import evaluate_valley_release as release
from . import joint_pitch_sources as source
from . import score_wider_valleys as judge
from .evaluate_valley_layouts import aggregate
from .extra_joint_pitches import ROOT as EXTENSION
from .joint_pitch_sources import FRESH, OUT, WORK
from .train_pitch_meetings import image, initialise_runtime, src
from .validate_valley_geographies import compact, digest, read, write

FROZEN = WORK / "predictions"
PARENT = previous.OUT / "review-data"
FIRST = "ID_6039DD23-79A0-42C7-B744-949569E4CEC3"
SECOND = "ID_0FFB8CC2-0912-4AC0-9545-4F3F5DC8422A"
GREEN = previous.GREEN
LUGANO = previous.LUGANO
PROTECT = (GREEN, "edit-" + GREEN, LUGANO)


def fingerprint():
    card = model.weights()[0]
    return dict(
        parent=source.fingerprint(),
        card=digest(model.MODEL.with_suffix(".json")),
        model=card["sha256"],
        features=card["features"],
        inference=card["inference"],
        collector=digest(Path(source.__file__)),
        drawing=digest(Path(model.layouts.__file__)),
        previous=digest(PARENT / "cases.jsonl.gz"),
        evaluator=digest(Path(__file__)),
    )


def check_inputs(rows):
    ids = {r["id"] for r in rows}
    tiles = {r["tile"] for r in rows}
    sha = {r["image"]["sha256"] for r in rows}
    if len(ids) != len(rows) or len(sha) != len(rows):
        raise ValueError("Duplicate photo or building")
    card = model.weights()[0]
    for role in ("train", "calibration"):
        spec = card[role]
        path = src.OUT / (role + "-annotations.jsonl.gz")
        if digest(path) != spec["source"] or tiles.intersection(spec["tiles"]):
            raise ValueError("Tile leakage or changed source")
        with gzip.open(path) as f:
            if any(z["id"] in ids or z["sha"] in sha for z in map(json.loads, f)):
                raise ValueError("Changed split")


def groups(extended):
    main = read(FRESH / "roster.json")
    source.verify(main)
    if extended:
        rows = read(EXTENSION / "roster.json")
        check_inputs(main + rows)
        return {"extension": rows}
    s = previous.splits()
    prior = read(source.prior.WORK / "roster.json")
    check_inputs(main + prior)
    return dict(
        fresh=main,
        balanced=prior,
        test=s["test"],
        controls=[r for r in s["prior400"] if r["id"] == LUGANO],
    )


def original(part, row, photo):
    name = row["id"] + ".json"
    g = row["metresPerPixel"]
    if part in ("fresh", "extension"):
        root = FRESH if part == "fresh" else EXTENSION
        saved = read(root / "base" / name)
        if saved["sha"] != row["image"]["sha256"]:
            raise ValueError("Mismatched graph")
        return saved["graph"], Polygon(saved["shape"]["ring"], saved["shape"]["holes"]), g
    if part == "balanced":
        raw = read(source.prior.WORK / "graphs" / name)
        if raw["sha"] != row["image"]["sha256"]:
            raise ValueError("Mismatched earlier graph")
        graph = raw["graph"]
        roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
        shape = model.base.planes.base.first.active(roof, graph)
    else:
        graph, shape, g = release.source("test" if part == "test" else "fresh", row, photo)
    b = source.baseline(graph, shape, g, photo)
    return b, shape, g


def draw(job):
    part, row = job
    uid = row["id"]
    photo = image(row)
    b, shape, g = original(part, row, photo)
    h = model.revise(b, photo, shape, g)
    if uid in PROTECT and h != b:
        raise ValueError("Changed protected drawing " + uid)
    joint = h.get("jointPitches")
    info = dict(
        alignment=b.get("planeIntersections", {}).get("alignment"),
        joint=joint,
        shadow=b.get("shadowPlanes"),
        drawn={},
        review={},
        fitted=[],
    )
    changes = []
    if joint:
        info["drawn"] = {v["id"]: v["score"] for v in model.base.planes.base.previous(h)}
        changes = [
            dict(
                kind="photographed valley" if v["kind"] == "valley" else "fitted ridge",
                id=v["id"],
                points=v["points"],
            )
            for v in h["lines"]
        ]
        if h.get("eaveKeypoints") != b.get("eaveKeypoints") or h.get("canopyEave") != b.get(
            "canopyEave"
        ):
            raise ValueError("Changed boundary")
        write(WORK / "layouts" / (uid + ".json"), dict(before=b, after=h))
    dest = FROZEN / (uid + ".json")
    write(
        dest,
        dict(
            id=uid,
            part=part,
            g=g,
            sha=row["image"]["sha256"],
            before=compact(b),
            after=compact(h),
            info=info,
            changes=changes,
            boundary=b.get("canopyEave"),
            ring=b.get("eaveKeypoints", {}).get("ring")
            if b.get("eaveKeypoints", {}).get("applied")
            else None,
        ),
    )
    return uid, digest(dest)


def seal_path(extended):
    return FROZEN / ("additional.json" if extended else "seal.json")


def verify_source(extended):
    root = EXTENSION if extended else FRESH
    manifest = OUT / ("extension.json" if extended else "sample.json")
    sample = read(manifest)
    seal = read(root / "seal.json")
    if (
        seal["sample"] != digest(manifest)
        or sample["roster"] != digest(root / "roster.json")
        or sample["model"] != source.fingerprint()
    ):
        raise ValueError("Changed sample")
    if any(digest(root / "base" / (uid + ".json")) != key for uid, key in seal["drawings"].items()):
        raise ValueError("Changed baseline")
    if set(seal["drawings"]) != {r["id"] for r in read(root / "roster.json")}:
        raise ValueError("Missing baseline")
    return digest(root / "seal.json")


def freeze(extended):
    sig = fingerprint()
    baseline = verify_source(extended)
    if extended and sig != read(seal_path(False))["code"]:
        raise ValueError("Model changed after primary evaluation")
    jobs = [(k, r) for k, batch in groups(extended).items() for r in batch]
    FROZEN.mkdir(exist_ok=True)
    hashes = {}
    with ProcessPoolExecutor(4, initializer=initialise_runtime) as pool:
        for i, (uid, key) in enumerate(pool.map(draw, jobs, chunksize=4), 1):
            hashes[uid] = key
            if i % 100 == 0:
                print(i, "drawn", flush=True)
    if (
        sig != fingerprint()
        or len(hashes) != len(jobs)
        or (not extended and (len(jobs) != 813 or set(PROTECT) - set(hashes)))
    ):
        raise ValueError("Changed weights or incomplete batch")
    write(seal_path(extended), dict(code=sig, baseline=baseline, drawings=hashes))
    print(len(hashes), "sealed", flush=True)


def historical(c, pred, signed):
    if (
        c["sha"] != pred["sha"]
        or c["after"]["lines"] != pred["before"]["lines"]
        or c["after"].get("structureHash") != pred["before"].get("structureHash")
    ):
        raise ValueError("Previous checked model differs " + c["id"])
    g = pred["g"]
    if c["id"] in signed:
        labels, complete = signed[c["id"]]
    else:
        labels = dict(valley=(np.array(c["reference"]) * g).tolist(), ridge=[], hip=[])
        complete = True
    c["before"] = c["after"]
    c["after"] = {k: v for k, v in pred["after"].items() if k != "eave"}
    lines = judge.metric_lines([v for v in pred["after"]["lines"] if v["kind"] == "valley"], g)
    c["after"]["score"] = judge.score(labels, lines, complete)
    if c.get("aligned"):
        aligned = c["aligned"]
        translated = {
            k: (np.asarray(v).reshape(-1, 2, 2) + aligned["offset"]).tolist()
            for k, v in labels.items()
        }
        aligned["before"] = aligned["after"]
        aligned["after"] = dict(score=judge.score(translated, lines, complete))
    return c


def bundle(extended):
    root = EXTENSION if extended else FRESH
    seal = read(seal_path(extended))
    if seal["code"] != fingerprint() or seal["baseline"] != verify_source(extended):
        raise ValueError("Changed code or baseline")
    study = read(OUT / ("extension.json" if extended else "sample.json"))
    if any(digest(root / k / "answers.json") != s["answers"] for k, s in study["sources"].items()):
        raise ValueError("Changed survey")
    with gzip.open(PARENT / "cases.jsonl.gz") as f:
        earlier = {c["id"]: c for c in map(json.loads, f)}
    signed = judge.local_answers()
    cases = []
    for part, rows in groups(extended).items():
        for r in rows:
            uid = r["id"]
            path = FROZEN / (uid + ".json")
            if digest(path) != seal["drawings"][uid]:
                raise ValueError("Changed drawing")
            p = read(path)
            if p["sha"] != r["image"]["sha256"] or p["part"] != part:
                raise ValueError("Wrong input")
            if part in ("fresh", "extension"):
                with patch.object(judge, "WORK", root):
                    c = judge.format_case(r, p, {}, {})
            else:
                c = historical(earlier[uid], p, signed)
            left, right = [set(c[arm]["score"]["matchIndices"]) for arm in ("before", "after")]
            ring = p.get("ring") or c.get("fittedRing")
            boundary = c.get("boundary") or p["boundary"]
            c.update(
                fresh=part == "fresh",
                balanced=part == "balanced",
                extension=part == "extension",
                sourceTown=r.get("region"),
                prior400=part == "controls",
                examples=uid in (FIRST, SECOND, *PROTECT),
                confirmation=False,
                screen=False,
                previous=False,
                info=p["info"],
                changes=p["changes"],
                recovered=sorted(right - left),
                lost=sorted(left - right),
                boundary=boundary,
                oldBoundary=boundary,
                beforeRing=ring,
                fittedRing=ring,
                suggestions=[],
                nomination=None,
                crestPair=None,
                roleReviews={},
                layout={},
                newCandidates=[],
                noPair=[],
                withNomination=dict(score=c["after"]["score"]),
            )
            cases.append(c)
    return cases


def score(extended):
    cases = bundle(False)
    if extended:
        cases.extend(bundle(True))
    sets = defaultdict(list)
    index = {}
    for c in cases:
        uid = c["id"]
        if c["fresh"] or c["extension"] or c["balanced"]:
            index[uid] = dict(
                region=c["sourceTown"], sha=c["sha"], extra=c["extension"], prior=c["balanced"]
            )
        if c["fresh"] or c["extension"]:
            group = "fresh" if c["fresh"] else "extension"
            sets[group].append(c)
            sets[group + "-" + (c["before"].get("family") or "other")].append(c)
            sets[group + "-" + c["sourceTown"]].append(c)
            sets["new-total"].append(c)
        elif c["balanced"]:
            sets["balanced"].append(c)
        elif uid != LUGANO:
            sets[c["group"]].append(c)
            if c["group"] == "signed-fold-test":
                sets["registered"].append({**c, **c.get("aligned", {})})
        if uid in (FIRST, SECOND, *PROTECT):
            sets[uid].append(c)
        if c["changes"]:
            print(
                c["name"],
                c["info"]["joint"]["method"],
                c["before"]["score"],
                c["after"]["score"],
                flush=True,
            )
    summary = {
        k: dict(
            **aggregate(group),
            recovered=sum(len(c["recovered"]) for c in group),
            lost=sum(len(c["lost"]) for c in group),
        )
        for k, group in sets.items()
    }
    for k in ["signed-original", "signed-fold-test", "balanced"]:
        old = read(previous.OUT / "checked.json")["groups"][k]["after"]
        if summary[k]["before"] != old:
            raise ValueError("Previous totals differ " + k)
    for k in (FIRST, SECOND, *PROTECT, "fresh", "balanced", "new-total"):
        print(k, summary[k], flush=True)
    path = OUT / "cases.jsonl.gz"
    path.write_bytes(
        gzip.compress(
            "".join(
                json.dumps(c, separators=(",", ":"), allow_nan=False) + "\n" for c in cases
            ).encode(),
            mtime=0,
        )
    )
    write(OUT / "fresh-index.json", index)
    write(
        OUT / "comparison.json",
        dict(
            model=fingerprint(),
            groups=summary,
            seal=digest(seal_path(False)),
            additional=digest(seal_path(True)) if extended else None,
            casesSha256=digest(path),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=["freeze", "score", "both"])
    cli.add_argument("--extension", action="store_true")
    args = cli.parse_args()
    if args.step != "score":
        freeze(args.extension)
    if args.step != "freeze":
        score(args.extension)
