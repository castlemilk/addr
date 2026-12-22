"""Freeze v44 drawings before opening survey creases and compare the public, two-endpoint lines."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from shapely.geometry import LineString

from .. import roof_continuous_valleys as model
from ..scene_training import atomic_json
from . import continuous_valley_roster as roster
from . import evaluate_gable_length as old
from . import evaluate_roof_faces as faces
from . import evaluate_roof_plane_network as network
from . import fit_measured_valleys as laser
from . import valley_span_metrics as spans
from .prepare_parallel_folds import compressed, saved

OUT, WORK = roster.OUT, roster.WORK
NATIVE, NEW = "v44 aerial", "v44 aerial and registered heights"
VERSIONS = (old.NATIVE, NATIVE, old.NEW, NEW)


def prepare():
    old.verify()
    groups = defaultdict(list)
    for r in saved(old.OUT / "drawings.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    fresh_jobs = [(a, t) for a, cfg in roster.SHEETS.items() for t in cfg.tiles]
    with ProcessPoolExecutor(5, initializer=roster.previous.earlier.init) as pool:
        for key, rows in zip(fresh_jobs, pool.map(baseline_rows, fresh_jobs), strict=True):
            groups[key].extend(rows)
    for (a, t), rows in groups.items():
        compressed(WORK / f"input-{a}-{t}.json.gz", rows)
    return sorted(groups)


def baseline_rows(job):
    panel, tile = job
    sheet = roster.SHEETS[panel]
    p = sheet.work / f"drawing-{panel}-{tile}.json.gz"
    if not p.exists():
        with roster.registration(panel):
            old_out, old_work = old.OUT, old.WORK
            try:
                old.OUT, old.WORK = sheet.out, sheet.work
                old.draw(job)
            finally:
                old.OUT, old.WORK = old_out, old_work
    pack = saved(p)
    if pack["checkpoint"] != model.DIGEST(model.previous.CARD):
        raise ValueError("Fresh baseline does not match v43.1")
    return pack["rows"]


def compact(graph):
    return {k: graph[k] for k in ("lines", "roofFaces", "apexes")}


def draw(job):
    a, t = job
    parents = {r["id"]: r for r in saved(WORK / f"input-{a}-{t}.json.gz")}
    rows = []
    with roster.area(a) as key:
        tile = (
            None
            if a == "human"
            else roster.previous.tile_surface(a, t)
            if a not in roster.SHEETS
            else roster.previous.earlier.tile_surface(t)
        )
        for uid, im, roof, g in roster.previous.earlier.last.previous.frames.roster.frames(key, t):
            r = parents[uid]
            if old.first.old.first.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Input changed")
            surface = (
                roster.previous.earlier.surface(tile, uid, roof, g) if tile is not None else None
            )
            rgb = model.revise(im, roof, g, r[old.NATIVE])
            fused = rgb if surface is None else model.revise(im, roof, g, r[old.NEW], surface)
            rows.append(
                dict(
                    id=uid,
                    g=g,
                    panel=a,
                    tile=t,
                    input=r["input"],
                    changes={"aerial": rgb["valleyContinuity"], "fused": fused["valleyContinuity"]},
                    **{
                        old.NATIVE: r[old.NATIVE],
                        old.NEW: r[old.NEW],
                        NATIVE: compact(rgb),
                        NEW: compact(fused),
                    },
                )
            )
    if len(rows) != len(parents):
        raise ValueError("Missing roof")
    compressed(WORK / f"v44-{a}-{t}.json.gz", dict(checkpoint=model.DIGEST(model.CARD), rows=rows))
    return len(rows)


def signature():
    return {
        k: model.DIGEST(p)
        for k, p in dict(
            checkpoint=model.CARD,
            earlier=old.OUT / "first-drawing-seal.json",
            source=OUT / "source.json",
            heights=OUT / "height-sources.json",
            registration=OUT / "footprint-registration.json.gz",
            footprints=OUT / "footprints.json.gz",
            finalSource=roster.SHEETS[roster.FINAL].out / "source.json",
            finalHeights=roster.SHEETS[roster.FINAL].out / "height-sources.json",
            finalRegistration=roster.SHEETS[roster.FINAL].out / "footprint-registration.json.gz",
            finalFootprints=roster.SHEETS[roster.FINAL].out / "footprints.json.gz",
            evaluator=__file__,
            roster=roster.__file__,
            metrics=spans.__file__,
            matching=faces.old.human.__file__,
        ).items()
    }


def freeze(jobs):
    rows = []
    for a, t in jobs:
        p = saved(WORK / f"v44-{a}-{t}.json.gz")
        if p["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Drawing belongs to another checkpoint")
        rows.extend(p["rows"])
    ids = {r["id"] for r in rows}
    fitted = json.loads((old.OUT / "training.json").read_bytes())
    seen = set(fitted["trainingIds"] + fitted["validationIds"]) | set(
        json.loads((laser.OUT / "fit.json").read_bytes())["ids"]
    )
    replay = set(roster.ids(roster.FRESH))
    final = set(roster.ids(roster.FINAL))
    if replay & final:
        raise ValueError("Independent sheets repeat physical roofs")
    new = replay | final
    historical = {r["id"] for r in saved(old.OUT / "drawings.json.gz")}
    if len(rows) != len(ids) or ids & seen or ids != historical | new or historical & new:
        raise ValueError("Test roofs overlap")
    with TemporaryDirectory(dir=WORK) as folder:
        p = Path(folder) / "frozen.gz"
        compressed(p, rows)
        seal = dict(
            **signature(),
            drawings=model.DIGEST(p),
            previousRoofs=len(historical),
            firstSheetRoofs=len(replay),
            freshRoofs=len(final),
        )
        lock = OUT / "first-drawing-seal.json"
        if lock.exists() and seal != json.loads(lock.read_bytes()):
            raise ValueError("Frozen result changed")
        p.replace(OUT / "drawings.json.gz")
        atomic_json(lock, seal)


def audit(graph, roof, g):
    substrate = {**graph, "lines": model.face_edges(graph)}
    report = network.structural_audit(substrate, roof, g)
    for q in graph["lines"]:
        pieces = q.get("faceSpans")
        if not pieces:
            continue
        chord = LineString(q["points"])
        pts = np.array([s["points"] for s in pieces])
        joints = np.r_[pts[:1, 0], pts[:, 1]]
        from shapely.geometry import Point

        if (
            len(q["points"]) != 2
            or np.max(np.linalg.norm(pts[:-1, 1] - pts[1:, 0], axis=1)) * g > 0.002
            or chord.hausdorff_distance(LineString(joints)) * g > 0.002
            or abs(sum(LineString(s).length for s in pts) - chord.length) * g > 0.003
            or any(roof.boundary.distance(Point(x)) * g <= 0.001 for x in joints[1:-1])
        ):
            raise ValueError("Broken valley-to-face correspondence")
    return report


def measure(ref, pred, g, complete):
    truth = [(k, (np.asarray(p) * g).tolist()) for k in ("valley", "ridge", "hip") for p in ref[k]]
    marked = [p for k, p in truth if k == "valley"]
    lines = [(np.asarray(q["points"]) * g).tolist() for q in pred["lines"] if q["kind"] == "valley"]
    strict = faces.old.human.compare(truth, lines, complete)
    metric = spans.measure(marked, lines)
    return dict(
        marked=metric["marked"],
        markedM=metric["markedM"],
        coveredM=metric["coveredM"],
        drawn=metric["drawn"],
        missed=strict["missed"],
        false=strict["confirmedFalsePositives"],
        unconfirmed=strict["unresolved"],
        whole=len(metric["whole"]),
        unsupportedM=metric["unsupportedM"],
        matches=metric["matches"],
    )


def grade(job):
    a, t = job
    out = []
    by_id = {r["id"]: r for r in saved(WORK / f"grade-{a}-{t}.json.gz")}
    baseline_scores = {r["id"]: r for r in saved(WORK / f"previous-scores-{a}-{t}.json.gz")}
    with roster.area(a) as key:
        for uid, im, roof, g, ref, complete, _ in old.first.old.first.references(key, t):
            r = by_id[uid]
            if r["input"] != old.first.old.first.old.run.batch.fingerprint(im, roof, g):
                raise ValueError("Survey frame differs from frozen aerial")
            result = dict(panel=a, tile=t, id=uid, complete=bool(complete), changes=r["changes"])
            for v in VERSIONS:
                gr = r[v]
                vals = measure(ref, gr, g, complete)
                if uid in baseline_scores and v in (old.NEW, old.NATIVE):
                    prior = baseline_scores[uid][v]["valley"]
                    for curr, old_key in [
                        ("missed", "missed"),
                        ("false", "contradicted"),
                        ("whole", "whole"),
                        ("coveredM", "coveredM"),
                        ("matches", "matches"),
                    ]:
                        target = prior[old_key]
                        if curr == "whole":
                            target = len(target)
                        if isinstance(target, float):
                            if abs(vals[curr] - target) < 0.0002:
                                continue
                        if vals[curr] != target:
                            raise ValueError(
                                f"Historical metric changed for {uid} {curr}: {vals[curr]} vs {target}"
                            )
                structure = audit(gr, roof, g)
                result[v] = {
                    **vals,
                    "faceErrors": structure["withoutTwoFaces"],
                    "gapM2": structure["layoutGapM2"],
                }
            if uid == old.first.TARGET:
                marked = [(np.asarray(p) * g).tolist() for p in ref["valley"]]
                result["target"] = {
                    v: [
                        spans.measure(
                            [p],
                            [
                                (np.asarray(q["points"]) * g).tolist()
                                for q in r[v]["lines"]
                                if q["kind"] == "valley"
                            ],
                        )["coveredM"]
                        for p in marked
                    ]
                    for v in VERSIONS
                }
            out.append(result)
    if len(out) != len(by_id):
        raise ValueError("Incomplete scoring")
    return out


def score():
    seal = json.loads((OUT / "first-drawing-seal.json").read_bytes())
    if any(seal[k] != v for k, v in signature().items()) or seal["drawings"] != model.DIGEST(
        OUT / "drawings.json.gz"
    ):
        raise ValueError("Scoring requires matching sealed inputs and code")
    groups, prior = defaultdict(list), defaultdict(list)
    for r in saved(OUT / "drawings.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    for r in saved(old.OUT / "scores.json.gz"):
        prior[r["panel"], r["tile"]].append(r)
    for (a, t), rows in groups.items():
        compressed(WORK / f"grade-{a}-{t}.json.gz", rows)
        compressed(WORK / f"previous-scores-{a}-{t}.json.gz", prior[a, t])
    with ProcessPoolExecutor(5, initializer=roster.previous.earlier.init) as pool:
        rows = [r for batch in pool.map(grade, groups) for r in batch]
    compressed(OUT / "scores.json.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["draw", "score"])
    args = p.parse_args()
    if args.stage == "draw":
        jobs = prepare()
        with ProcessPoolExecutor(5, initializer=roster.previous.earlier.init) as pool:
            print("Drew", sum(pool.map(draw, jobs)), "roofs", flush=True)
        freeze(jobs)
    else:
        score()
