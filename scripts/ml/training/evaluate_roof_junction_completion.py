"""Pair v44 and v45 on frozen inputs, then open independent line marks for scoring."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from shapely.affinity import scale
from shapely.geometry import Polygon

from .. import roof_junction_completion as model
from ..experiments.roof_benchmark.reviews import face_agreement, line_match_pairs
from ..scene_training import atomic_json
from . import roof_junction_roster as roster
from . import valley_span_metrics as spans
from .evaluate_roof_crests import point_distances
from .evaluate_roof_faces import face_score
from .prepare_parallel_folds import compressed, saved

OUT, WORK = roster.OUT, roster.WORK
old = roster.previous
VERSIONS = (old.NATIVE, "v45 aerial", old.NEW, "v45 aerial and registered heights")
TARGET = "0ead4a2d63f58042"


def manifest():
    return {
        k: model.DIGEST(p)
        for k, p in dict(
            model=model.CARD,
            weights=model.WEIGHTS,
            training=OUT / "training.json",
            trainingCode=OUT_FIT,
            previous=old.OUT / "first-drawing-seal.json",
            previousDrawings=old.OUT / "drawings.json.gz",
            roster=roster.__file__,
            scorer=__file__,
            source=OUT / "source.json",
            footprints=OUT / "footprints.json.gz",
            registration=OUT / "footprint-registration.json.gz",
            heights=OUT / "height-sources.json",
            metres=spans.__file__,
        ).items()
    }


OUT_FIT = Path(__file__).with_name("fit_roof_junction_completion.py")


def draw(job):
    a, t = job
    inputs = {r["id"]: r for r in saved(WORK / f"input-{a}-{t}.json.gz")}
    rows = []
    with roster.area(a) as key:
        data = roster.prior.previous.earlier
        tile = (
            None
            if a == "human"
            else data.tile_surface(t)
            if a in roster.prior.SHEETS
            else roster.prior.previous.tile_surface(a, t)
        )
        for uid, im, roof, g in data.last.previous.frames.roster.frames(key, t):
            r = inputs[uid]
            if old.old.first.old.first.old.run.batch.fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Changed original pixels or footprint")
            surface = data.surface(tile, uid, roof, g) if tile is not None else None
            if a == roster.FRESH:
                base_rgb = old.compact(model.previous.revise(im, roof, g, r[old.old.NATIVE]))
                base_height = old.compact(
                    model.previous.revise(im, roof, g, r[old.old.NEW], surface)
                )
            else:
                base_rgb, base_height = r[old.NATIVE], r[old.NEW]
            rgb = model.revise(im, roof, g, base_rgb)
            height = rgb if surface is None else model.revise(im, roof, g, base_height, surface)
            graph = {
                v: old.compact(layer)
                for v, layer in zip(VERSIONS, (base_rgb, rgb, base_height, height), strict=True)
            }
            rows.append(
                dict(
                    id=uid,
                    panel=a,
                    tile=t,
                    g=g,
                    input=r["input"],
                    changed=[rgb["junctionCompletion"], height["junctionCompletion"]],
                    methods=[rgb["junctionMethod"], height["junctionMethod"]],
                    **graph,
                )
            )
    if len(rows) != len(inputs):
        raise ValueError("Missing source roofs")
    compressed(
        WORK / f"output-{a}-{t}.json.gz", dict(checkpoint=model.DIGEST(model.CARD), rows=rows)
    )


def seal():
    groups = defaultdict(list)
    before = saved(old.OUT / "drawings.json.gz")
    lock = json.loads((old.OUT / "first-drawing-seal.json").read_bytes())
    if model.DIGEST(old.OUT / "drawings.json.gz") != lock["drawings"]:
        raise ValueError("Archived baseline changed")
    for r in before:
        groups[r["panel"], r["tile"]].append(r)
    for t in roster.SHEET.tiles:
        pack = saved(WORK / f"drawing-{roster.FRESH}-{t}.json.gz")
        if pack["checkpoint"] != model.DIGEST(model.previous.previous.CARD):
            raise ValueError("Fresh predecessor has the wrong checkpoint")
        groups[roster.FRESH, t].extend(pack["rows"])
    for (a, t), rows in groups.items():
        compressed(WORK / f"input-{a}-{t}.json.gz", rows)
    with ProcessPoolExecutor(6, initializer=roster.prior.previous.earlier.init) as workers:
        list(workers.map(draw, groups))
    rows = []
    for a, t in groups:
        pack = saved(WORK / f"output-{a}-{t}.json.gz")
        if pack["checkpoint"] != model.DIGEST(model.CARD):
            raise ValueError("Mixed inference versions")
        rows.extend(pack["rows"])
    train = json.loads((OUT / "training.json").read_bytes())
    inherited = json.loads((old.laser.OUT / "fit.json").read_bytes())["ids"]
    fit = set(train["trainingIds"] + train["calibrationIds"] + inherited)
    ids = {r["id"] for r in rows}
    new = {r["id"] for rs in saved(OUT / "footprints.json.gz").values() for r in rs}
    earlier = {r["id"] for r in before}
    if len(ids) != len(rows) or ids & fit or ids != new | earlier or new & earlier:
        raise ValueError("Repeated physical roof")
    with TemporaryDirectory(dir=WORK) as staging:
        path = Path(staging) / "draw.gz"
        compressed(path, rows)
        proof = dict(
            **manifest(), drawings=model.DIGEST(path), priorRoofs=len(earlier), freshRoofs=len(new)
        )
        lock = OUT / "first-drawing-seal.json"
        if lock.is_file() and json.loads(lock.read_bytes()) != proof:
            raise ValueError("Frozen drawings changed")
        path.replace(OUT / "drawings.json.gz")
        atomic_json(lock, proof)
    print("Sealed", len(rows), "roofs", flush=True)


def measure(ref, gr, g, complete):
    out = {}
    marked = {k: (np.asarray(ref[k]).reshape(-1, 2, 2) * g).tolist() for k in model.KINDS}
    for k in model.KINDS:
        pred = [(np.asarray(q["points"]) * g).tolist() for q in gr["lines"] if q["kind"] == k]
        report = spans.measure(marked[k], pred)
        used = {j for i, j in line_match_pairs(marked[k], pred)}
        rest = [p for j, p in enumerate(pred) if j not in used]
        other = [q for c, ss in marked.items() if c != k for q in ss]
        wrong = len(line_match_pairs(other, rest))
        false = len(rest) if complete else wrong
        out[k] = dict(
            marked=report["marked"],
            drawn=len(pred),
            matched=len(used),
            missed=len(marked[k]) - len(used),
            full=len(report["whole"]),
            false=false,
            unconfirmed=len(rest) - false,
            wrongType=wrong,
            markedM=report["markedM"],
            coveredM=report["coveredM"],
            unsupportedM=report["unsupportedM"],
            matches=report["matches"],
        )
    peaks = np.asarray([p["point"] for p in gr["apexes"]]).reshape(-1, 2) * g
    if ref["apex"] is not None:
        truth = np.asarray(ref["apex"]).reshape(-1, 2) * g
        n = len(point_distances(truth, peaks))
        out["apex"] = dict(marked=len(truth), drawn=len(peaks), matched=n, missed=len(truth) - n)
    return out


def score_graph(graph, roof, g, refs, complete, grid):
    report = measure(refs, graph, g, complete)
    shape = old.audit(graph, roof, g)
    if shape["withoutTwoFaces"] or shape["layoutGapM2"] > 0.006:
        raise ValueError(f"Invalid face geometry {shape}")
    fs = [Polygon(f["ring"], f["holes"]) for f in graph["roofFaces"]]
    if grid is not None:
        report["faces"] = face_score(grid, fs, g)
    else:
        truth = [(np.array(p) * g, k) for k in model.KINDS for p in refs[k]]
        cells = face_agreement(
            truth, scale(roof, g, g, origin=(0, 0)), [scale(p, g, g, origin=(0, 0)) for p in fs]
        )
        report["faces"] = dict(
            marked=cells["closed_regions"], matched=cells["matched_at_half_overlap"], drawn=len(fs)
        )
    return report


def grade(job):
    a, t = job
    data = {r["id"]: r for r in saved(WORK / f"sealed-{a}-{t}.json.gz")}
    scores = []
    source_reader = old.old.first.old.first.references
    registered = (
        {r["id"]: r for r in saved(OUT / "footprints.json.gz")[t]} if a == roster.FRESH else {}
    )
    with roster.area(a) as key:
        read = source_reader if a == roster.FRESH else old.old.first.old.first.references
        for uid, im, roof, g, refs, complete, grid in read(key, t):
            r = data[uid]
            if a == roster.FRESH:
                spec = registered[uid]
                outline = Polygon(spec["ring"], spec["holes"])
                # The survey can repeat collinear vertices or start a ring on a different vertex.
                if (
                    g != spec["g"]
                    or not outline.equals(roof)
                    or outline.boundary.hausdorff_distance(roof.boundary) > 1e-8
                    or outline.symmetric_difference(roof).area > 1e-10
                ):
                    raise ValueError(f"Survey footprint changed for {uid}")
                roof = outline
            if r["input"] != old.old.first.old.first.old.run.batch.fingerprint(im, roof, g):
                raise ValueError("Score frame differs from prediction")
            row = dict(
                id=uid,
                panel=a,
                tile=t,
                complete=bool(complete),
                changed=r["changed"],
                methods=r["methods"],
            )
            for before, after in zip(VERSIONS[::2], VERSIONS[1::2], strict=True):
                if before == VERSIONS[2] and r[before] == r[VERSIONS[0]]:
                    row[before] = row[VERSIONS[0]]
                else:
                    row[before] = score_graph(r[before], roof, g, refs, complete, grid)
                row[after] = (
                    row[before]
                    if r[before] == r[after]
                    else score_graph(r[after], roof, g, refs, complete, grid)
                )
            scores.append(row)
    if len(data) != len(scores):
        raise ValueError("Missing reference")
    return scores


def score():
    proof = json.loads((OUT / "first-drawing-seal.json").read_bytes())
    if (
        any(proof[k] != v for k, v in manifest().items())
        or model.DIGEST(OUT / "drawings.json.gz") != proof["drawings"]
    ):
        raise ValueError("Score only the sealed model")
    groups = defaultdict(list)
    for r in saved(OUT / "drawings.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    for (a, t), rows in groups.items():
        compressed(WORK / f"sealed-{a}-{t}.json.gz", rows)
    with ProcessPoolExecutor(6, initializer=roster.prior.previous.earlier.init) as workers:
        scores = [r for rs in workers.map(grade, groups) for r in rs]
    historic = {r["id"]: r for r in saved(old.OUT / "scores.json.gz")}
    for r in scores:
        if r["id"] in historic:
            for version in VERSIONS[::2]:
                v = r[version]["valley"]
                if any(
                    v[k] != historic[r["id"]][version][k]
                    for k in ("coveredM", "matches", "missed", "false", "unconfirmed")
                ):
                    raise ValueError("Historical v44 valley score changed")
    compressed(OUT / "scores.json.gz", scores)
    print("Scored", len(scores), "roofs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["draw", "score"])
    if p.parse_args().stage == "draw":
        seal()
    else:
        score()
