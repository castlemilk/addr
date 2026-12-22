"""Freeze aerial-only connected roof drawings, then compare them with local edits and independent surveys."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from shapely.geometry import Polygon

from .. import connected_pitch_model as model
from ..scene_training import atomic_json
from . import connected_pitch_roster as roster
from . import evaluate_native_valleys as prior
from . import fit_connected_branches as fit
from .prepare_parallel_folds import compressed, saved

OUT, WORK = roster.OUT, roster.WORK
BEFORE, AFTER, STUDY = "v49.1", "v50", "v50 pitched study"
VERSIONS = (BEFORE, AFTER, STUDY)
compact = prior.original.compact
fingerprint = prior.original.base.trial.reference.old.run.batch.fingerprint
judge = prior.original.base.trial.v45
init = prior.original.base.data.init


def baselines(t):
    rows = []
    with roster.area(roster.KEY) as key:
        for uid, im, roof, g in prior.original.base.trial.frames.frames(key, t):
            rows.append(
                dict(
                    id=uid,
                    tile=t,
                    panel=roster.KEY,
                    g=g,
                    input=fingerprint(im, roof, g),
                    graph=compact(model.previous.predict(im, roof, g)),
                )
            )
    compressed(
        WORK / f"baseline-{t}.gz", dict(checkpoint=model.DIGEST(model.previous.CARD), rows=rows)
    )


def tiles():
    return [t for t, rows in saved(OUT / "footprints.json.gz").items() if rows]


def draw(job):
    panel, tile = job
    raw = saved(WORK / f"inputs-{panel}-{tile}.gz")
    entries = {r["id"]: r for r in raw}
    card = model.registered()
    out = []
    with roster.area(panel) as key:
        for uid, im, roof, g in prior.original.base.trial.frames.frames(key, tile):
            r = entries[uid]
            if fingerprint(im, roof, g) != r["input"] or g != r["g"]:
                raise ValueError("Changed roof input")
            options = model.options(im, roof, g, r[BEFORE])
            auto, study = [
                model.decision(im, roof, g, r[BEFORE], options, card, mode)
                for mode in (False, True)
            ]
            out.append(
                {
                    **r,
                    AFTER: compact(auto),
                    STUDY: compact(study),
                    "actions": auto["aerialValleyChanges"],
                    "studyActions": study["aerialValleyChanges"],
                }
            )
    if {r["id"] for r in out} != set(entries):
        raise ValueError("Incomplete drawing panel")
    print(panel, tile, len(out), sum(bool(r["actions"]) for r in out), flush=True)
    return out


def receipt():
    paths = dict(
        model=model.CARD,
        archive=prior.OUT / "drawing-seal.json",
        training=OUT / "training.json",
        branchTraining=OUT / "branch-training.json",
        fit=fit.__file__,
        layoutTraining=fit.whole.__file__,
        images=OUT / "source.json",
        footprints=OUT / "footprints.json.gz",
        registration=OUT / "footprint-registration.json.gz",
        evaluation=__file__,
        metric=judge.__file__,
        reserve=roster.__file__,
    )
    return {k: model.DIGEST(p) for k, p in paths.items()}


def freeze():
    src = prior.OUT / "drawings.json.gz"
    if model.DIGEST(src) != json.loads((prior.OUT / "drawing-seal.json").read_bytes())["drawings"]:
        raise ValueError("Changed frozen baseline")
    rows = [
        {**{k: r[k] for k in ("panel", "tile", "id", "g", "input")}, BEFORE: r[prior.AFTER]}
        for r in saved(src)
    ]
    source = saved(OUT / "footprints.json.gz")
    for t in tiles():
        data = saved(WORK / f"baseline-{t}.gz")
        if data["checkpoint"] != model.DIGEST(model.previous.CARD) or {
            r["id"] for r in data["rows"]
        } != {r["id"] for r in source[t]}:
            raise ValueError("Wrong fresh baseline")
        for r in data["rows"]:
            graph = r.pop("graph")
            rows.append({**r, BEFORE: graph})
    ids = [r["id"] for r in rows]
    fitted = set()
    for p in (
        OUT / "branch-training.json",
        OUT / "training.json",
        prior.OUT / "training.json",
        prior.OUT / "selection-training.json",
        prior.OUT / "calibration.json",
        prior.original.OUT / "training.json",
        prior.original.OUT / "endpoint-training.json",
        prior.original.OUT / "slope-training.json",
    ):
        doc = json.loads(p.read_bytes())
        for k in ("trainingIds", "calibrationIds", "epochIds", "ids"):
            fitted.update(doc.get(k, []))
    if set(ids) & fitted or len(set(ids)) != len(ids):
        raise ValueError("Evaluation data in training or calibration")
    groups = defaultdict(list)
    for r in rows:
        groups[r["panel"], r["tile"]].append(r)
    for (p, t), rs in groups.items():
        compressed(WORK / f"inputs-{p}-{t}.gz", rs)
    with ProcessPoolExecutor(4, initializer=init) as pool:
        layouts = [r for chunk in pool.map(draw, groups) for r in chunk]
    with TemporaryDirectory(dir=WORK) as tmp:
        output = Path(tmp) / "drawings.gz"
        compressed(output, layouts)
        rec = dict(
            roofs=len(rows),
            fresh=sum(r["panel"] == roster.KEY for r in rows),
            files=receipt(),
            drawings=model.DIGEST(output),
        )
        seal = OUT / "drawing-seal.json"
        if seal.exists() and json.loads(seal.read_bytes()) != rec:
            raise ValueError("Different predictions already sealed")
        output.replace(OUT / "drawings.json.gz")
        atomic_json(seal, rec)
    print("Sealed", len(layouts), "buildings", flush=True)


def provenance():
    """Partition the stored edit by actual changed endpoints/roles, including creation on empty baselines."""
    local = {}

    def identity(kind, ends):
        return kind, tuple(sorted(tuple(np.round(p[:2], 4)) for p in ends))

    for rec, scene, original, _, checked, _ in prior.original.base.trial.reference.old.human_cases(
        Path("data")
    ):
        review = json.loads((Path("data/scenes") / rec["scene"] / "review.json").read_bytes())
        obj = next(q for q in review["objects"] if q["id"] == rec["reviewObject"])
        e = obj["roof_line_edits"]
        b = e["baseline"]
        baseline = {
            identity(q["kind"], [b["vertices"][q[k]] for k in ("a", "b")]) for q in b["edges"]
        }
        ref = {
            group: {k: [] for k in ("ridge", "hip", "valley")} for group in ("edited", "inherited")
        }
        for q in e["edges"]:
            kind = q["kind"]
            if kind not in ref["edited"]:
                continue
            met = np.array([e["vertices"][q[k]][:2] for k in ("a", "b")])
            px = np.c_[met, [1, 1]] @ scene["meters_to_pixel"]
            group = "inherited" if identity(kind, met) in baseline else "edited"
            ref[group][kind].append(px.tolist())
        local[original["id"]] = dict(checked=checked, ref=ref, review=rec["reviewSha256"])
    return local


def grade(job):
    panel, tile = job
    cases = {r["id"]: r for r in saved(WORK / f"sealed-{panel}-{tile}.gz")}
    local = provenance() if panel == "human" else {}
    out = []
    sheets = {
        **prior.geo.earlier.SHEETS,
        prior.fresh: prior.geo.SHEET,
        roster.KEY: roster.SHEET,
        prior.original.REPLAY: prior.original.old.roster.SHEET,
    }
    signed = saved(sheets[panel].out / "footprints.json.gz")[tile] if panel in sheets else []
    known = {r["id"]: r for r in signed}
    with roster.area(panel) as key:
        for uid, im, roof, g, ref, complete, grid in prior.original.base.trial.reference.references(
            key, tile
        ):
            r = cases[uid]
            if uid in known:
                spec = known[uid]
                original = Polygon(spec["ring"], spec["holes"])
                if (
                    not original.equals(roof)
                    or original.boundary.hausdorff_distance(roof.boundary) > 1e-8
                ):
                    raise ValueError("Mismatched reference registration")
                roof = original
            if fingerprint(im, roof, g) != r["input"]:
                raise ValueError("Mismatched original photo")
            row = dict(
                id=uid,
                panel=panel,
                tile=tile,
                group=prior.original.base.shape_group(ref),
                complete=bool(complete),
                actions=r["actions"],
                studyActions=r["studyActions"],
            )
            for i, version in enumerate(VERSIONS):
                same = next((name for name in VERSIONS[:i] if r[name] == r[version]), None)
                row[version] = (
                    row[same]
                    if same
                    else judge.score_graph(r[version], roof, g, ref, complete, grid)
                )
            if uid in local:
                record = local[uid]
                row["reviewSha256"] = record["review"]
                row["localSource"] = {}
                for label, mark in record["ref"].items():
                    row["localSource"][label] = {
                        v: judge.measure({**mark, "apex": None}, r[v], g, False) for v in VERSIONS
                    }
            out.append(row)
    if set(cases) != {r["id"] for r in out}:
        raise ValueError("Incomplete scores")
    return out


def score():
    seal = json.loads((OUT / "drawing-seal.json").read_bytes())
    if receipt() != seal["files"] or model.DIGEST(OUT / "drawings.json.gz") != seal["drawings"]:
        raise ValueError("Unsealed roof drawing")
    groups = defaultdict(list)
    for r in saved(OUT / "drawings.json.gz"):
        groups[r["panel"], r["tile"]].append(r)
    for (p, t), rs in groups.items():
        compressed(WORK / f"sealed-{p}-{t}.gz", rs)
    with ProcessPoolExecutor(4, initializer=init) as pool:
        rows = [r for rs in pool.map(grade, groups) for r in rs]
    before = {r["id"]: r[prior.AFTER] for r in saved(prior.OUT / "scores.json.gz")}
    if len(rows) != seal["roofs"] or any(
        r[BEFORE] != before[r["id"]] for r in rows if r["id"] in before
    ):
        raise ValueError("v49.1 archived baseline scores changed")
    compressed(OUT / "scores.json.gz", rows)
    print("Scored", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("baseline", "draw", "score"))
    stage = p.parse_args().stage
    if stage == "baseline":
        with ProcessPoolExecutor(4, initializer=init) as pool:
            list(pool.map(baselines, tiles()))
    elif stage == "draw":
        freeze()
    else:
        score()
