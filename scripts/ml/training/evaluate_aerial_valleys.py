"""Freeze both aerial drawings before measuring surveyed roofs and the original signed edits."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import evaluate_valleys as human
from .. import roof_aerial_valleys as model
from .. import scene_roof_network as scenes
from ..scene_training import atomic_json
from . import calibrate_aerial_valleys as cal
from . import evaluate_topology_crests as survey
from . import train_aerial_valleys as fit
from .prepare_parallel_folds import compressed, saved

data, panel = fit.data, fit.panel
OUT = panel.OUT
DRAW = OUT / "drawings.json.gz"
SEAL = OUT / "drawing-seal.json"
REGIONAL = OUT / "regional-roster.json"
REFERENCES = OUT / "confirmation-references.json.gz"
PER_ROOF = OUT / "per-roof.json.gz"
RESULTS = OUT / "results.json"
TIERS = data.TIERS
VERSIONS = ("v28.1", "v29")
read, digest = panel.source.read, fit.digest


def register():
    weights = data.WORK / "weights.json"
    fitted, calibrated = (read(data.WORK / n) for n in ("fit.json", "calibration.json"))
    identity = dict(
        version=model.VERSION,
        code=digest(model.__file__),
        extractor=digest(model.ev.__file__),
        parent=data.PARENT,
        weights=digest(weights),
        policy=calibrated["policy"],
    )
    if (
        identity["weights"] != fitted["weights"]
        or identity["extractor"] != fitted["features"]
        or identity["code"] != calibrated["selector"]
    ):
        raise ValueError("Refit and calibrate the current detector before sealing")
    if model.REGISTRATION.exists() and read(model.REGISTRATION) != identity:
        raise ValueError(
            "This version has already been registered with different weights or cutoffs"
        )
    if model.WEIGHTS.exists() and digest(model.WEIGHTS) != identity["weights"]:
        raise ValueError("Frozen weights changed")
    roster = read(data.WORK / "roster-test.json")
    tests = {(r["region"], uid) for r in roster["areas"] for uid in r["ids"]}
    train, validation = (set(map(tuple, fitted[k])) for k in ("trainIds", "validationIds"))
    new = {("Christchurch", uid) for uid in panel.roster()[1]}
    partitions = (train, validation, tests, new)
    if any(a & b for i, a in enumerate(partitions) for b in partitions[i + 1 :]):
        raise ValueError("Overlapping training, calibration or test roof")
    areas = [set(x[0] for x in fitted[k]) for k in ("trainingAreas", "calibrationAreas")]
    areas.append(set(r["area"] for r in roster["areas"]))
    if any(a & b for i, a in enumerate(areas) for b in areas[i + 1 :]):
        raise ValueError("Overlapping fitting and holdout tiles")
    if not model.WEIGHTS.exists():
        atomic_json(model.WEIGHTS, read(weights))
    atomic_json(model.REGISTRATION, identity)
    atomic_json(fit.FIT, fitted)
    atomic_json(fit.CALIBRATION, calibrated)
    atomic_json(REGIONAL, roster)


def draw(uid, city, group, photo, roof, g):
    before = data.baseline(uid, city, photo, roof, g)
    graph = dict(
        **before["automatic"],
        reviewCrests=before["review"],
        version=model.parent.VERSION,
        checkpointSha256=data.PARENT,
    )
    after = data.layers(model.apply(photo, roof, g, graph))
    versions = {}
    for name, tiers in zip(VERSIONS, (before, after), strict=True):
        versions[name] = {}
        for tier, layer in tiers.items():
            rows = layer["lines"]
            by_id = {r["id"]: r for r in rows}
            if len(rows) != len(by_id):
                raise ValueError("Repeated fold ID")
            protected = model.guard.pending(before[tier])
            for row in before[tier]["lines"]:
                if (row["kind"] != "valley" or model.locked(row, protected)) and row != by_id.get(
                    row["id"]
                ):
                    raise ValueError("Protected roof line changed")
            versions[name][tier] = dict(lines=rows, edits=layer.get("aerialValleyEdits", []))
    return dict(
        id=uid,
        region=city,
        panel=group,
        input=data.input_hash(photo, roof, g),
        g=g,
        versions=versions,
    )


def regional_draw(job):
    cv2.setNumThreads(1)
    city = data.region(job)
    return [
        dict(**draw(uid, city, "regional", im, roof, g), tile=job[0])
        for uid, im, roof, g, _, _ in fit.old.cases(job)
        if data.selected("test", city, uid)
    ]


def new_draw(uid):
    cv2.setNumThreads(1)
    photo, roof, g, _, _ = panel.inputs(uid)
    r = panel.roster()[1][uid]
    return dict(
        **draw(uid, "Christchurch", "new", photo, roof, g), tile=r["tile"], shape=r["stratum"]
    )


def local_draw():
    rows = []
    for case in human.read(human.HUMANS)["cases"]:
        folder = Path("data/scenes") / case["scene"]
        scene = human.read(folder / "latest.json")
        obj = next(o for o in scene["objects"] if o["id"] == case["modelObject"])
        if (
            scene["image_sha256"] != case["sourceSha256"]
            or scene["model_signature"] != case["signature"]
        ):
            raise ValueError("Original local scene changed")
        im = scenes.read_source(folder, scene)
        g = scenes.grid(scene)[1]
        r = draw(
            obj["id"], "Mooroolbark", "human", im, Polygon(obj["ring"], obj.get("holes") or []), g
        )
        rows.append(
            dict(**r, scene=scene["id"], source=case["sourceSha256"], signed=case["reviewSha256"])
        )
    return rows


def manifest():
    return dict(
        roster=digest(panel.MANIFEST),
        footprints=digest(panel.SHAPES),
        regionalRoster=digest(REGIONAL),
        humanRoster=digest(human.HUMANS),
        model=digest(model.REGISTRATION),
        weights=digest(model.WEIGHTS),
        calibrated=digest(fit.CALIBRATION),
        fit=digest(fit.FIT),
    )


def seal(workers):
    if SEAL.exists():
        if read(SEAL) != {**manifest(), "drawings": digest(DRAW)}:
            raise ValueError("Sealed drawings or sources changed")
        return
    if panel.LATE.exists():
        raise ValueError("Cannot first seal after opening confirmation heights")
    register()
    with ProcessPoolExecutor(workers) as pool:
        regional = [
            r for tile in pool.map(regional_draw, sorted(fit.old.jobs("test"))) for r in tile
        ]
        new = list(pool.map(new_draw, sorted(panel.roster()[1])))
    expected = {(r["region"], uid) for r in read(REGIONAL)["areas"] for uid in r["ids"]}
    if expected != {(r["region"], r["id"]) for r in regional} or len(expected) != len(regional):
        raise ValueError("Missing or duplicated regional drawing")
    compressed(DRAW, regional + new + local_draw())
    atomic_json(SEAL, {**manifest(), "drawings": digest(DRAW)})
    print(
        f"Sealed {len(regional)} regional and {len(new)} new roofs plus six signed scenes",
        flush=True,
    )


@cache
def drawings():
    if read(SEAL) != {**manifest(), "drawings": digest(DRAW)}:
        raise ValueError("Unsealed or changed detector inputs")
    return {(r["panel"], r["region"], r["id"]): r for r in saved(DRAW)}


def scored(r, refs, classify):
    vals = {}
    judge = cal.memoized_labels(classify)
    for tier in TIERS:
        for version in r["versions"]:
            arr = cal.measure(refs, r["versions"][version][tier]["lines"], r["g"], judge)
            vals.setdefault(tier, {})[version] = {
                k: round(float(v), 6) if k.endswith("M") else int(v)
                for k, v in zip(cal.METRICS, arr, strict=True)
            }
    return {**{k: v for k, v in r.items() if k != "versions"}, "measurements": vals}


def regional_score(job, frozen=drawings):
    cv2.setNumThreads(1)
    city = data.region(job)
    rows = []
    for uid, im, roof, g, refs, classify in fit.old.cases(job):
        if not data.selected("test", city, uid):
            continue
        r = frozen()["regional", city, uid]
        if data.input_hash(im, roof, g) != r["input"]:
            raise ValueError("Drawing and regional reference use different aerials")
        rows.append(scored(r, refs["valley"], classify))
    return rows


def confirm_reference(uid):
    return survey.verify_fresh(uid, panel)


@cache
def confirmation_references():
    entry = saved(REFERENCES)
    if entry["flight"] != digest(panel.LATE) or entry["seal"] != digest(SEAL):
        raise ValueError("Confirmation references refer to a different flight or registration")
    return entry["references"]


def confirm_score(uid):
    cv2.setNumThreads(1)
    r = drawings()["new", "Christchurch", uid]
    return score_survey(r, confirmation_references()[uid], panel)


def survey_truth(r, ref, dataset):
    uid = r["id"]
    im, roof, g, bounds, _ = dataset.inputs(uid)
    if data.input_hash(im, roof, g) != r["input"]:
        raise ValueError("Drawing and survey do not cover the same roof")
    ev = survey.old.ev
    cloud = ev.bench.later.points(uid, bounds, g, register=dataset.LATE)
    judge = ev.previous.surface.Judge(cloud, g, [j for j in ref["physicalJoins"] if j["verified"]])
    refs = [p for p in ref["refs"]["valley"] if judge.verify(p)["accepted"]]
    return im, roof, g, refs, judge


def score_survey(r, ref, dataset):
    _, _, _, refs, judge = survey_truth(r, ref, dataset)
    return scored(r, refs, judge.classify)


def local_scores(frozen=drawings):
    rows = []
    for case, scene, obj, marks, complete, photo in human.human_cases(Path("data")):
        r = frozen()["human", "Mooroolbark", obj["id"]]
        if r["signed"] != case["reviewSha256"] or r["input"] != data.input_hash(
            photo, Polygon(obj["ring"], obj.get("holes") or []), r["g"]
        ):
            raise ValueError("Signed edit does not match frozen local input")
        truth = [p for kind, p in marks if kind == "valley"]
        lengths = [float(np.linalg.norm(np.asarray(p[1]) - p[0])) for p in truth]
        branches = [
            dict(index=i, lengthM=round(length, 3), subpixel=length < r["g"])
            for i, length in enumerate(lengths)
        ]
        results = {}
        for tier in TIERS:
            for version in r["versions"]:
                raw = r["versions"][version][tier]["lines"]
                draw = human.valleys(raw, scene["pixel_to_meters"])
                compare = human.compare(marks, draw, complete)
                match = dict(human.line_match_pairs(truth, draw))
                for i, p in enumerate(truth):
                    cov = human.coverage([p], draw)["human"]["matchedM"]
                    branches[i].setdefault(tier, {})[version] = dict(
                        matched=i in match, coverageM=round(cov, 4)
                    )
                results.setdefault(tier, {})[version] = dict(
                    marked=len(truth),
                    missed=compare["missed"],
                    false=compare["confirmedFalsePositives"],
                    coverageM=compare["matchedM"],
                    unresolved=compare["unresolved"],
                    referenceM=compare["markedM"],
                )
        rows.append(
            {
                **{k: v for k, v in r.items() if k != "versions"},
                "checked": complete,
                "branches": branches,
                "measurements": results,
            }
        )
    return rows


def summarize(rows):
    result = {"roofs": len(rows)}
    for tier in TIERS:
        result[tier] = {}
        for version in rows[0]["measurements"][tier]:
            fields = rows[0]["measurements"][tier][version]
            result[tier][version] = {
                k: sum(r["measurements"][tier][version][k] for r in rows) for k in fields
            }
    return result


def score(workers):
    drawings()
    if not panel.LATE.is_file():
        raise ValueError("Fetch the registered verification flight after sealing")
    new = sorted(panel.roster()[1])
    with ProcessPoolExecutor(workers) as pool:
        if not REFERENCES.exists():
            compressed(
                REFERENCES,
                dict(
                    flight=digest(panel.LATE),
                    seal=digest(SEAL),
                    references=dict(pool.map(confirm_reference, new)),
                ),
            )
        regional = [
            r for tile in pool.map(regional_score, sorted(fit.old.jobs("test"))) for r in tile
        ]
        fresh = list(pool.map(confirm_score, new))
    human_rows = local_scores()
    rows = human_rows + regional + fresh
    if len(rows) != len(drawings()):
        raise ValueError("Every sealed roof must be scored")
    compressed(PER_ROOF, rows)
    groups = {
        "Mooroolbark": human_rows,
        "Bern": [r for r in regional if r["region"] == "Bern"],
        "Christchurch": [r for r in regional if r["region"] == "Christchurch"],
        "Fresh Christchurch": fresh,
        "All holdouts": regional + fresh,
    }
    for r in human_rows[:]:
        groups[r["scene"] + "/" + r["id"]] = [r]
    write_results(OUT, rows, groups, panel.LATE)


def write_results(directory, rows, groups, flight):
    totals = {k: summarize(v) for k, v in groups.items()}
    atomic_json(
        directory / "results.json",
        dict(
            seal=digest(directory / "drawing-seal.json"),
            flight=digest(flight),
            references=digest(directory / "confirmation-references.json.gz"),
            perRoof=digest(directory / "per-roof.json.gz"),
            groups=totals,
        ),
    )
    with (directory / "per-roof.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["panel", "region", "roof", "tier", "model", *cal.METRICS])
        for r in rows:
            for tier in TIERS:
                for v in r["measurements"][tier]:
                    row = r["measurements"][tier][v]
                    writer.writerow(
                        [
                            r["panel"],
                            r["region"],
                            r["id"],
                            tier,
                            v,
                            *[row.get(k) for k in cal.METRICS],
                        ]
                    )
    print(json.dumps({k: v["automatic"] for k, v in totals.items()}, indent=1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "score"))
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    (seal if args.stage == "seal" else score)(args.workers)
