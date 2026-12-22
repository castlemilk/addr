"""Blind image-only drawings and a separate survey judge for rectangular terrace boundaries."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from . import local_terrace_trial as previous
from . import terrace_samples as data
from .small_eave_returns import digest, read, shell, write

NAME = "rectangularstepfresh"
TILES = ("2709-1268", "2618-1170", "2697-1245", "2664-1259", "2689-1283", "2667-1257")
CONFIRM_NAME = "rectangularstepconfirm"
CONFIRM_TILES = ("2745-1254", "2576-1183", "2682-1224", "2592-1246", "2613-1268", "2696-1246")
WORK = Path(".run/simple-terrace-aerial")
OUT = data.OUT.parent / "aerial-terrace-sides"


def previous_roofs():
    used = data.reserved() | data.bank.previous_roofs()
    for root in (data.WORK, data.bank.WORK, data.earlier.WORK):
        for path in root.glob("*/*/inputs.json"):
            if path.parent.parent.name not in (NAME, CONFIRM_NAME):
                used.update(row["id"] for row in read(path))
    return used


def enroll():
    excluded = previous_roofs()
    if set(TILES) & (set(data.TRAIN) | set(data.CALIBRATE)):
        raise ValueError("Evaluation regions overlap learning regions")
    choose = partial(data.new_tile, quotas={"mixed": 14, "low": 6})
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(choose, pending_tiles(NAME, TILES, excluded)):
            print(result, flush=True)


def pending_tiles(name, tiles, excluded):
    for tile in tiles:
        folder = data.WORK / name / tile
        if not (folder / "inputs.json").is_file() or not (folder / "answers.json").is_file():
            yield name, tile, excluded


def jobs():
    yield from (j for j in previous.jobs() if j[0] == "original")
    for tile in TILES:
        folder = data.WORK / NAME / tile
        for row in read(folder / "inputs.json"):
            yield "fresh", folder, row


def inputs(job):
    from ..roof_terrace_evidence import RoofImage

    _, folder, row = job
    cv2.setNumThreads(1)
    im, peers = data.bank.aerial.photographs(folder, row)
    roof, g = shell(row), row["g"]
    return im, peers, roof, g, [RoofImage(p, roof, g) for p in [im, *peers]]


def baseline(job):
    from .. import roof_cover_registration, roof_form_router, roof_local_terraces
    from .roof_cover_drawings import pitched_input

    group, _, row = job
    uid = row["id"]
    path = WORK / "before" / (uid + ".json")
    if group == "original":
        graph = read(previous.WORK / "aerial" / path.name)
    else:
        im, peers, roof, g, readers = inputs(job)
        optics = dict(image=im, views=peers, origin=(0, 0), factor=1)

        def pitched():
            return roof_cover_registration.resolve(
                im, roof, g, pitched_input(row, im, roof), optics=optics
            )

        base = roof_form_router.draw(im, roof, g, pitched, optics=optics, include_local_steps=False)
        graph = (
            roof_local_terraces.revise(base, base["roofForm"]["family"], readers, roof, g)
            if readers[0].features() is not None
            else base
        )
    if (
        graph.get("heightSource")
        or graph.get("terraceModel", {}).get("evidence", "aerial") != "aerial"
    ):
        raise ValueError("Non-photographic baseline")
    write(path, graph)


def all_jobs():
    yield from jobs()
    yield from confirm_jobs()


def batch(fn, *, confirmation=False):
    with ProcessPoolExecutor(max_workers=5) as pool:
        for n, _ in enumerate(pool.map(fn, all_jobs() if confirmation else jobs(), chunksize=1), 1):
            if n % 20 == 0:
                print(n, flush=True)


def calibration_baseline(job):
    from .. import roof_cover_registration, roof_form_router, roof_local_terraces
    from .roof_cover_drawings import pitched_input

    _, _, row = job
    path = WORK / "calibration-baseline" / (row["id"] + ".json")
    if path.is_file():
        return
    im, peers, roof, g, readers = inputs(job)
    optics = dict(image=im, views=peers, origin=(0, 0), factor=1)

    def pitched():
        return roof_cover_registration.resolve(
            im, roof, g, pitched_input(row, im, roof), optics=optics
        )

    import signal

    def timeout(signum, frame):
        raise TimeoutError("Legacy crease reconstruction exceeded its calibration budget")

    handler = signal.signal(signal.SIGALRM, timeout)
    try:
        signal.alarm(120)
        base = roof_form_router.draw(im, roof, g, pitched, optics=optics, include_local_steps=False)
    except TimeoutError:
        from .terrace_step_reference import surveyed_steps

        a = read(job[1] / "answers.json")[row["id"]]
        if len(surveyed_steps(np.asarray(a["mesh"]), a["pixelOrigin"], g)):
            raise
        write(WORK / "calibration-timeouts" / path.name, dict(roof=row["id"], seconds=120))
        return
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    graph = (
        roof_local_terraces.revise(base, base["roofForm"]["family"], readers, roof, g)
        if readers[0].features() is not None
        else base
    )

    def marks(items):
        return [(np.array([q["points"][0], q["points"][-1]]) * g).tolist() for q in items]

    write(
        path,
        dict(
            steps=marks(graph.get("terraceSteps", [])),
            folds=marks(graph["lines"]),
            family=base["roofForm"]["family"],
        ),
    )


def calibrators():
    from .fit_local_terraces import roster

    with ProcessPoolExecutor(max_workers=6) as pool:
        for n, _ in enumerate(pool.map(calibration_baseline, roster("validation"), chunksize=2), 1):
            if n % 125 == 0:
                print(n, flush=True)


def prepare_photo(job):
    from .. import roof_aerial_terraces as model
    from .. import roof_local_terraces as old

    _, _, row = job
    _, _, roof, g, readers = inputs(job)
    p, s = model.candidates(readers, roof, g)
    x = model.describe(readers, p, s)
    prev, _ = old.proposal_set(readers, roof, g)
    path = WORK / "photographic" / (row["id"] + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, p=p, s=s, x=x, previous=prev)


def predict(job):
    from .. import roof_aerial_terraces as model

    _, _, row = job
    uid = row["id"]
    _, _, roof, g, readers = inputs(job)
    graph = read(WORK / "before" / (uid + ".json"))
    bays = model.bay_observations(readers, roof, g)
    dest = WORK / "bay-candidates" / (uid + ".json")
    write(dest, bays[0].tolist())
    with np.load(WORK / "photographic" / (uid + ".npz")) as a:
        out = model.revise(
            graph,
            graph["roofForm"]["family"],
            readers,
            roof,
            g,
            observations=(a["p"], a["s"], a["x"]),
            bays_observed=bays,
        )
    if out.get("terraceModel", {}).get("singleSurface"):
        out["roofForm"] = {**out["roofForm"], "branch": "single continuous surface"}
    write(WORK / "after" / (uid + ".json"), out)


def score_roof(job):
    from shapely import union_all
    from shapely.geometry import LineString, Polygon

    from ..experiments.roof_benchmark.reviews import line_match_pairs
    from .bench_roof_line_field import accumulated, scored
    from .fit_local_terraces import flat_flank
    from .prepare_roof_crests import surveyed_crests
    from .terrace_step_reference import surveyed_steps
    from .valley_span_metrics import measure

    group, folder, row = job
    uid, g, roof = row["id"], row["g"], shell(row)
    ans = read(folder / "answers.json")[uid]
    tri = np.array(ans["mesh"])
    origin = np.array(ans["pixelOrigin"])
    gold = surveyed_steps(tri, origin, g)
    truth = (gold * g).tolist()
    flat = flat_flank(gold, tri, origin, g)
    crests = surveyed_crests(tri)
    crests["valley"] = data.bank.aerial.surveyed_valleys(tri)
    others = {
        k: (np.array(crests[k]).reshape(-1, 2, 2) * [1, -1] + origin * g).tolist()
        for k in ("ridge", "hip", "valley")
    }
    reference_family, share = data.surface_label(tri)
    with np.errstate(divide="ignore", invalid="ignore"):
        rectangularity = roof.area / roof.minimum_rotated_rectangle.area
    result = dict(
        roof=uid,
        group=group,
        referenceFamily=reference_family,
        lowSlopeShare=round(share, 4),
        tile=row["tile"],
        photoSha256=row["photo"],
        simpleFlat=bool(
            reference_family == "low"
            and not roof.interiors
            and rectangularity >= 0.94
            and not len(truth)
            and not any(others.values())
        ),
        surveyedMetres=[round(LineString(p).length, 4) for p in truth],
        flatReferences=int(flat.sum()),
    )
    predictions = {}
    for stage in ("before", "after"):
        graph = read(WORK / stage / (uid + ".json"))
        marks = [(np.array(q["points"]) * g).tolist() for q in graph.get("terraceSteps", [])]
        m = measure(truth, marks)
        fold = accumulated(scored(others, graph["lines"], g).values())
        result[stage] = dict(
            steps=previous.metric(truth, marks),
            folds=fold,
            match=m["matches"],
            flatMatches=sum(bool(flat[i]) for i in m["matches"]),
            full=m["whole"],
            faces=len(graph["roofFaces"]),
            single=bool(graph.get("terraceModel", {}).get("singleSurface")),
            drawingSha256=digest(WORK / stage / (uid + ".json")),
        )
        predictions[stage] = marks
        if stage == "after":
            if any(
                not roof.buffer(0.001 / g).covers(LineString(q["points"]))
                for q in graph.get("terraceSteps", [])
            ):
                raise ValueError("Step left supplied eave")
            if graph.get("roofForm", {}).get("family") == "low-slope" and graph["roofFaces"]:
                faces = [Polygon(f["ring"], f.get("holes", [])) for f in graph["roofFaces"]]
                if union_all(faces).symmetric_difference(roof).area * g * g > 0.012:
                    raise ValueError("Terraces lost footprint area")
        if uid == previous.TARGET:
            j = np.argmin(result["surveyedMetres"])
            matching = [marks[b] for a, b in line_match_pairs(truth, marks) if a == j]
            result[stage]["platform"] = previous.metric([truth[j]], matching)
            result[stage]["platformDrawn"] = matching
    if group == "original":
        with np.load(WORK / "photographic" / (uid + ".npz")) as r:
            p = r["previous"] * g
            bays = np.asarray(read(WORK / "bay-candidates" / (uid + ".json"))).reshape(-1, 2, 2)
            new = np.concatenate([p, r["p"] * g, bays * g])
        for name, options in (("before", p), ("after", new)):
            guesses = options.tolist() + predictions[name]
            result[name]["available"] = [i for i, j in line_match_pairs(truth, guesses)]
    return result


def score():

    from .bench_roof_line_field import accumulated

    study = list(all_jobs())
    allids = {r["id"] for _, _, r in study}
    train = read(WORK / "fit.json")
    held = {r["id"] for group, _, r in study if group != "original"}
    if (
        len(allids) != len(study)
        or allids & (set(train["fitIds"]) | set(train["calibrationIds"]))
        or held & previous_roofs()
        or set(train["fitIds"]) & set(train["calibrationIds"])
    ):
        raise ValueError("A study roof was exposed")
    manifest = read(WORK / "frozen.json")
    if manifest["modelSha256"] != digest(model_card()):
        raise ValueError("The sealed model changed")
    for _, _, r in study:
        uid = r["id"]
        if manifest["drawings"][uid] != sealed_files(uid):
            raise ValueError("A sealed drawing changed")
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(score_roof, study, chunksize=2))
    groups = {}
    for key, subset in (
        ("originalLow", [r for r in rows if r["group"] == "original"]),
        (
            "freshMixed",
            [r for r in rows if r["group"] == "fresh" and r["referenceFamily"] == "mixed"],
        ),
        ("freshLow", [r for r in rows if r["group"] == "fresh" and r["referenceFamily"] == "low"]),
        (
            "confirmationMixed",
            [r for r in rows if r["group"] == "confirmation" and r["referenceFamily"] == "mixed"],
        ),
        (
            "confirmationLow",
            [r for r in rows if r["group"] == "confirmation" and r["referenceFamily"] == "low"],
        ),
        ("simpleFlat", [r for r in rows if r["group"] != "original" and r["simpleFlat"]]),
    ):
        groups[key] = dict(roofs=len(subset))
        for k in ("before", "after"):
            groups[key][k] = {h: accumulated(r[k][h] for r in subset) for h in ("steps", "folds")}
            groups[key][k]["flatMatches"] = sum(r[k]["flatMatches"] for r in subset)
    baseline = groups["originalLow"]["before"]["steps"]
    if (baseline["missed"], baseline["false"], baseline["coveredM"]) != (92, 0, 67.4721):
        raise ValueError("Published aerial baseline failed to reproduce")
    mapping = {r["roof"]: r for r in rows}
    buckets = {}
    for d in read(previous.OUT / "remaining-steps.json")["steps"]:
        q = mapping[d["roof"]]
        i = d["ref"]
        if abs(q["surveyedMetres"][i] - d["lengthM"]) > 0.002:
            raise ValueError("Diagnostic reference ordering changed")
        bucket = buckets.setdefault(
            d["state"],
            dict(total=0, beforeCandidate=0, afterCandidate=0, beforeDrawn=0, afterDrawn=0),
        )
        bucket["total"] += 1
        for k in ("before", "after"):
            bucket[k + "Candidate"] += i in q[k]["available"]
            bucket[k + "Drawn"] += i in q[k]["match"]
    card = read(model_card())
    report = dict(
        model=card["version"],
        baseline=card["baseline"],
        photosOnly=True,
        weightsSha256=card["weightsSha256"],
        footprintSource="registered surveyed exterior footprint, available to both image models",
        fitRoofs=len(train["fitIds"]),
        calibrationRoofs=len(train["calibrationIds"]),
        fitTiles=train["fitTiles"],
        calibrationTiles=train["calibrationTiles"],
        conservativeCalibrationControls=read(WORK / "calibration.json")["conservativeControls"],
        releaseSha256=manifest["modelSha256"],
        trainRows=train["rows"],
        freshTiles=list(TILES),
        confirmationTiles=list(CONFIRM_TILES),
        frozenDrawingsSha256=digest(WORK / "frozen.json"),
        diagnosticSourceSha256=digest(previous.OUT / "remaining-steps.json"),
        groups=groups,
        previousErrorGroups=buckets,
        target=mapping[previous.TARGET],
        rows=rows,
    )
    write(OUT / "comparison.json", report)
    for k, v in groups.items():
        print(
            k,
            v["roofs"],
            [
                [v[n]["steps"][a] for a in ("missed", "false", "coveredM")]
                for n in ("before", "after")
            ],
            flush=True,
        )
    print(buckets, flush=True)


def model_card():
    from ..roof_aerial_terraces import CARD

    return CARD


def sealed_files(uid):
    return [digest(WORK / k / (uid + ".json")) for k in ("before", "after", "bay-candidates")] + [
        digest(WORK / "photographic" / (uid + ".npz"))
    ]


def freeze():
    manifest = {r["id"]: sealed_files(r["id"]) for _, _, r in all_jobs()}
    write(WORK / "frozen.json", dict(modelSha256=digest(model_card()), drawings=manifest))


def enroll_confirmation():
    excluded = previous_roofs() | {r["id"] for _, _, r in jobs()}
    if set(CONFIRM_TILES) & (set(TILES) | set(data.TRAIN) | set(data.CALIBRATE)):
        raise ValueError("Confirmation areas overlap")
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(
            partial(data.new_tile, quotas={"mixed": 12, "low": 5}),
            pending_tiles(CONFIRM_NAME, CONFIRM_TILES, excluded),
        ):
            print(result, flush=True)


def confirm_jobs():
    for t in CONFIRM_TILES:
        folder = data.WORK / CONFIRM_NAME / t
        for r in read(folder / "inputs.json"):
            yield "confirmation", folder, r


if __name__ == "__main__":
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "enroll",
            "confirm",
            "calibration",
            "before",
            "photos",
            "predict",
            "freeze",
            "judge",
        ],
    )
    stage = parser.parse_args().stage
    if stage in ("before", "photos", "predict"):
        batch(
            {"before": baseline, "photos": prepare_photo, "predict": predict}[stage],
            confirmation=True,
        )
    else:
        {
            "enroll": enroll,
            "confirm": enroll_confirmation,
            "calibration": calibrators,
            "freeze": freeze,
            "judge": score,
        }[stage]()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
