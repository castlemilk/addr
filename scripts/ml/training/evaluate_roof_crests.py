"""Freeze the edited network on development geography and score it against surveyed and signed roofs."""

import argparse
import gzip
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point

from .. import direct_roof_crests as model
from .. import direct_valley_inference as v8
from .. import fold_retrace
from ..direct_valleys import REGISTRATION as PARENT
from ..experiments.roof_benchmark.fold_coverage import coverage
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_training import atomic_json
from . import prepare_roof_crests as dataset
from .prepare_direct_valleys import digest, input_hash
from .prepare_roof_crests import KINDS, WORK, jobs, roof_cases

OUT = Path("docs/mooroolbark-residential/direct-roof-crests")
THRESHOLDS = np.round(np.arange(0.30, 0.91, 0.025), 3)
CLASSES = (*KINDS, "apex")


def read(path):
    return json.loads(path.read_bytes())


def point_distances(truth, guesses, radius=0.50):
    if not len(truth) or not len(guesses):
        return []
    d = np.linalg.norm(np.asarray(truth)[:, None, :] - np.asarray(guesses)[None, :, :], axis=2)
    allowed = d <= radius
    scores = np.where(allowed, 1 + min(d.shape) + (1 - d / radius), 0)
    rows, cols = linear_sum_assignment(scores, maximize=True)
    return [float(d[i, j]) for i, j in zip(rows, cols, strict=True) if allowed[i, j]]


def metric_coords(items, g):
    return (np.asarray(items, dtype=float) * g).tolist()


def marks(rows, kind):
    if kind == "apex":
        return [p["point"] for p in rows]
    return [p["points"] for p in rows if p["kind"] == kind]


def operating_scores(record):
    counts = np.zeros((3, len(THRESHOLDS), 3), int)
    refs, cand, g = record
    for i, k in enumerate(CLASSES):
        if refs[k] is None:
            continue
        truth = metric_coords(refs[k], g)
        rows = cand[k]
        scores = np.array([r["score"] for r in rows])
        guesses = metric_coords(marks(rows, k), g)
        cache = {}
        for j, t in enumerate(THRESHOLDS):
            n = int((scores >= t).sum())
            if n not in cache:
                cache[n] = len(
                    point_distances(truth, guesses[:n])
                    if k == "apex"
                    else line_match_pairs(truth, guesses[:n])
                )
            counts[i, j] = [len(truth), n, cache[n]]
    return counts


def calibration_area(job):
    cv2.setNumThreads(1)
    engine = v8.session(WORK / "candidate.onnx")
    sums = np.zeros((3, len(THRESHOLDS), 3), int)
    roofs = 0
    for _, im, poly, g, refs, _, _ in roof_cases(job):
        raw = model.candidates(im, poly, g, engine)
        sums += operating_scores((refs, raw, g))
        roofs += 1
    print("calibrated", job, roofs, flush=True)
    return sums, roofs


def signatures():
    from .. import direct_valleys
    from . import train_roof_crests

    return dict(
        trainingCode=digest(train_roof_crests.__file__),
        labelsCode=digest(dataset.__file__),
        inferenceCode=digest(model.__file__),
        chipCode=digest(direct_valleys.__file__),
        valleyDecoderCode=digest(v8.__file__),
        baseRegistration=digest(PARENT),
    )


def publish_file(path):
    value = digest(path)
    dest = model.REGISTRATION.with_name(f"{model.REGISTRATION.stem}-{value[:16]}{path.suffix}")
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as pending:
        pending.write(path.read_bytes())
    if digest(Path(pending.name)) != value:
        Path(pending.name).unlink()
        raise ValueError("Candidate changed during publication")
    Path(pending.name).replace(dest)
    return dest.name, value


def calibrate(workers):
    import copy

    import torch

    from ..direct_valleys import inputs
    from .train_direct_valleys import state_hash
    from .train_roof_crests import edit_head, parent

    fit = read(WORK / "fit.json")
    network = WORK / "candidate.onnx"
    initial_digest = digest(network)
    state_digest = digest(WORK / "edited.pt")
    for split in ("train", "validation"):
        for j in jobs(split):
            with np.load(WORK / split / ("-".join(j) + ".npz"), allow_pickle=False) as pack:
                if (
                    input_hash(pack["chips"], str(pack["rows"]))
                    != fit[split]["inputs"]["/".join(j)]
                ):
                    raise ValueError("Registered training inputs changed")
    with ProcessPoolExecutor(workers) as pool:
        areas = list(pool.map(calibration_area, jobs("validation")))
    all_counts = sum(r[0] for r in areas)
    base, parent_card = parent()
    thresholds = {"valley": parent_card["threshold"]}
    curves = {}
    for k, counts in zip(CLASSES, all_counts, strict=True):
        curve = []
        for t, (marked, drawn, hits) in zip(THRESHOLDS, counts, strict=True):
            curve.append(
                dict(
                    threshold=float(t),
                    marked=int(marked),
                    drawn=int(drawn),
                    matched=int(hits),
                    f1=2 * hits / max(1, marked + drawn),
                )
            )
        curves[k] = curve
        thresholds[k] = max(curve, key=lambda row: (row["f1"], row["threshold"]))["threshold"]
    old = copy.deepcopy(base)
    edited = edit_head(old)
    saved = torch.load(WORK / "edited.pt", map_location="cpu", weights_only=True)
    edited.load_state_dict(saved["state"])
    edited.eval()
    if (
        state_hash(edited) != fit["editedState"]
        or saved["parentStateSha256"] != parent_card["stateSha256"]
    ):
        raise ValueError("Training checkpoint identity mismatch")
    with np.load(next((WORK / "validation").glob("*.npz")), allow_pickle=False) as pack:
        x = inputs(pack["chips"][:8])
    with torch.inference_mode():
        reference = [n(torch.from_numpy(x)).numpy() for n in (base, edited)]
    output = v8.session(network).run(None, {"roof": x})
    parity = [float(np.max(abs(a - b))) for a, b in zip(output, reference, strict=True)]
    if (
        max(parity) > 0.001
        or digest(network) != initial_digest
        or digest(WORK / "edited.pt") != state_digest
    ):
        raise ValueError("Export or inputs changed during calibration")
    onnx, sha = publish_file(network)
    raw, state_sha = publish_file(WORK / "edited.pt")
    card = dict(
        version="direct-roof-crests-v9",
        checkpointSha256=sha,
        onnxFile=onnx,
        trainingFile=raw,
        trainingFileSha256=state_sha,
        signatures=signatures(),
        testManifests=[digest(dataset.benchmark.SWISS), digest(dataset.benchmark.LINZ)],
        fit=fit,
        thresholds=thresholds,
        validationCurves=curves,
        validationRoofs=sum(r[1] for r in areas),
        exportMaxAbsoluteError=parity,
    )
    atomic_json(model.REGISTRATION, card)
    print("registered", thresholds, parity, flush=True)


def frozen():
    card = read(model.REGISTRATION)
    if card["signatures"] != signatures() or card["testManifests"] != [
        digest(dataset.benchmark.SWISS),
        digest(dataset.benchmark.LINZ),
    ]:
        raise ValueError("The reference sources or inference code changed after calibration")
    return model.registered(model.REGISTRATION.read_bytes())


def geometric_summits(lines, roof, g):
    # Comparison for systems with no explicit point head: ridge ends and interior hip junctions.
    ridges, hips = (np.asarray(marks(lines, k)).reshape(-1, 2) for k in KINDS)
    pts = list(ridges)
    for pt in hips:
        if (
            Point(pt).distance(roof.boundary) * g > 0.55
            and int((np.linalg.norm(hips - pt, axis=1) * g <= 0.8).sum()) >= 2
        ):
            pts.append(pt)
    selected = []
    for pt in pts:
        if all(np.linalg.norm(pt - z) * g > 0.8 for z in selected):
            selected.append(pt)
    return [dict(point=p.tolist()) for p in selected]


def score(refs, lines, apex, g, complete, classify=None):
    out = {}
    for n, kind in enumerate(KINDS, 1):
        gt = metric_coords(refs[kind], g)
        preds = marks(lines, kind)
        pp = metric_coords(preds, g)
        pairs = line_match_pairs(gt, pp)
        c = coverage(gt, pp)["human"]
        used = {j for _, j in pairs}
        extras = [p for j, p in enumerate(preds) if j not in used]
        if complete:
            wrong = len(extras)
        elif classify is not None:
            cls = classify(extras)
            wrong = int(((cls >= 0) & (cls != n)).sum())
        else:
            others = sum(
                (v for k, v in refs.items() if k in ("ridge", "valley", "hip") and k != kind), []
            )
            wrong = len(line_match_pairs(metric_coords(others, g), metric_coords(extras, g)))
        out[kind] = dict(
            marked=len(gt),
            drawn=len(pp),
            matched=len(pairs),
            missed=len(gt) - len(pairs),
            unmatched=len(extras),
            contradicted=wrong,
            unconfirmed=len(extras) - wrong,
            markedM=round(c["totalM"], 4),
            coveredM=round(c["matchedM"], 4),
        )
    if refs["apex"] is not None:
        gt, pp = metric_coords(refs["apex"], g), metric_coords(marks(apex, "apex"), g)
        dist = point_distances(gt, pp)
        out["apex"] = dict(
            marked=len(gt),
            drawn=len(pp),
            matched=len(dist),
            missed=len(gt) - len(dist),
            unmatched=len(pp) - len(dist),
            within1m=len(point_distances(gt, pp, 1)),
            errorsM=dist,
        )
    return out


def compare_valleys(raw, photo, roof, g, threshold):
    old = v8.predict(photo, roof, g)["lines"]
    curr = [r for r in raw["valley"] if r["score"] >= threshold]
    if len(old) != len(curr) or any(r["id"] != q["id"] for r, q in zip(old, curr, strict=True)):
        raise ValueError("Valley selection changed")
    max_delta = max(
        (
            float(np.max(abs(np.asarray(r["points"]) - q["points"])))
            for r, q in zip(old, curr, strict=True)
        ),
        default=0.0,
    )
    if max_delta > 0.001:
        raise ValueError("Valley endpoints moved by more than 0.001 source pixels")
    return dict(drawn=len(old), maxSourcePixelDifference=max_delta)


def test_area(job):
    cv2.setNumThreads(1)
    engine, card = frozen()
    rows = []
    for ident, im, roof, g, refs, _, classify in roof_cases(job):
        raw = model.candidates(im, roof, g, engine)
        lines, apex = model.select(raw, card["thresholds"], g)
        old = fold_retrace.predict(im, roof, g)["lines"]
        old_pts = geometric_summits(old, roof, g)
        complete = job[1].endswith("bern")
        row = dict(
            area=job[0],
            country="Bern" if complete else "Christchurch",
            id=ident,
            previous=score(refs, old, old_pts, g, complete, classify),
            edited=score(refs, lines, apex, g, complete, classify),
            valleys=compare_valleys(raw, im, roof, g, card["thresholds"]["valley"]),
        )
        rows.append(row)
    print("tested", job, len(rows), flush=True)
    return rows


def summarize(rows):
    result = {}
    for variant in ("previous", "edited"):
        result[variant] = {}
        for kind in CLASSES:
            values = [r[variant][kind] for r in rows if kind in r[variant]]
            if not values:
                continue
            total = Counter()
            err = []
            for v in values:
                total.update({k: x for k, x in v.items() if k != "errorsM"})
                err.extend(v.get("errorsM", []))
            o = dict(total)
            o.update(
                roofs=len(values), f1=round(2 * o["matched"] / max(1, o["marked"] + o["drawn"]), 5)
            )
            if kind == "apex":
                o["medianMatchedErrorM"] = round(float(np.median(err)), 4) if err else None
            result[variant][kind] = o
    return result


def test(workers):
    _, card = frozen()
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(test_area, jobs("test")))
    rows = [r for group in results for r in group]
    ids = {(r["country"], r["id"]) for r in rows}
    development = set()
    for split in ("train", "validation"):
        for j in jobs(split):
            with np.load(WORK / split / ("-".join(j) + ".npz"), allow_pickle=False) as data:
                country = "Bern" if str(data["country"]) == "bern" else "Christchurch"
                development.update((country, r["id"]) for r in json.loads(str(data["rows"])))
    archive = OUT.parent / "valley-direct" / "verify-roofs.json.gz"
    expected = {
        (r["region"], r["building"]) for r in json.loads(gzip.decompress(archive.read_bytes()))
    }
    if ids != expected or len(ids) != len(rows) or development & ids:
        raise ValueError("Mismatch or overlap in benchmark roofs")
    OUT.mkdir(parents=True, exist_ok=True)
    payload = gzip.compress(
        json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
    )
    file = OUT / "per-roof.json.gz"
    pending = file.with_suffix(".tmp")
    pending.write_bytes(payload)
    os.replace(pending, file)
    report = dict(
        checkpointSha256=card["checkpointSha256"],
        roofs=len(rows),
        thresholds=card["thresholds"],
        totals=summarize(rows),
        byCountry={
            c: summarize([r for r in rows if r["country"] == c]) for c in ("Bern", "Christchurch")
        },
        perRoofSha256=digest(file),
        valleyLines=sum(r["valleys"]["drawn"] for r in rows),
        maxValleyDeltaPx=max(r["valleys"]["maxSourcePixelDifference"] for r in rows),
    )
    atomic_json(OUT / "test.json", report)
    print(report["totals"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "test"))
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    (calibrate if args.stage == "calibrate" else test)(args.workers)
