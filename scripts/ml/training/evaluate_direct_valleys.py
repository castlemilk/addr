"""Choose the direct detector's threshold on validation, then replay fixed test and human cohorts."""

import argparse
import gzip
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from .. import direct_valley_inference as direct
from ..direct_valleys import REGISTRATION
from ..evaluate_valley_review import pixel_references
from ..evaluate_valley_traces import OUT as PREVIOUS
from ..evaluate_valley_traces import regions_for, score_set
from ..evaluate_valleys import compare, human_cases
from ..experiments.roof_benchmark.reviews import line_match_pairs
from ..scene_roof_network import grid
from ..scene_training import atomic_json
from . import valley_review_confirmation as v6
from . import valley_trace_regions as v7
from .prepare_direct_valleys import WORK, digest, input_hash
from .train_valley_endpoints import labeled_roofs
from .valley_endpoint_cases import batches

OUT = PREVIOUS.parent / "valley-direct"
CANDIDATE = WORK / "candidate.onnx"
THRESHOLDS = np.round(np.arange(0.28, 0.90, 0.02), 2)
VARIANTS = ("v5", "v7", "v8", "v8SameBudget")


def read(path):
    return json.loads(Path(path).read_bytes())


def source(job):
    if job[1].startswith("v7-"):
        return v7.roofs(job)
    if job[1].startswith(("new-", "sealed-")):
        return v6.fresh_roofs(job)
    return labeled_roofs(job)


def sha_outputs(path):
    from .. import direct_valleys

    return dict(
        checkpointSha256=digest(path),
        chipSha256=digest(direct_valleys.__file__),
        inferenceSha256=digest(direct.__file__),
    )


def validation_area(job):
    cv2.setNumThreads(1)
    engine = direct.session(CANDIDATE)
    totals = np.zeros((len(THRESHOLDS), 3), int)
    count = 0
    for _, photo, roof, g, refs, world, _ in source(job):
        predictions = direct.candidates(photo, roof, g, engine)
        pts = world([p["points"] for p in predictions]).tolist()
        scores = np.array([p["score"] for p in predictions])
        # Match once per distinct prefix at this roof. Unknowns still cost a proposal in the objective.
        counts = {}
        for i, threshold in enumerate(THRESHOLDS):
            n = int((scores >= threshold).sum())
            if n not in counts:
                counts[n] = len(line_match_pairs(refs, pts[:n]))
            totals[i] += [len(refs), n, counts[n]]
        count += 1
    print("calibrated", job, count, flush=True)
    return totals, count


def calibrate(workers):
    import torch

    from . import prepare_direct_valleys, train_direct_valleys
    from .train_direct_valleys import ValleyNet, state_hash

    before = sha_outputs(CANDIDATE)
    with ProcessPoolExecutor(workers) as pool:
        result = list(pool.map(validation_area, batches("validation")))
    totals = sum(r[0] for r in result)
    count = sum(r[1] for r in result)
    curve = []
    for t, (marked, drawn, matched) in zip(THRESHOLDS, totals, strict=True):
        # F1.5 gives greater weight to missed branches, while charging each unsupported proposal.
        f = 3.25 * matched / max(1, 2.25 * marked + drawn)
        curve.append(
            dict(
                threshold=float(t),
                marked=int(marked),
                drawn=int(drawn),
                matched=int(matched),
                f15=float(f),
            )
        )
    winner = max(curve, key=lambda row: (row["f15"], row["threshold"]))
    train = read(WORK / "training.json")
    state_path = WORK / "model.pt"
    state_digest = digest(state_path)
    saved = torch.load(state_path, map_location="cpu", weights_only=True)
    model = ValleyNet().eval()
    model.load_state_dict(saved["state"])
    trained = state_hash(model)
    # Compare learned ONNX tensors with native training output on real development chips.
    pack = next((WORK / "validation").glob("*.npz"))
    with np.load(pack, allow_pickle=False) as contents:
        from ..direct_valleys import inputs

        x = inputs(contents["chips"][:4])
    with torch.inference_mode():
        y = model(torch.from_numpy(x)).numpy()
    exported = direct.session(CANDIDATE).run(None, {"roof": x})[0]
    err = float(np.max(np.abs(y - exported)))
    if err > 0.001 or train["initSha256"] == trained or sha_outputs(CANDIDATE) != before:
        raise ValueError("The exported model failed the trained-weight or parity check")
    input_hashes = {}
    for split in ("train", "validation"):
        input_hashes[split] = {}
        for key, group in sorted(batches(split)):
            with np.load(WORK / split / f"{key}-{group}.npz", allow_pickle=False) as cache:
                input_hashes[split][f"{group}/{key}"] = input_hash(
                    cache["chips"], str(cache["rows"])
                )
    if input_hashes != train["inputHashes"]:
        raise ValueError("The training chips or reference marks changed after fitting")
    policy = dict(
        **before,
        trainingCodeSha256=digest(train_direct_valleys.__file__),
        preparationCodeSha256=digest(prepare_direct_valleys.__file__),
        trainingInputHashes=input_hashes,
        model="direct-valleys-v8",
        threshold=winner["threshold"],
        epoch=saved["epoch"],
        stateSha256=trained,
        exportMaxAbsoluteError=err,
        validationRoofCount=count,
        curve=curve,
        training=train,
        verificationSources=[digest(v7.SWISS), digest(v7.LINZ)],
    )
    # Each binary is immutable. Only the small registry pointer changes for readers.
    for field, path, expected in (
        ("onnxFile", CANDIDATE, before["checkpointSha256"]),
        ("trainingFile", state_path, state_digest),
    ):
        destination = REGISTRATION.with_name(f"{REGISTRATION.stem}-{expected[:16]}{path.suffix}")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("Candidate changed during calibration")
        if not destination.is_file() or digest(destination) != expected:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
                tmp.write(content)
            Path(tmp.name).replace(destination)
        policy[field] = destination.name
    policy["trainingCheckpointSha256"] = state_digest
    atomic_json(REGISTRATION, policy)
    print("frozen", winner, "parity", err, flush=True)


def archive(stage):
    name = "verify" if stage == "verify" else "history"
    path = PREVIOUS / (name + "-roofs.json.gz")
    summary = read(PREVIOUS / (name + ".json"))
    if digest(path) != summary["perRoofSha256"]:
        raise ValueError("Archived comparison changed")
    return json.loads(gzip.decompress(path.read_bytes()))


def verified_card():
    card = read(REGISTRATION)
    onnx = REGISTRATION.with_name(card["onnxFile"])
    if any(card[k] != v for k, v in sha_outputs(onnx).items()) or card["verificationSources"] != [
        digest(v7.SWISS),
        digest(v7.LINZ),
    ]:
        raise ValueError("The frozen detector or test geography changed")
    return card


def score_area(task):
    job, baselines, threshold = task
    cv2.setNumThreads(1)
    engine = direct.deployed()[0]
    result = []
    bern = job[1].endswith("bern")
    for ident, photo, roof, g, refs, world, classify in source(job):
        old = baselines[ident]
        if len(refs) != old["marked"]:
            raise ValueError("The marked branches changed")
        pix = pixel_references(refs, world)
        all_lines = direct.candidates(photo, roof, g, engine)
        selected = [p for p in all_lines if p["score"] >= threshold]
        row = dict(
            region=old["region"],
            area=old["area"],
            building=ident,
            marked=len(refs),
            v5=old["before"],
            v7=old["after"],
        )
        for version, lines in (
            ("v8", selected),
            ("v8SameBudget", all_lines[: old["before"]["drawn"]]),
        ):
            row[version], _ = score_set(lines, refs, world, classify, pix, roof, g, bern)
        if abs(row["v8"]["markedM"] - row["v5"]["markedM"]) > 0.001:
            raise ValueError("Reference line lengths changed")
        result.append(row)
    print("scored", job, len(result), flush=True)
    return result


def summarize(lines):
    return {v: dict(sum_counters([row[v] for row in lines])) for v in VARIANTS}


def sum_counters(items):
    result = Counter()
    for item in items:
        result.update(item)
    return result


def evaluate(stage, workers):
    card = verified_card()
    baseline = archive(stage)
    groups = defaultdict(dict)
    for row in baseline:
        groups[(row["area"], row["region"])][row["building"]] = row
    tasks = []
    for job in regions_for(stage):
        country = "Bern" if job[1].endswith("bern") else "Christchurch"
        tasks.append((job, groups[(job[0], country)], card["threshold"]))
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for group in pool.map(score_area, tasks) for r in group]
    keys = {(r["region"], r["building"]) for r in rows}
    development = set()
    for split in ("train", "validation"):
        for pack in (WORK / split).glob("*.npz"):
            with np.load(pack, allow_pickle=False) as data:
                country = "Bern" if str(data["group"]) == "bern" else "Christchurch"
                development.update((country, r["roof"]) for r in json.loads(str(data["rows"])))
    expected = {(r["region"], r["building"]) for r in baseline}
    if keys != expected or len(keys) != len(rows) or keys & development:
        raise ValueError("Duplicate, missing or previously fitted roof")
    out = OUT / (stage + "-roofs.json.gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    packed = gzip.compress(
        json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
    )
    out.write_bytes(packed)
    by_country = {
        k: summarize([r for r in rows if r["region"] == k]) for k in ("Bern", "Christchurch")
    }
    atomic_json(
        OUT / (stage + ".json"),
        dict(
            checkpointSha256=card["checkpointSha256"],
            roofs=len(rows),
            threshold=card["threshold"],
            totals=summarize(rows),
            byCountry=by_country,
            perRoofSha256=digest(out),
        ),
    )
    print(stage, summarize(rows), flush=True)


def signal_area(job):
    from ..direct_valleys import roof_chip

    cv2.setNumThreads(1)
    trained, card = direct.deployed()
    initial = direct.session(WORK / "initial-control.onnx")
    counts = {k: Counter() for k in ("initial", "uniformRGB", "trained")}
    for _, photo, roof, g, refs, world, _ in source(job):
        chip, origin, step = roof_chip(photo, roof, g)
        flat = chip.copy()
        # Preserve roof colour and footprint while removing spatial evidence in the photograph.
        flat[:, :, :3] = np.median(chip[chip[:, :, 3] > 0, :3], axis=0)
        for tag, im, engine in (
            ("initial", chip, initial),
            ("uniformRGB", flat, trained),
            ("trained", chip, trained),
        ):
            lines = direct.decode(direct.fields(im, engine), im, origin, step, roof, g)
            drawn = [r["points"] for r in lines if r["score"] >= card["threshold"]]
            matched = len(line_match_pairs(refs, world(drawn).tolist()))
            counts[tag].update(roofs=1, marked=len(refs), drawn=len(drawn), matched=matched)
    return counts


def signal(workers):
    import torch

    from ..direct_valleys import SIDE
    from .train_direct_valleys import SEED, ValleyNet, state_hash

    card = verified_card()
    torch.manual_seed(SEED)
    initial = ValleyNet().eval()
    if state_hash(initial) != card["training"]["initSha256"]:
        raise ValueError("Could not reproduce the untrained weights")
    torch.onnx.export(
        initial,
        torch.zeros(1, 4, SIDE, SIDE),
        str(WORK / "initial-control.onnx"),
        dynamo=False,
        opset_version=17,
        input_names=["roof"],
        output_names=["valleys"],
        dynamic_axes={"roof": {0: "batch"}, "valleys": {0: "batch"}},
    )
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(signal_area, batches("validation")))
    result = {k: dict(sum_counters(part[k] for part in parts)) for k in parts[0]}
    expected = next(row for row in card["curve"] if row["threshold"] == card["threshold"])
    if any(result["trained"][k] != expected[k] for k in ("marked", "drawn", "matched")):
        raise ValueError("Full-image control failed to reproduce calibration")
    atomic_json(
        OUT / "signal.json",
        dict(
            checkpointSha256=card["checkpointSha256"],
            threshold=card["threshold"],
            split="validation",
            firstStateSha256=state_hash(initial),
            controls=result,
        ),
    )
    print(result, flush=True)


def local():
    card = verified_card()
    from .. import fold_retrace, scene_fold_model
    from ..evaluate_valley_junctions import views

    historic = {r["object"]: r for r in read(PREVIOUS / "human-edits.json")["roofs"]}
    rows = []
    from ..evaluate_valley_review import eave_arrivals

    for rec, scene, obj, refs, complete, photo in human_cases(Path("data")):
        saved = historic[obj["id"]]
        if (
            saved["referenceSha256"] != rec["reviewSha256"]
            or saved["imageSha256"] != scene["image_sha256"]
        ):
            raise ValueError("The signed source or drawing changed")
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        g = grid(scene)[1]
        frame = np.array(scene["pixel_to_meters"])

        def world(points, frame=frame):
            p = np.asarray(points).reshape(-1, 2, 2)
            return p @ frame[:2] + frame[2]

        valleys = [p for kind, p in refs if kind == "valley"]
        truth = pixel_references(valleys, world)
        lines = direct.candidates(photo, roof, g, direct.deployed()[0])
        row = {
            k: saved[k]
            for k in ("object", "address", "scene", "complete", "imageSha256", "referenceSha256")
        }
        row.update(
            v5=saved["beforeTwo"],
            v7=saved["afterTwo"],
            referencePixels=truth.tolist(),
            candidates=lines,
        )
        # Replay the older serving path only on the scoring side to audit its exact human matches.
        old_trace = fold_retrace.scene_prediction(scene, obj, photo)
        old_drawing = scene_fold_model.trace_trial_drawing(scene, obj, photo, old_trace)
        old_lines = views(old_drawing["lines"], old_trace, old_drawing["reviewQueue"])["Two"]
        old_world = world([r["points"] for r in old_lines]).tolist()
        if compare(refs, old_world, complete) != row["v7"]:
            raise ValueError("The replay of the signed v7 drawing changed")
        row["v7Pixels"] = [r["points"] for r in old_lines]
        old_pairs = line_match_pairs(valleys, old_world)
        row["v7MatchedMarks"] = [i + 1 for i, _ in old_pairs]
        row["v7Tips"] = eave_arrivals(truth, old_lines, old_pairs, roof.boundary, g)
        for v, chosen in (
            ("v8", [r for r in lines if r["score"] >= card["threshold"]]),
            ("v8SameBudget", lines[: row["v5"]["drawn"]]),
            ("v8AllCandidates", lines),
        ):
            pts = world([r["points"] for r in chosen]).tolist()
            row[v] = compare(refs, pts, complete)
            pairs = line_match_pairs(valleys, pts)
            row[v + "MatchedMarks"] = [i + 1 for i, _ in pairs]
            row[v + "Tips"] = eave_arrivals(truth, chosen, pairs, roof.boundary, g)
        rows.append(row)
    if len(rows) != len(historic):
        raise ValueError("Missing a human drawing")
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(
        OUT / "human-edits.json",
        dict(
            checkpointSha256=card["checkpointSha256"],
            roofs=rows,
            totals=summarize(rows),
            allDirectCandidates=sum_counters(r["v8AllCandidates"] for r in rows),
        ),
    )
    print("signed", summarize(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "verify", "history", "local", "signal"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.stage == "calibrate":
        calibrate(args.workers)
    elif args.stage == "signal":
        signal(args.workers)
    elif args.stage == "local":
        local()
    else:
        evaluate(args.stage, args.workers)
