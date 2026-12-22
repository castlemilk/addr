"""Calibrate on development roofs, then compare v9, the edited filters and a fixed-decoder control."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from .. import roof_crest_detail as model
from .. import scene_roof_network as network
from ..evaluate_valleys import human_cases
from ..scene_training import atomic_json
from . import edit_crest_weights as train
from .edit_crest_weights import CHANNELS, REPORT, WORK
from .evaluate_roof_crests import OUT as PREVIOUS
from .evaluate_roof_crests import marks, read, score, summarize
from .prepare_direct_valleys import digest
from .prepare_roof_crests import jobs, roof_cases

GRID = np.arange(0.05, 0.951, 0.025)


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in ("head", "bias", "context")}


def immutable(path, role):
    checksum = digest(path)
    parent = model.REGISTRATION
    dest = parent.with_name(f"{parent.stem}-{role}-{checksum[:16]}{path.suffix}")
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        shutil.copyfile(path, tmp)
        os.replace(tmp, dest)
    if digest(dest) != checksum:
        raise ValueError("Frozen file hash differs")
    return dest.name, checksum


def calibrate(only_biases=False):
    import torch

    from .train_direct_valleys import state_hash

    state = read(WORK / "fit.json")
    net, _ = train.parent()
    artifact = torch.load(WORK / "edited.pt", weights_only=True, map_location="cpu")
    net.load_state_dict(artifact["state"])
    weights = arrays(WORK / "edited.npz")
    if state_hash(net) != state["editedState"]:
        raise ValueError("Editable checkpoint mismatch")
    np.testing.assert_array_equal(
        net.head.weight.detach().numpy()[list(model.ROWS), :, 0, 0], weights["head"]
    )
    np.testing.assert_array_equal(net.head.bias.detach().numpy()[list(model.ROWS)], weights["bias"])
    np.testing.assert_array_equal(artifact["nativeContext"], weights["context"])
    train_ids = set()
    valid_ids = set()
    for split, ids in (("train", train_ids), ("validation", valid_ids)):
        for p in (WORK / split).glob("*.npz"):
            if split == "train" and digest(p) != state["trainingSources"].get(p.name):
                raise ValueError("Fitting examples changed")
            with np.load(p) as z:
                for uid in z["ids"]:
                    key = (
                        "local"
                        if p.name.startswith("australian")
                        else ("Bern" if "bern" in p.stem else "Christchurch"),
                        str(uid),
                    )
                    if key in ids:
                        raise ValueError("Repeated physical training or validation roof")
                    ids.add(key)
    if train_ids & valid_ids:
        raise ValueError("Split overlap")
    thresholds = {}
    curves = {}
    for i, k in enumerate(model.KINDS):
        scores = []
        truth = []
        for p in sorted((WORK / "validation").glob("*.npz")):
            with np.load(p) as z:
                x, y = (z["point"], z["py"]) if i == 2 else (z["line"], z["y"][:, i])
                known = y >= 0
                x = x[known]
                truth.extend(y[known])
                logits = (
                    x[:, :CHANNELS] @ weights["head"][i]
                    + weights["bias"][i]
                    + x[:, CHANNELS:] @ weights["context"][i, : x.shape[1] - CHANNELS]
                )
                scores.extend(model.sigmoid(logits))
        y = np.asarray(truth)
        sc = np.asarray(scores)
        curve = []
        for t in GRID:
            selected = sc >= t
            hits = int(y[selected].sum())
            drawn = int(selected.sum())
            # A missing base-model line is worth recovering, with precision favoured on the extra proposals.
            beta = 0.75
            value = (1 + beta**2) * hits / max(1, beta**2 * y.sum() + drawn)
            curve.append(
                dict(
                    threshold=round(float(t), 3),
                    f075=float(value),
                    marked=int(y.sum()),
                    matched=hits,
                    drawn=drawn,
                )
            )
        curves[k] = curve
        thresholds[k] = max(curve, key=lambda v: (v["f075"], v["threshold"]))["threshold"]
    from . import balance_crest_edits

    bias_edits, final_state = balance_crest_edits.write_adjusted(thresholds)
    atomic_json(WORK / "operating.json", {"thresholds": thresholds})
    if only_biases:
        return
    position = read(WORK / "position-edit.json")
    if position["encoderSha256"] != digest(WORK / "encoder.onnx") or position[
        "sourceWeightsSha256"
    ] != digest(WORK / "balanced.npz"):
        raise ValueError("Summit position fit was made with different weights")
    position_weights = np.asarray(position["weights"], np.float32)
    if (
        position_weights.shape != (2,)
        or not np.isfinite(position_weights).all()
        or not np.isclose(position_weights.sum(), 1)
    ):
        raise ValueError("Invalid learned summit coordinates")
    balanced = arrays(WORK / "balanced.npz")
    train.write_atomic_npz(WORK / "positioned.npz", {**balanced, "position": position_weights})
    editable = torch.load(WORK / "balanced.pt", weights_only=True, map_location="cpu")
    editable["positionWeights"] = torch.from_numpy(position_weights)
    torch.save(editable, WORK / "positioned.pending.pt")
    os.replace(WORK / "positioned.pending.pt", WORK / "positioned.pt")
    card = dict(
        version="direct-roof-crests-v10",
        parentRegistrationSha256=digest(model.v9.REGISTRATION),
        thresholds=thresholds,
        change=state,
        biasEdits=bias_edits,
        finalState=final_state,
        positionEdit=position,
        completeDrawingValidation=read(WORK / "validation-bias.json"),
        biasFitCodeSha256=digest(balance_crest_edits.__file__),
        curves=curves,
        calibrationFiles={p.name: digest(p) for p in sorted((WORK / "validation").glob("*.npz"))},
        cohorts=dict(
            train=len(train_ids),
            validation=len(valid_ids),
            weakAustralian=read(WORK / "australian-sources.json")["roofCount"],
        ),
        codeSha256=digest(model.__file__),
        fitCodeSha256=digest(train.__file__),
    )
    for role, file, fn, sha in (
        ("native", "edited.npz", "reviewWeightsFile", "reviewWeightsSha256"),
        ("native", "positioned.npz", "weightsFile", "checkpointSha256"),
        ("editable", "positioned.pt", "trainingFile", "trainingFileSha256"),
        ("encoder", "encoder.onnx", "encoderFile", "encoderSha256"),
    ):
        card[fn], card[sha] = immutable(WORK / file, role)
    atomic_json(model.REGISTRATION, card)
    REPORT.mkdir(parents=True, exist_ok=True)
    atomic_json(REPORT / "local-training.json", read(WORK / "australian-sources.json"))
    print("registered", thresholds, card["cohorts"], flush=True)


def same_frame(photo, roof, g, refs, checked, classifier, control=False):
    engine, weights, card = model.deployed(model.REGISTRATION.read_bytes())
    before = model.v9.predict(photo, roof, g)
    evidence = model.evidence(photo, roof, g, engine)
    drawing = model.drawings(before, evidence, weights, card, g, roof)
    lines, apexes = drawing["lines"], drawing["apexes"]
    review = drawing["reviewCrests"]
    if [line_row for line_row in before["lines"] if line_row["kind"] == "valley"] != [
        line_row for line_row in lines if line_row["kind"] == "valley"
    ]:
        raise ValueError("Valleys changed")
    row = dict(
        previous=score(refs, before["lines"], before["apexes"], g, checked, classifier),
        edited=score(refs, lines, apexes, g, checked, classifier),
        review=score(refs, review["lines"], review["apexes"], g, checked, classifier),
        valleys=sum(line_row["kind"] == "valley" for line_row in lines),
    )
    if control:
        # Exactly the same geometry, native context coefficients, ranking logic and thresholds.
        # Restore only the 84 published kernel coefficients and three original biases.
        orig = arrays(WORK / "unmodified.npz")
        restored = {**weights, "head": orig["head"], "bias": orig["bias"]}
        line_row, p = model.extend(
            before, model.corrections(evidence, restored), card["thresholds"], g
        )
        p = model.correct_apex_positions(
            before["apexes"], p, g, card["positionEdit"]["radius"], weights["position"], roof
        )
        row["restoredFilters"] = score(refs, line_row, p, g, checked, classifier)
    return row, before, drawing


def test_area(job):
    cv2.setNumThreads(1)
    rows = []
    for uid, photo, roof, g, refs, _, classifier in roof_cases(job):
        is_bern = job[1].endswith("bern")
        control = int.from_bytes(hashlib.sha256(str(uid).encode()).digest()[:4], "big") % 8 == 0
        r, _, _ = same_frame(photo, roof, g, refs, is_bern, classifier, control)
        rows.append(
            dict(area=job[0], country="Bern" if is_bern else "Christchurch", id=str(uid), **r)
        )
    print("scored", job, len(rows), flush=True)
    return rows


def overall(rows):
    out = summarize(rows)
    out["review"] = summarize([{**r, "edited": r["review"]} for r in rows])["edited"]
    ctrl = [{**r, "previous": r["restoredFilters"]} for r in rows if "restoredFilters" in r]
    if ctrl:
        out["identicalDecoderControl"] = {"roofs": len(ctrl), **summarize(ctrl)}
    return out


def test(workers):
    previous = read(PREVIOUS / "test.json")
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for subset in pool.map(test_area, jobs("test")) for r in subset]
    uid = {(r["country"], r["id"]) for r in rows}
    prior = json.loads(gzip.decompress((PREVIOUS / "per-roof.json.gz").read_bytes()))
    if len(uid) != len(rows) or uid != {(r["country"], r["id"]) for r in prior}:
        raise ValueError("Regional benchmark changed")
    for path in [*(WORK / "train").glob("*.npz"), *(WORK / "validation").glob("*.npz")]:
        with np.load(path) as z:
            country = "Bern" if "bern" in path.stem else "Christchurch"
            if {(country, str(i)) for i in z["ids"]} & uid:
                raise ValueError("Training leakage")
    totals = overall(rows)
    for k in model.KINDS:
        for key in ("marked", "matched", "missed", "unmatched"):
            if totals["previous"][k][key] != previous["totals"]["edited"][k][key]:
                raise ValueError("V9 comparison did not reproduce")
    path = REPORT / "per-roof.json.gz"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0))
    os.replace(tmp, path)
    atomic_json(
        REPORT / "test.json",
        dict(
            checkpointSha256=read(model.REGISTRATION)["checkpointSha256"],
            roofs=len(rows),
            totals=totals,
            byCountry={
                k: overall([r for r in rows if r["country"] == k]) for k in ("Bern", "Christchurch")
            },
            valleys=sum(r["valleys"] for r in rows),
            rowsSha256=digest(path),
        ),
    )


def local():
    rows = []
    baseline = {r["object"]: r for r in read(PREVIOUS / "local.json")["roofs"]}
    for rec, scene, obj, labels, checked, photo in human_cases(Path("data")):
        old = baseline[obj["id"]]
        g = network.grid(scene)[1]
        if (
            old["sourceSha256"] != scene["image_sha256"]
            or old["referenceSha256"] != rec["reviewSha256"]
        ):
            raise ValueError("Signed reference changed")
        fr = np.asarray(scene["pixel_to_meters"])
        inv = np.linalg.inv(fr[:2])
        refs = {
            k: [((np.asarray(pts) - fr[2]) @ inv).tolist() for typ, pts in labels if typ == k]
            for k in ("ridge", "hip", "valley")
        }
        refs["apex"] = None
        roof = Polygon(obj["ring"], obj.get("holes") or [])
        row, b, d = same_frame(photo, roof, g, refs, checked, None, True)
        if row["previous"] != old["edited"]:
            raise ValueError("Signed V9 comparison changed")
        rows.append(
            dict(
                scene=old["scene"],
                object=obj["id"],
                address=old["address"],
                complete=checked,
                fullPhoto=old["sourceSha256"],
                human=old["referenceSha256"],
                apexBefore=len(b["apexes"]),
                apexAfter=len(d["apexes"]),
                **row,
            )
        )
    atomic_json(
        REPORT / "local.json",
        dict(
            checkpointSha256=read(model.REGISTRATION)["checkpointSha256"],
            totals=overall(rows),
            roofs=rows,
        ),
    )
    here = PREVIOUS.parent
    case = read(here / "cambridge-hips/detector-input.json")
    p = here / "cambridge-hips/original.png"
    history = read(here / "cambridge-network/historical-marks.json")
    if digest(p) != case["sourceSha256"] or digest(p) != history["sourceSha256"]:
        raise ValueError("Archived photo changed")
    refs = {k: marks(history["lines"], k) for k in ("ridge", "valley", "hip")}
    refs["apex"] = None
    with Image.open(p) as im:
        row, b, d = same_frame(
            im.convert("RGB"),
            Polygon(case["eave"]["ring"], case["eave"]["holes"]),
            case["gsd"],
            refs,
            False,
            None,
            True,
        )
    if row["previous"] != read(PREVIOUS / "cambridge.json")["edited"]:
        raise ValueError("V9 Cambridge comparison changed")
    atomic_json(
        REPORT / "cambridge.json",
        dict(
            checkpointSha256=read(model.REGISTRATION)["checkpointSha256"],
            sourceSha256=digest(p),
            reference=history["provenance"],
            before=b,
            after=d,
            **row,
        ),
    )
    print("scored signed and archived local references", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["biases", "calibrate", "test", "local"])
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    if a.action in ("biases", "calibrate"):
        calibrate(only_biases=a.action == "biases")
    elif a.action == "local":
        local()
    else:
        test(a.workers)
