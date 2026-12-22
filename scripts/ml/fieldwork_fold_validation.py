"""Prepare clean, address-linked Fieldwork images and score separately frozen predictions after review."""

import argparse
import fcntl
import hashlib
import json
import math
import sqlite3
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, shape

from . import fieldwork_review as fw
from . import validate_scene_folds as validation
from .experiments.roof_benchmark import fieldwork_graphs
from .fieldwork_feedback import _atomic_bytes
from .mooroolbark_register import BASE
from .query_scene_folds import query
from .scene_experiment import digest
from .scene_training import atomic_json


def read(file):
    return json.loads(file.read_bytes())


def stage(root, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _stage(root, out)


def _stage(root, out):
    data = root / "data"
    with sqlite3.connect((root / BASE / "current.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = list(db.execute("""SELECT pfi,title,government_property,scene,aerial_id,iou FROM coverage
            WHERE active AND numbered AND inside_boundary AND address_result='both_sources' AND iou >= 0.7
            AND pin_count=1 ORDER BY pfi"""))
        frequency = Counter(r[0] for r in db.execute("SELECT aerial_id FROM coverage WHERE active AND numbered AND aerial_id IS NOT NULL"))
    pool, known = [], {}
    for row in rows:
        rid = row["aerial_id"]
        if frequency[rid] != 1:
            continue
        s, oid = rid.split("/")
        if s not in known:
            latest = read(data / "scenes" / s / "latest.json")
            known[s] = (latest, read(data / "roof-network" / s / (latest["model_signature"] + ".json")))
        scene, cache = known[s]
        if cache["identity"]["image"] != scene["image_sha256"]:
            raise ValueError("Source changed")
        result = cache["objects"][oid]
        if not result.get("before"):
            continue
        key = hashlib.sha256(("fieldwork-folds-01|" + rid).encode()).hexdigest()
        pool.append((key, dict(row), result))
    # Pre-declared strata: near and far movements in each pitched family, plus two controls.
    strata = [(status, family, side) for family in ("gabled", "hipped", "mixed")
              for status, side in (("optical_fit", "lower"), ("optical_fit", "upper"))]
    strata += [("original", None, None), ("topology_guard", None, None)]
    selected, used = [], set()
    for status, family, side in strata:
        options = [p for p in pool if p[2]["status"] == status and p[1]["scene"] not in used
                   and (family is None or family == p[2]["family"])]
        if family:
            threshold = float(np.median([p[2]["maximumMoveM"] for p in pool if p[2]["status"] == status and p[2]["family"] == family]))
            options = [p for p in options if (p[2]["maximumMoveM"] <= threshold if side == "lower" else p[2]["maximumMoveM"] > threshold)]
        key, row, result = min(options, key=lambda p: p[0])
        used.add(row["scene"])
        selected.append((key, row, result))
    items, predictions, photos = [], {}, {}
    for key, row, result in sorted(selected):
        s, oid = row["aerial_id"].split("/")
        scene, _ = known[s]
        # This published cohort measures the frozen optical fitter. Later AI
        # reviews of its photos are different predictions and need a new cohort.
        reviewed = query(data, s, oid, scene["model_signature"], include_review=False)
        if any(reviewed.get(field) != result.get(field) for field in ("before", "revised", "junctions", "status")):
            raise ValueError("The live proposal differs from the batch being frozen")
        result = reviewed
        obj = next(o for o in scene["objects"] if o["id"] == oid)
        xs, ys = np.asarray(obj["ring"]).T
        pad = max(8, float(max(np.ptp(xs), np.ptp(ys))) * 0.16)
        x, y = max(0, math.floor(xs.min() - pad)), max(0, math.floor(ys.min() - pad))
        w, h = min(scene["image_width"], math.ceil(xs.max() + pad)) - x, min(scene["image_height"], math.ceil(ys.max() + pad)) - y
        imgsha = scene["image_sha256"]
        original = fw.crop_png(data / "scenes" / s / (imgsha + ".png"), (x, y, w, h))
        source = fw.sha256(original)
        uid = "roof-graph-blind-" + key[:10] + "-" + source[:8]
        chip = out / (uid + ".png")
        photos[chip] = original
        meta = {"pfi": row["pfi"], "propertyId": row["government_property"], "physicalRoofId": row["aerial_id"],
                "sceneId": s, "sourceCropSha256": source, "base": {"imageSha256": imgsha, "modelSignature": scene["model_signature"]},
                "crop": {"x0": x, "y0": y, "width": w, "height": h, "sourceImageSha256": imgsha,
                         "sourceWidth": scene["image_width"], "sourceHeight": scene["image_height"]},
                "worklist": "independent-roof-graph", "proposalId": uid}
        title = row["title"].split(" MOOROOLBARK")[0].title()
        items.append({"id": uid, "title": title + " · Independent roof drawing", "original": chip.name, "assets": [],
                      "metadata": meta, "notes": "Use the original aerial to draw the visible ridges, hips and valleys of the building centred in the image. Mark uncertain seams separately. Mark the review complete when you have checked the whole roof."})
        predictions[uid] = {"address": title, "aerialId": row["aerial_id"], "addressPfi": row["pfi"],
                            "property": row["government_property"], "mappedAerialIoU": row["iou"],
                            "signature": scene["model_signature"], "sourceSha256": source, "crop": meta["crop"],
                            "pixelToMeters": scene["pixel_to_meters"], "drawing": result}
    manifest = out / "manifest.json"
    frozen = out / "frozen-predictions.json"
    if frozen.exists() and read(frozen) != predictions:
        raise ValueError("This batch already has a frozen prediction. Use a new output directory.")
    for chip, original in photos.items():
        if chip.exists() and chip.read_bytes() != original:
            raise ValueError("A blind original changed on disk")
    for chip, original in photos.items():
        if not chip.exists():
            _atomic_bytes(chip, original)
    if not frozen.exists():
        atomic_json(frozen, predictions)
    atomic_json(manifest, {"set": "mooroolbark-fold-validation-01", "items": items})
    result = fieldwork_graphs.stage(manifest, out / "fieldwork", root)
    atomic_json(out / "stage.json", {**result, "predictionSha256": digest(frozen)})
    return result


def score(frozen, items, receipt):
    release = read(receipt)
    predictions = read(frozen)
    if release["frozenPredictionsSha256"] != digest(frozen) or {
        r["id"]: r["sourceSha256"] for r in release["items"]
    } != {uid: p["sourceSha256"] for uid, p in predictions.items()}:
        raise ValueError("The frozen predictions or image identities changed since publication")
    results, pending = [], []
    for uid, prediction in predictions.items():
        file = items / (uid + ".json")
        item = read(file) if file.exists() else {}
        if not item:
            pending.append(uid)
            continue
        meta = item.get("metadata", {}).get("addr", {})
        if (item.get("id") != uid or item.get("projectId") != fw.DEFAULT_PROJECT
                or item["source"]["sha256"] != prediction["sourceSha256"] or meta.get("crop") != prediction["crop"]
                or meta.get("worklist") != "independent-roof-graph"
                or meta.get("base", {}).get("modelSignature") != prediction["signature"]):
            raise ValueError("Human drawing is registered to a different roof or source")
        if item.get("status") != "approved":
            pending.append(uid)
            continue
        crop = prediction["crop"]
        def to_meters(xy, affine=prediction["pixelToMeters"]):
            return (np.c_[xy, np.ones(len(xy))] @ affine).tolist()
        references = []
        for mark in item["annotations"]:
            if fw._overrides(mark).get("status") in ("rejected", "superseded"):
                continue
            prefix = fw.DEFAULT_PROJECT + "-roof-"
            kind = mark["labelId"].removeprefix(prefix)
            if not mark["labelId"].startswith(prefix) or kind not in ("ridge", "valley", "hip"):
                continue
            geometry = shape(mark["geometry"])
            if not isinstance(geometry, LineString) or geometry.is_empty:
                raise ValueError("Expected a native line annotation")
            points = np.asarray(geometry.coords)
            if not np.isfinite(points).all() or (points < 0).any() or (points > 1).any():
                raise ValueError("Human drawing lies outside the registered crop")
            native = points * [crop["width"], crop["height"]] + [crop["x0"], crop["y0"]]
            metric = to_meters(native)
            references.extend((kind, [a, b]) for a, b in pairwise(metric))
        if not references:
            pending.append(uid)
            continue
        results.append({"id": uid, "typedStrokes": len(references), "reviewRevision": item["revision"],
                        "scores": validation.compare(prediction["drawing"], references, to_meters)})
    return {"predictionSha256": digest(frozen), "pending": pending, "scored": results, "totals": validation.totals(results)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    prepare = subs.add_parser("stage")
    prepare.add_argument("--out", type=Path, required=True)
    assess = subs.add_parser("score")
    assess.add_argument("--frozen", type=Path, required=True)
    assess.add_argument("--items", type=Path, required=True)
    assess.add_argument("--receipt", type=Path, required=True)
    assess.add_argument("--out", type=Path, required=True)
    assess.add_argument("--refresh", action="store_true", help="Fetch the listed Fieldwork items before scoring")
    args = p.parse_args()
    if args.action == "stage":
        print(stage(Path("."), args.out))
    else:
        if args.refresh:
            from .commercial_outline_corrections import client, get
            api = client()
            args.items.mkdir(parents=True, exist_ok=True)
            for registered in read(args.receipt)["items"]:
                uid = registered["id"]
                if not fw.ID_PATTERN.fullmatch(uid):
                    raise ValueError("Invalid registered review ID")
                atomic_json(args.items / (uid + ".json"), get(api, "GetItem", {"id": uid})["item"])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.out, score(args.frozen, args.items, args.receipt))
