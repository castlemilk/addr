"""Replay frozen archived roof eaves on the five previously benchmarked human line edits."""

import argparse
import hashlib
import json
import math
import os
import signal
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.affinity import translate
from shapely.errors import GEOSException
from shapely.geometry import Polygon, shape

from ... import reference_agreement as agreement
from ...scene_experiment import digest
from . import pilot_details, reviews, structure

SUMMARY = Path(".run/roof-use-benchmark-20261120/summary.json")
OUT = Path(".run/mooroolbark-pilot-model-03/historical-lines")
IDENTIFIERS = (
    "reference",
    "scene",
    "review_object",
    "model_object",
    "model_sha256",
    "image_sha256",
)
MARGIN = 32
MODELS = ("archived", "candidate")


def read(path):
    return json.loads(path.read_bytes())


def freeze(path, value):
    """Publish one complete immutable file, also allowing identical reruns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(raw)
    try:
        try:
            os.link(handle.name, path)
        except FileExistsError as exc:
            if path.read_bytes() != raw:
                raise ValueError(
                    f"Different frozen content at {path}. Use a new output directory."
                ) from exc
    finally:
        Path(handle.name).unlink()
    return digest(path)


def manifest(summary, out):
    rows = [{k: row[k] for k in IDENTIFIERS} for row in read(summary)["reviewed_lines"]["rows"]]
    if len(rows) != 5 or len({r["reference"] for r in rows}) != 5:
        raise ValueError("Expected the five distinct historical reference rows")
    return freeze(out / "manifest.json", {"summary_sha256": digest(summary), "rows": rows})


def archived_scene(root, row):
    directory = root / "data/scenes" / row["scene"]
    for path in sorted((directory / "models").glob("*.json")):
        if digest(path) == row["model_sha256"]:
            return path, read(path)
    raise ValueError("No archived scene has the prior benchmark model hash")


def infer(root, row):
    archive, scene = archived_scene(root, row)
    image_path = archive.parent.parent / (row["image_sha256"] + ".png")
    if scene["id"] != row["scene"] or scene["image_sha256"] != row["image_sha256"]:
        raise ValueError("Archived scene/image identity mismatch")
    if not image_path.is_file() or digest(image_path) != row["image_sha256"]:
        raise ValueError("Original image missing or hash mismatch")
    matches = [o for o in scene["objects"] if o["id"] == row["model_object"]]
    if len(matches) != 1:
        raise ValueError("Expected exactly one archived model object")
    obj = matches[0]
    if (
        obj.get("geometry_reviewed")
        or obj.get("source") != "sam3-text-onnx"
        or obj.get("roof_geometry_source") != "image-guided-prior"
        or obj.get("kind") != "building"
    ):
        raise ValueError("Archived object lacks the original unreviewed machine provenance")
    frame = np.array(scene["pixel_to_meters"], dtype=float)
    axes = frame[:2]
    gsd = math.sqrt(abs(np.linalg.det(axes)))
    # A dimensionless tolerance also admits small non-orthogonality in georeferenced grids.
    if (
        frame.shape != (3, 2)
        or gsd <= 0
        or not np.allclose(axes @ axes.T / gsd**2, np.eye(2), rtol=0, atol=0.005)
    ):
        raise ValueError("Unsupported metric pixel grid")
    eave = Polygon(obj["ring"], obj.get("holes", []))
    x0, y0, x1, y1 = eave.bounds
    with Image.open(image_path) as original:
        bounds = (
            max(0, math.floor(x0) - MARGIN),
            max(0, math.floor(y0) - MARGIN),
            min(original.width, math.ceil(x1) + MARGIN),
            min(original.height, math.ceil(y1) + MARGIN),
        )
        crop = original.crop(bounds).convert("RGB")
    candidate = []
    status, failure = None, None
    try:
        signal.setitimer(signal.ITIMER_REAL, 35)
        proposal = pilot_details.image_proposal(crop, translate(eave, -bounds[0], -bounds[1]), gsd)
        status = proposal["status"]
        for f in proposal["features"]:
            if f["kind"] not in reviews.KINDS:
                continue
            points = np.asarray(shape(f["geometry"]).coords) + bounds[:2]
            if len(points) != 2:
                raise ValueError("Expected a two-point roof line in the native grid")
            candidate.append([(np.c_[points, np.ones(len(points))] @ frame).tolist(), f["kind"]])
    except (TimeoutError, RuntimeError, ArithmeticError, ValueError, GEOSException) as exc:
        status, failure, candidate = "unresolved", str(exc), []
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return {
        "scene_title": scene.get("title"),
        "archive": str(archive.relative_to(root)),
        "status": "bound",
        "candidate_status": status,
        "candidate_error": failure,
        "candidate": candidate,
        "archived": [v for v in agreement.model_lines(obj) if v[1] in reviews.KINDS],
        "pixel_to_meters": frame.tolist(),
        "crop_box_xyxy": bounds,
        "gsd_m": gsd,
        "crop_rgb_sha256": hashlib.sha256(crop.tobytes()).hexdigest(),
        "crop_size": list(crop.size),
        "eave": {"ring": obj["ring"], "holes": obj.get("holes", [])},
        "line_frame": "original scene local metres",
    }


def predict(root, out):
    path = out / "manifest.json"
    run = read(path)
    files = [
        Path(__file__),
        Path(pilot_details.__file__),
        Path(structure.__file__),
        Path(reviews.__file__),
    ]
    ml = Path(structure.__file__).resolve().parents[2]
    files.extend(
        ml / name
        for name in (
            "scene_roof.py",
            "roof_form.py",
            "roof_structure.py",
            "roof_topology.py",
            "roof_line_fit.py",
            "roof_optical_guidance.py",
            "roof_wings.py",
            "rooflines.py",
        )
    )
    recipe = {p.name: digest(p) for p in files}
    index = {"manifest_sha256": digest(path), "recipe": recipe, "margin_px": MARGIN, "rows": {}}
    handler = signal.signal(signal.SIGALRM, structure.timeout_handler)
    try:
        for row in run["rows"]:
            dest = out / "predictions" / (row["reference"] + ".json")
            try:
                result = infer(root, row)
            except (OSError, KeyError, ValueError, GEOSException) as exc:
                result = {"status": "input_mismatch", "reason": str(exc)}
            index["rows"][row["reference"]] = freeze(dest, {**row, **result})
    finally:
        signal.signal(signal.SIGALRM, handler)
    return freeze(out / "predictions.json", index)


def measures(reference_count, proposed, matched):
    return {
        "references": reference_count,
        "proposals": proposed,
        "matches": matched,
        "completeness": matched / reference_count if reference_count else None,
        "matched_proposal_fraction": matched / proposed if proposed else None,
    }


def aggregate(rows):
    result = {"graphs": len(rows)}
    for model in MODELS:
        values = {}
        for k in (*reviews.KINDS, "total"):
            parts = [r[model][k] for r in rows] if k != "total" else list(values.values())
            values[k] = measures(
                *(sum(p[key] for p in parts) for key in ("references", "proposals", "matches"))
            )
        result[model] = values
    return result


def score(root, summary, out):
    run = read(out / "manifest.json")
    index = read(out / "predictions.json")
    if (
        digest(summary) != run["summary_sha256"]
        or digest(out / "manifest.json") != index["manifest_sha256"]
    ):
        raise ValueError("Manifest or prior benchmark changed")
    predictions = []
    for row in run["rows"]:
        path = out / "predictions" / (row["reference"] + ".json")
        if digest(path) != index["rows"][row["reference"]]:
            raise ValueError("Frozen predictions changed")
        prediction = read(path)
        if any(row[k] != prediction[k] for k in IDENTIFIERS):
            raise ValueError("Prediction row identity changed")
        predictions.append(prediction)

    # The reference store is opened only after every prediction has been frozen and verified.
    prior = {r["reference"]: r for r in read(summary)["reviewed_lines"]["rows"]}
    database = root / "data/reviews/eyes/eyes.sqlite"
    rows = []
    with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        for p in predictions:
            ref = p["reference"]
            row = {
                "reference": ref,
                "scene": p["scene"],
                "model_object": p["model_object"],
                "scene_title": p.get("scene_title"),
                "status": p["status"],
            }
            rows.append(row)
            if p["status"] != "bound":
                row["reason"] = p["reason"]
                continue
            stored = db.execute(
                'SELECT payload FROM "references" WHERE ref_id=? AND scene_id=? AND object_id=? '
                "AND tier IN ('T1','T2') AND source_kind='review'",
                (ref, p["scene"], p["review_object"]),
            ).fetchone()
            payload = json.loads(stored[0]) if stored else {}
            if not (
                payload.get("image_sha256") == p["image_sha256"]
                and payload.get("independent_geometry")
                and payload.get("provenance") == "review:roof_line_edits"
                and payload.get("geometry_local_m")
            ):
                row.update(
                    status="reference_mismatch", reason="Missing same-image independent line edit"
                )
                continue
            _, scene = archived_scene(root, p)
            edges = agreement.reference_edges({"scene_id": p["scene"], "payload": payload}, scene)
            if (
                not edges
                or len(edges) != len(payload["edges"])
                or any(e.get("a_xy_m") is None or e.get("b_xy_m") is None for e in payload["edges"])
            ):
                row.update(
                    status="reference_mismatch", reason="Incomplete exact local-metre endpoints"
                )
                continue
            row.update(
                status="scored",
                checked=payload.get("checked") is True,
                reference_payload_sha256=hashlib.sha256(stored[0].encode()).hexdigest(),
                candidate_status=p["candidate_status"],
            )
            for model in MODELS:
                counts = {}
                for k in reviews.KINDS:
                    targets = [xy for xy, kind in edges if kind == k]
                    proposals = [xy for xy, kind in p[model] if kind == k]
                    counts[k] = measures(
                        len(targets),
                        len(proposals),
                        reviews.unique_line_matches(targets, proposals),
                    )
                row[model] = counts
            historic = prior[ref]
            row["reproduces_historical_baseline"] = row["checked"] == historic[
                "linework_checked"
            ] and all(
                (n["references"], n["proposals"], n["matches"])
                == tuple(
                    historic["by_kind"][k][field]
                    for field in ("reviewed", "proposed", "unique_matches")
                )
                for k, n in row["archived"].items()
            )
    scored = [r for r in rows if r["status"] == "scored"]
    report = {
        "scope": "Regression only on five previously seen same-photo graphs. No tuning or holdout estimate.",
        "units": "original scene local metres",
        "margin_px": MARGIN,
        "metric": {
            "one_to_one_typed": True,
            "distance_m": agreement.LINE_DISTANCE_M,
            "angle_deg": agreement.LINE_ANGLE_DEG,
            "minimum_fraction_both_lengths": 0.5,
        },
        "limits": "Four historical partial graphs can omit real lines. Matched-proposal fraction on partial graphs is descriptive.",
        "manifest_sha256": index["manifest_sha256"],
        "predictions_sha256": digest(out / "predictions.json"),
        "rows": rows,
        "all": aggregate(scored),
        "fully_checked": aggregate([r for r in scored if r["checked"]]),
        "partial": aggregate([r for r in scored if not r["checked"]]),
    }
    return freeze(out / "results.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["manifest", "predict", "score", "all"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.phase in ("manifest", "all"):
        print("manifest", manifest(args.summary, args.out), flush=True)
    if args.phase in ("predict", "all"):
        print("predictions", predict(args.root, args.out), flush=True)
    if args.phase in ("score", "all"):
        print("results", score(args.root, args.summary, args.out), flush=True)
