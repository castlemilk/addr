"""Compare frame and neighbourhood scale corrections on frozen predictions."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..tiles import WORLD_SPAN_M, lonlat_to_tile_xy
from . import check_tree_aerial as frame
from . import tree_aerial as air
from . import tree_height_data as data
from .check_tree_heights import height_bands
from .tree_heights import metrics, paired

# Keep an outline's own reference out of the search in every image.
MAX_DISTANCE_M = 120
MIN_SAMPLES = 5


def ground_xy(centre):
    return lonlat_to_tile_xy(centre["lon"], centre["lat"], 17)


def scales(outlines, positions):
    """One radius ratio per survey point. Coordinates are used only for distance."""
    ratios, locations = [], []
    seen = set()
    for row in outlines:
        uid = row.get("referenceId")
        if not uid:
            continue
        if uid in seen:
            raise ValueError("Duplicate scale anchor")
        seen.add(uid)
        lon, lat, radius = positions[uid]
        ratio = radius / row["inputs"]["radius"]
        if not 0.65 < ratio < 1.51:
            raise ValueError("Incompatible matched size")
        locations.append(lonlat_to_tile_xy(lon, lat, 17))
        ratios.append(ratio)
    if not locations:
        return [(None, 0)] * len(outlines)
    anchor = np.asarray(locations)
    tree = cKDTree(anchor)
    centres = np.array([ground_xy(r["centre"]) for r in outlines])
    unit = np.cos(np.radians([r["centre"]["lat"] for r in outlines])) * (WORLD_SPAN_M / 2**17)
    indices = tree.query_ball_point(centres, MAX_DISTANCE_M / unit, return_sorted=True)
    result = []
    ratios = np.asarray(ratios)
    for centre, metres, ids in zip(centres, unit, indices, strict=True):
        dist = np.linalg.norm(anchor[ids] - centre, axis=1) * metres
        context = ratios[ids][dist >= data.INNER_M]
        n = len(context)
        result.append((float(np.median(context)) if n >= MIN_SAMPLES else None, n))
    return result


def spatial_rows(transfer, source):
    """Read only position and radius for existing comparison matches."""
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        positions = {
            r["referenceId"]: db.execute(
                "SELECT lon,lat,radius FROM tree WHERE ufi=?", (r["referenceId"],)
            ).fetchone()
            for r in transfer["outlines"]
            if r.get("referenceId")
        }
    rows = [r for r in transfer["outlines"] if r.get("centre") and r.get("inputs")]
    by_key = {(r["scene"], r["id"]): r for r in rows}
    groups = {tuple(k): g for g in transfer["repeats"] for k in g}
    for key, row in by_key.items():
        if uid := row.get("referenceId"):
            x, y, _ = positions[uid]
            anchor = lonlat_to_tile_xy(x, y, 17)
            for k in groups.get(key, [key]):
                centre = by_key[tuple(k)]["centre"]
                unit = math.cos(math.radians(centre["lat"])) * (WORLD_SPAN_M / 2**17)
                if math.dist(ground_xy(centre), anchor) * unit >= data.INNER_M:
                    raise ValueError("An anchor could enter its own context")
    updated = {
        (row["scene"], row["id"]): {**row, "scale": scale, "others": n}
        for row, (scale, n) in zip(rows, scales(rows, positions), strict=True)
    }
    return [updated.get((r["scene"], r["id"]), r) for r in transfer["outlines"]]


def unused_window(centre, fitted_tiles):
    """Conservative guard on every sample including bilinear interpolation borders."""
    z = air.photo.ZOOM
    x, y = lonlat_to_tile_xy(**centre, z=z)
    margin = 17 / (WORLD_SPAN_M * math.cos(math.radians(centre["lat"])) / (2**z))
    return not any(
        f"{air.photo.LAYER}/{z}/{i}/{j}.png" in fitted_tiles
        for i in range(int(x - margin), int(x + margin) + 1)
        for j in range(int(y - margin), int(y + margin) + 1)
    )


def edge_references(rows, source, used, fitted_tiles):
    """Use unused labels from the edges of the two previous check regions.

    Select matches by their survey geometry, never by the size of the error.
    Neither native model nor aerial fit used these boundary trees as targets.
    These are additional labels in familiar areas, not new geography.
    """
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        result = {}
        for row in rows:
            uid = row.get("referenceId")
            if not uid or uid in used or not row.get("centre"):
                continue
            lon, lat, height = db.execute(
                "SELECT lon,lat,height FROM tree WHERE ufi=?", (uid,)
            ).fetchone()
            x, y = lonlat_to_tile_xy(lon, lat, 17)
            cell = f"z17:{int(x)}:{int(y)}"
            if not (air.north(cell) or int(x) >= data.EAST_COLUMN):
                continue
            scale = WORLD_SPAN_M * math.cos(math.radians(lat)) / (2**17)
            if min(x % 1, 1 - x % 1, y % 1, 1 - y % 1) * scale > data.OUTER_M + 2:
                continue
            count = db.execute(
                "SELECT COUNT(*) FROM tree WHERE lon=? AND lat=?", (lon, lat)
            ).fetchone()[0]
            if count != 1 or height is None or not 1.5 <= height <= 45:
                continue
            if not unused_window(row["centre"], fitted_tiles):
                continue
            if uid in result:
                raise ValueError("Repeated edge reference")
            result[uid] = {"cell": cell, "height": height}
        return result


def key(row):
    return row["scene"], row["id"]


def compare(rows, references, original, predictions):
    """Use one view per matched reference and keep each method's fallbacks."""
    old = {key(r): r for r in original}
    if len(old) != len(rows) or len(set(map(key, rows))) != len(rows):
        raise ValueError("Invalid input coverage")
    cells, y = [], []
    estimates = {k: [] for k in ("prior", "frameSize", "frameAerial", "localSize", "localAerial")}
    for r, pred in zip(rows, predictions, strict=True):
        prev = old[key(r)]
        if key(r) != key(pred) or prev["prior"] != r["prior"] or pred["prior"] != r["prior"]:
            raise ValueError("Unbound or inconsistent comparison")
        ref = references.get(r.get("referenceId"))
        if ref is None:
            continue
        y.append(ref["height"])
        cells.append(ref["cell"])
        estimates["prior"].append(r["prior"])
        for prefix, result in [("frame", prev), ("local", pred)]:
            estimates[prefix + "Size"].append(result.get("scaleOnly", r["prior"]))
            estimates[prefix + "Aerial"].append(result.get("aerial", r["prior"]))
    if len(y) != len(references) or not y:
        raise ValueError("Missing edge observations")
    target = np.array(y)
    est = {k: np.array(v) for k, v in estimates.items()}
    return {
        "n": len(y),
        "cells": len(set(cells)),
        "matches": dict(Counter("north" if air.north(c) else "east" for c in cells)),
        "scores": {k: metrics(v, target) for k, v in est.items()},
        "heightBands": height_bands(target, est),
        "gain95": {
            "over" + k[0].upper() + k[1:]: paired(
                cells, abs(v - target), abs(est["localAerial"] - target)
            )
            for k, v in est.items()
            if k != "localAerial"
        },
    }


def run(frame_dir, map_dir, source, archive_path):
    model_dir = frame_dir.parent.parent
    run_dir = model_dir.parent.parent
    if data.sha(frame_dir / "report.json")[:16] != frame_dir.name:
        raise ValueError("Changed frame comparison")
    frame_report = json.loads((frame_dir / "report.json").read_bytes())
    bound = frame.bound_file
    report = json.loads(bound(model_dir / "report.json", frame_report["modelSha256"]).read_bytes())
    outlines = bound(map_dir / "observations.json", frame_report["observationsSha256"])
    transfer = json.loads(outlines.read_bytes())
    manifest = json.loads(bound(run_dir / "corpus.json", report["corpusSha256"]).read_bytes())
    if transfer["corpusSha256"] != report["corpusSha256"]:
        raise ValueError("Aerial model and outlines belong to different runs")
    bound(source, report["sourceSha256"])
    original = bound(frame_dir / "predictions.jsonl", frame_report["predictionsSha256"])
    baseline = [json.loads(line) for line in original.read_bytes().splitlines()]
    weights = frame.read_model(model_dir, report)
    fitted = json.loads(bound(model_dir / "tiles.json", report["tilesSha256"]).read_bytes())
    previous = json.loads(bound(frame_dir / "tiles.json", frame_report["tilesSha256"]).read_bytes())
    archive = air.photo.Archive(archive_path)
    index = dict(archive.index.values())
    if archive.source != report["imagery"] or any(
        index.get(k) != v for table in (fitted, previous) for k, v in table.items()
    ):
        raise ValueError("Use the original aerial archive")
    cv2.setNumThreads(1)
    spatial = spatial_rows(transfer, source)
    spatial.sort(
        key=lambda r: (
            int(r.get("centre", {}).get("lon", 0) * 1000),
            r.get("centre", {}).get("lat", 0),
        )
    )
    predictions = frame.application(archive, report, weights, spatial)
    stability = frame.repeatability(
        spatial, predictions, transfer["repeats"], transfer["summary"]["unmatched"]
    )
    # Read historical targets only after the spatial predictions are final.
    used = {r["ufi"] for split in data.SPLITS for r in data.part(run_dir, manifest, split)}
    references = edge_references(spatial, source, used, fitted)
    bound(source, report["sourceSha256"])
    result = {
        "status": "development-only",
        "heightVerified": False,
        "sourceSha256": report["sourceSha256"],
        "modelSha256": frame_report["modelSha256"],
        "frameReportSha256": data.sha(frame_dir / "report.json"),
        "method": {"minOthers": MIN_SAMPLES, "innerM": data.INNER_M, "outerM": MAX_DISTANCE_M},
        "estimated": sum("aerial" in r for r in predictions),
        "fallback": dict(Counter(r["fallback"] for r in predictions if "fallback" in r)),
        "repeatability": stability,
        "edge": compare(spatial, references, baseline, predictions),
        "code": {
            p.name: data.sha(p)
            for p in (Path(__file__), Path(frame.__file__), Path(data.__file__), Path(air.__file__))
        },
    }
    output = frame_dir / "neighbourhood"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        (stage / "tiles.json").write_bytes(data.encode(archive.used))
        (stage / "edge.json").write_bytes(data.encode(sorted(references)))
        with (stage / "predictions.jsonl").open("xb") as f:
            for row, pred in zip(spatial, predictions, strict=True):
                f.write(data.encode({**pred, "scale": row["scale"], "others": row["others"]}))
        for name in ("tiles.json", "edge.json", "predictions.jsonl"):
            result[Path(name).stem + "Sha256"] = data.sha(stage / name)
        (stage / "report.json").write_bytes(data.encode(result))
        dest = data.publish(stage, output)
    print("Repeated observations", stability)
    print(json.dumps(result["edge"], indent=2))
    print(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument("--check", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=data.SOURCE)
    parser.add_argument("--archive", type=Path, default=air.ARCHIVE)
    args = parser.parse_args()
    run(args.frame, args.check, args.source, args.archive)
