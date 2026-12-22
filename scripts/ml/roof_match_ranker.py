"""Learn to rank physical building candidates at a target point using published development buildings."""

import argparse
import csv
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Point, shape
from shapely.ops import transform

from . import fieldwork_review as fw
from .experiments.roof_benchmark.cases import GSD, MANIFEST, ROOT, SIZE
from .experiments.roof_benchmark.surface import pixel_geometry
from .mooroolbark_register import BASE
from .mooroolbark_roof_matcher import Mask, best_iou, px_geometry, read, source_model
from .mooroolbark_support import overlap
from .scene_batch import signature
from .scene_training import atomic_json
from .training.common import lonlat_to_pixel
from .training.hires_teacher import lonlat_to_mga55

FEATURES = (
    "prompt_score",
    "other_prompt_iou",
    "edge_distance_m",
    "centroid_distance_in_roof_widths",
    "log_area_m2",
    "solidity",
    "rectangularity",
    "house_prompt",
)
VERSION = "physical-building-ranker-1"
RADIUS_M = 20.0


def candidate_rows(masks, point, gsd):
    candidates = [
        m
        for m in masks
        if not m.cut
        and m.geometry.is_valid
        and m.geometry.area > 0
        and m.geometry.distance(point) * gsd <= RADIUS_M
    ]
    result = []
    for m in candidates:
        g = m.geometry
        # GEOS tests collinear hull edges while computing the rectangle. Only the final finite area is used.
        with np.errstate(invalid="ignore", divide="ignore"):
            rectangle_area = g.minimum_rotated_rectangle.area
        if not np.isfinite(rectangle_area) or rectangle_area <= 0:
            continue
        peers = [
            o.geometry for o in candidates if o.prompt != m.prompt and o.geometry.intersects(g)
        ]
        x = [
            m.score,
            best_iou(g, peers),
            g.distance(point) * gsd,
            g.centroid.distance(point) / g.area**0.5,
            np.log1p(g.area * gsd**2),
            g.area / g.convex_hull.area,
            g.area / rectangle_area,
            float(m.prompt == "house"),
        ]
        result.append((m, x))
    return result


def census_points(cases, manifest):
    records = ROOT / "source/clue.json"
    if fw.sha_file(records) != manifest["source_sha256"]["clue"]:
        raise ValueError("Census address source differs from the frozen benchmark")
    wanted = {c["property_id"] for c in cases}
    points = {}
    for row in read(records):
        pid = row["property_id"]
        if pid not in wanted:
            continue
        if pid in points or row["census_year"] != "2018":
            raise ValueError("Ambiguous census point for property " + pid)
        east, north = lonlat_to_mga55(row["longitude"], row["latitude"])
        points[pid] = Point(east, north)
    if points.keys() != wanted:
        raise ValueError("Missing census address point")
    return points


def source_rows(case, cache, index, points):
    img = ROOT / "chips" / (case["id"] + ".png")
    digest = fw.sha_file(img)
    ref = index[digest]
    path = cache / ref["file"]
    saved = read(path)
    if (
        fw.sha_file(path) != ref["checksum"]
        or saved["inputs"]["photo"] != digest
        or saved["size"] != [SIZE, SIZE]
        or signature(saved["structures"]) != saved["prediction_sha256"]
    ):
        raise ValueError("City frame or masks changed for " + case["id"])
    masks = [
        Mask(shape(m["geometry"]), m["score"], m["prompt"], m["id"], m["cut"])
        for m in saved["structures"]
    ]
    east, north = case["anchor_mga55"]
    point = pixel_geometry(translate(points[case["property_id"]], -east, -north), SIZE, GSD)
    return candidate_rows(masks, point, GSD), saved["inputs"]


def building_reference(case):
    east, north = case["anchor_mga55"]
    return pixel_geometry(
        translate(transform(lonlat_to_mga55, shape(case["wall_geometry"])), -east, -north),
        SIZE,
        GSD,
    )


def train(cases, cache, index, points):
    """Each development property contributes equal total weight, even on crowded tiles."""
    features, targets, sample_weights = [], [], []
    inputs = None
    for case in cases:
        if case["split"] != "development":
            raise ValueError("Only development buildings may supply labels")
        rows, meta = source_rows(case, cache, index, points)
        fingerprint = signature([meta["policy"], meta["weights"]])
        if inputs and inputs != fingerprint:
            raise ValueError("Mixed detectors in training")
        inputs = fingerprint
        if not rows:
            continue
        reference = building_reference(case)
        for m, x in rows:
            features.append(x)
            targets.append(overlap(m.geometry, reference))
            sample_weights.append(1 / len(rows))
    if not features:
        raise ValueError("No candidate masks on the development sites")
    x, y, w = np.asarray(features), np.asarray(targets), np.asarray(sample_weights)
    mean = np.average(x, axis=0, weights=w)
    scale = np.maximum(np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w)), 1e-5)
    z = (x - mean) / scale
    intercept = float(np.average(y, weights=w))
    coef = np.linalg.solve(
        z.T @ (w[:, None] * z) + 3 * np.eye(z.shape[1]), z.T @ (w * (y - intercept))
    )
    return {
        "version": VERSION,
        "features": list(FEATURES),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coef": coef.tolist(),
        "intercept": intercept,
        "ridge_penalty": 3,
        "radius_m": RADIUS_M,
        "inputs": inputs,
        "development_sites": [c["id"] for c in cases],
        "development_groups": sorted({c["group"] for c in cases}),
        "training_candidate_count": len(y),
        "label": "Area overlap with the specified published City of Melbourne building, a wall-footprint proxy.",
    }


def predict(x, weights):
    if weights["version"] != VERSION or weights["features"] != list(FEATURES):
        raise ValueError("Incompatible candidate features")
    return float(
        weights["intercept"]
        + np.dot((np.asarray(x) - weights["mean"]) / weights["scale"], weights["coef"])
    )


def trial(cache, output):
    manifest = read(MANIFEST)
    cases = manifest["cases"]
    points = census_points(cases, manifest)
    development = [c for c in cases if c["split"] == "development"]
    test = [c for c in cases if c["split"] == "test"]
    if (
        not development
        or not test
        or {c["group"] for c in development} & {c["group"] for c in test}
    ):
        raise ValueError("Missing or overlapping geographic splits")
    index = read(cache / "index.json")
    weights = train(development, cache, index, points)
    weights["point_source"] = "2018 City of Melbourne CLUE property location"
    weights["point_source_sha256"] = manifest["source_sha256"]["clue"]
    weights["manifest_sha256"] = fw.sha_file(MANIFEST)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "roof-match-ranker.json"
    # Freeze fitted coefficients before reading any test building geometry.
    atomic_json(model_path, weights)
    frozen = read(model_path)
    results = []
    for case in test:
        rows, meta = source_rows(case, cache, index, points)
        if signature([meta["policy"], meta["weights"]]) != frozen["inputs"]:
            raise ValueError("Changed detector during evaluation")
        baseline = min(rows, key=lambda a: (a[1][2], -a[0].score, a[0].key))[0] if rows else None
        ranked = max(rows, key=lambda a: (predict(a[1], frozen), a[0].key))[0] if rows else None
        wall = building_reference(case)
        baseline_score = overlap(baseline.geometry, wall) if baseline else 0
        trial_score = overlap(ranked.geometry, wall) if ranked else 0
        legacy = read(ROOT / "crop" / (case["id"] + ".json"))
        if legacy["id"] != case["id"] or legacy["source_sha256"] != meta["photo"]:
            raise ValueError("Historical detector has a different frame")
        previous = legacy["selected"]
        production_score = overlap(shape(previous["geometry"]), wall) if previous else 0
        results.append(
            {
                "cross_scale": production_score,
                "site": case["id"],
                "group": case["group"],
                "use": case["use"],
                "baseline": baseline_score,
                "ranked": trial_score,
                "candidates": len(rows),
            }
        )
    summary = {
        key: {
            "matches_at_50": sum(r[key] >= 0.5 for r in results),
            "mean_overlap": float(np.mean([r[key] for r in results])),
        }
        for key in ("baseline", "ranked", "cross_scale")
    }
    by_block = defaultdict(list)
    for r in results:
        by_block[r["group"]].append(r["ranked"] - r["baseline"])
    blocks = list(by_block.values())
    rng = np.random.default_rng(20261123)
    draws = [
        np.mean([x for i in sample for x in blocks[i]])
        for sample in rng.integers(len(blocks), size=(3000, len(blocks)))
    ]
    report = {
        "total_test_sites": len(test),
        "model_sha256": fw.sha_file(model_path),
        "summary": summary,
        "geographic_groups": len(blocks),
        "paired_mean_delta_95pct": np.quantile(draws, [0.025, 0.975]).tolist(),
        "point_source": weights["point_source"],
        "reference": weights["label"],
        "cross_scale": "Earlier cross-scale detector on the same frozen target-centred benchmark images.",
        "results": results,
        "baseline": "Nearest candidate, then highest detector score on the same source masks.",
    }
    atomic_json(output / "city-regression.json", report)
    print(
        f"Trained on {len(development)} sites / {weights['training_candidate_count']} candidate masks. "
        f"Tested {len(test)} sites. {summary}, paired interval {report['paired_mean_delta_95pct']}"
    )


def shadow(queue, cache, machine_path, model_path, output, root=Path(".")):
    """Record candidate suggestions only for individual lots. Never change any published assignment."""
    frozen = read(model_path)
    prior = read(machine_path)
    index_path = cache / "index.json"
    if prior["queue_sha256"] != fw.sha_file(queue) or prior[
        "predictions_index_sha256"
    ] != fw.sha_file(index_path):
        raise ValueError("Different pilot queue or inference cache")
    index = read(index_path)
    results = {m["address_pfi"]: m for m in prior["results"]}
    frames, reports = {}, []
    with (
        queue.open(newline="") as stream,
        closing(
            sqlite3.connect(
                (root / BASE / "current.sqlite").resolve().as_uri() + "?mode=ro", uri=True
            )
        ) as db,
    ):
        for case in csv.DictReader(stream):
            pfi = int(case["address_pfi"])
            engine = results[pfi]
            if engine["relation"] != "individual_lot":
                reports.append({"address_pfi": pfi, "status": "cadastral_hold"})
                continue
            sid, digest = case["original_scene"], case["original_sha256"]
            if (sid, digest) not in frames:
                ref = index[digest]
                path = cache / ref["file"]
                saved = read(path)
                model = source_model(root, case)
                meta = saved["inputs"]
                if (
                    fw.sha_file(path) != ref["checksum"]
                    or meta["photo"] != digest
                    or signature([meta["policy"], meta["weights"]]) != frozen["inputs"]
                    or saved["size"] != [model["image_width"], model["image_height"]]
                    or signature(saved["structures"]) != saved["prediction_sha256"]
                ):
                    raise ValueError("Fitted weights or masks do not match this pilot image")
                masks = [
                    Mask(shape(m["geometry"]), m["score"], m["prompt"], m["id"], m["cut"])
                    for m in saved["structures"]
                ]
                (gsd,) = db.execute(
                    "SELECT resolution FROM imagery WHERE scene=?", (sid,)
                ).fetchone()
                frames[sid, digest] = model, masks, gsd
            model, masks, gsd = frames[sid, digest]
            point = db.execute(
                "SELECT lon,lat FROM coverage WHERE pfi=? AND active AND numbered", (pfi,)
            ).fetchone()
            if point is None:
                raise ValueError("Missing current address location")
            rows = candidate_rows(masks, Point(lonlat_to_pixel([point], model)[0]), gsd)
            if not rows:
                reports.append({"address_pfi": pfi, "status": "no_candidate"})
                continue
            candidate, x = max(rows, key=lambda a: (predict(a[1], frozen), a[0].key))
            g = engine["geometry"]
            reports.append(
                {
                    "address_pfi": pfi,
                    "status": "ranked",
                    "candidate_id": candidate.key,
                    "source_photo": digest,
                    "score": predict(x, frozen),
                    "engine_overlap": overlap(px_geometry(shape(g), model), candidate.geometry)
                    if g
                    else None,
                }
            )
    if set(results) != {r["address_pfi"] for r in reports}:
        raise ValueError("Incomplete pilot")
    atomic_json(
        output,
        {
            "usage": "shadow only",
            "weights_sha256": fw.sha_file(model_path),
            "machine_sha256": fw.sha_file(machine_path),
            "rows": reports,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="action", required=True)
    fit = cmd.add_parser("fit")
    fit.add_argument("--cache", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    evaluate = cmd.add_parser("shadow")
    for flag in ("queue", "cache", "machine", "model", "out"):
        evaluate.add_argument("--" + flag, type=Path, required=True)
    args = cli.parse_args()
    if args.action == "fit":
        trial(args.cache, args.out)
    else:
        shadow(args.queue, args.cache, args.machine, args.model, args.out)
