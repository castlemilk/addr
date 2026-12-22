"""Score held-out buildings, export georeferenced candidate structure and prepare the review."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from shapely import contains_xy
from shapely.affinity import translate
from shapely.geometry import mapping, shape
from shapely.ops import transform

from ...scene_batch import signature
from ...scene_experiment import digest
from ...scene_training import atomic_json, atomic_text
from ...training.hires_teacher import lonlat_to_mga55, mga55_to_lonlat
from . import model_house, reviews
from .cases import CLASSES, GSD, MANIFEST, ROOT, SIZE
from .city_context import CONTEXT
from .surface import check_blocks, feature, grid, local_geometry
from .use import REGISTER, predict, prepare_head, school_points


def read(path):
    return json.loads(path.read_text())


def outline_iou(p, q):
    return p.intersection(q).area / p.union(q).area if p is not None else 0.0


def totals(rows):
    result = {"sites": len(rows), "outlines": {}, "classification": {}}
    for name in ("roof", "building", "dual_prompt", "cross_scale"):
        values = [r["iou"][name] for r in rows]
        result["outlines"][name] = {
            "mean_iou": round(float(np.mean(values)), 4),
            "median_iou": round(float(np.median(values)), 4),
            "matched": sum(v >= 0.5 for v in values),
            "predicted": sum(r["available"][name] for r in rows),
        }
    for name in ("shape", "visual", "mapped", "city_map", "combined"):
        result["classification"][name] = {
            "correct": sum(r["prediction"][name] == r["use"] for r in rows),
            "classified": sum(r["prediction"][name] is not None for r in rows),
            "joint_correct": sum(
                r["prediction"][name] == r["use"] and r["iou"]["dual_prompt"] >= 0.5 for r in rows
            ),
        }
    return result


def context_layers(root, manifest):
    dets = {}
    groups = {"development": set(), "test": set()}
    recipe = read(root / "detections/recipe.json")
    train_features, train_labels, train_ids = [], [], []
    register = read(REGISTER)
    for case in manifest["cases"]:
        key = case["id"]
        meta = read(root / "chips" / (key + ".json"))
        raw = read(root / "detections" / (key + ".json"))
        if (
            meta["anchor_mga55"] != case["anchor_mga55"]
            or meta["id"] != key
            or meta["size"] != SIZE
            or meta["gsd_m"] != GSD
            or digest(root / "chips" / meta["image"]) != raw["source_sha256"]
            or meta["source_sha256"] != raw["source_sha256"]
            or signature([meta, recipe]) != raw["binding"]
        ):
            raise ValueError("Invalid image binding " + key)
        dets[key] = raw
        groups[case["split"]].add(case["group"])
        if case["split"] == "development" and raw["features"] is not None:
            train_features.append(raw["features"])
            train_labels.append(case["use"])
            train_ids.append(key)
    if groups["development"] & groups["test"] or len(set(train_labels)) != len(CLASSES):
        raise ValueError("Invalid use model development split")
    head = prepare_head(train_features, train_labels)
    atomic_json(
        root / "use-model.json",
        {
            "classes": CLASSES,
            "development_ids": train_ids,
            "head": head,
            "register_sha256": digest(REGISTER),
        },
    )
    return dets, head, school_points(register)


def flat_check(measured, geometry, heights):
    x, y = grid(SIZE, GSD)
    inside = contains_xy(geometry, x, y) & np.isfinite(heights)
    test = check_blocks(SIZE, GSD)
    valid = np.zeros(inside.shape, bool)
    for f in measured["features"]:
        if f["kind"] == "face":
            valid |= contains_xy(shape(f["geometry"]), x, y)
    target = inside & test & valid
    if not target.any() or not (inside & ~test).any():
        return None
    level = np.median(heights[inside & ~test])
    return round(float(np.mean(abs(heights[target] - level))), 3)


def city_export(features, case, source, datum, output):
    east, north = case["anchor_mga55"]
    for item in features:
        geometry = translate(shape(item["geometry"]), east, north)

        # Display-scale geographic export. Geographic vertices are rounded to
        # ~1 cm only after all scoring in the projected reference frame.
        def world(x, y):
            lon, lat = mga55_to_lonlat(x, y)
            return round(lon, 7), round(lat, 7)

        geog = transform(world, geometry)
        # Rounding a small hole or sliver can create an invalid polygon. Keep
        # full precision whenever the display rounding would damage topology.
        if geog.is_empty or not geog.is_valid:
            geog = transform(mga55_to_lonlat, geometry)
        output.append(
            {
                "type": "Feature",
                "geometry": mapping(geog),
                "properties": {
                    "case": case["id"],
                    "layer": source,
                    "kind": item["kind"],
                    "datum": datum,
                    "use_reference": case["use"],
                    **{k: v for k, v in item.items() if k not in ("kind", "geometry", "plane")},
                    **(
                        {
                            "slope_deg": round(
                                float(np.degrees(np.arctan(np.linalg.norm(item["plane"][:2])))), 2
                            ),
                            "fall_azimuth_deg": round(
                                float(
                                    np.degrees(np.arctan2(-item["plane"][0], -item["plane"][1]))
                                    % 360
                                ),
                                2,
                            )
                            if np.linalg.norm(item["plane"][:2]) > 0.01
                            else None,
                            "plane_local_m": item["plane"],
                            "plane_origin_mga55": case["anchor_mga55"],
                        }
                        if "plane" in item
                        else {}
                    ),
                },
            }
        )


def run(root, manifest_path, house_path):
    manifest = read(manifest_path)
    city = read(CONTEXT)
    if city["manifest_sha256"] != digest(manifest_path):
        raise ValueError("City map prior belongs to a different cohort")
    dets, head, schools = context_layers(root, manifest)
    rows, geo = [], []
    for c in manifest["cases"]:
        key = c["id"]
        det = dets[key]
        raw = read(root / "structure" / (key + ".json"))
        if raw["image_sha256"] != det["source_sha256"] or raw["case"] != key:
            raise ValueError("Changed structure source " + key)
        p = {
            name: local_geometry(shape(obj["geometry"]), SIZE, GSD) if obj else None
            for name, obj in det["predictions"].items()
        }
        zoom = read(root / "crop" / (key + ".json"))
        if zoom["id"] != key or zoom["source_sha256"] != det["source_sha256"]:
            raise ValueError("Changed closer-crop source " + key)
        p["cross_scale"] = (
            local_geometry(shape(zoom["selected"]["geometry"]), SIZE, GSD)
            if zoom["selected"]
            else None
        )
        east, north = c["anchor_mga55"]
        wall = translate(transform(lonlat_to_mga55, shape(c["wall_geometry"])), -east, -north)
        chosen = p["dual_prompt"]
        predicted = predict(
            head,
            det["features"],
            translate(chosen, east, north) if chosen else None,
            schools,
            city["cases"][key],
        )
        row = {
            **{
                k: c[k]
                for k in (
                    "id",
                    "use",
                    "split",
                    "name",
                    "address",
                    "group",
                    "roof_types",
                    "anchor_mga55",
                )
            },
            "image": "chips/" + key + ".png",
            "source_sha256": det["source_sha256"],
            "decision": det["decision"],
            "crop_decision": zoom["decision"],
            "size": SIZE,
            "frame": [[1 / GSD, 0], [0, -1 / GSD], [SIZE / 2, SIZE / 2]],
            "available": {name: obj is not None for name, obj in p.items()},
            "iou": {name: outline_iou(obj, wall) for name, obj in p.items()},
            "prediction": predicted,
            "wall": mapping(wall),
            "outlines": {name: mapping(obj) if obj else None for name, obj in p.items()},
            "rgb": raw["rgb"],
            "measured": raw["measured"],
            "height_check": raw.get("height_check"),
        }
        if chosen:
            city_export([feature("roof", chosen)], c, "dual_prompt", None, geo)
        if p["cross_scale"] is not None:
            city_export([feature("roof", p["cross_scale"])], c, "cross_scale", None, geo)
        for layer in ("rgb", "measured"):
            model = row[layer]
            if model:
                model["counts"] = dict(Counter(f["kind"] for f in model["features"]))
                city_export(model["features"], c, layer, model.get("datum"), geo)
        if row["height_check"]:
            row["height_check"]["level_mae_m"] = flat_check(
                row["measured"], chosen, np.load(root / "elevation" / (key + ".npy"))
            )
        rows.append(row)
    test = [r for r in rows if r["split"] == "test"]
    review = reviews.audit()
    house, supplemental = model_house.run(root, house_path, review)
    geo += supplemental
    # Site means give a house and a warehouse equal influence on the surface check.
    eligible = [r for r in rows if r["height_check"] and r["height_check"]["covered_pixels"]]
    paired = [r["height_check"] for r in eligible if r["height_check"]["paired_pixels"]]

    def mean_metric(items, metric):
        return round(float(np.mean([r[metric] for r in items])), 3) if items else None

    counts = {
        model: dict(sum((Counter(r[model]["counts"]) for r in rows if r[model]), Counter()))
        for model in ("rgb", "measured")
    }
    forms = {
        "Flat": "flat",
        "Hip": "hipped",
        "Gable": "gabled",
        "Pyramid": "hipped",
        "Shed": "shed",
    }
    # Keep mixed tiers and standalone shed/pyramid labels visible, but score exact supported single-family cases only.
    exact = [
        r
        for r in test
        if len(r["roof_types"]) == 1 and r["roof_types"][0] in ("Flat", "Hip", "Gable")
    ]
    eligible_types = [(r["id"], forms[r["roof_types"][0]], r["rgb"].get("family")) for r in exact]
    summary = {
        "version": manifest["version"],
        "manifest_sha256": digest(manifest_path),
        "counts": counts,
        "test": totals(test),
        "development": totals([r for r in rows if r["split"] == "development"]),
        "by_use": {name: totals([r for r in test if r["use"] == name]) for name in CLASSES},
        "city_sites": len(rows),
        "image_faces_sites": sum(bool(r["rgb"]["counts"].get("face")) for r in rows),
        "measured_sites": len(eligible),
        "image_surface_status": dict(Counter(r["rgb"]["status"] for r in rows)),
        "building_use_confusion": {
            name: dict(
                Counter(
                    r["prediction"]["combined"] or "unclassified" for r in test if r["use"] == name
                )
            )
            for name in CLASSES
        },
        "roof_family_test": {
            "eligible": len(exact),
            "correct": sum(a == b for _, a, b in eligible_types),
            "rows": eligible_types,
        },
        "elevation": {
            "sites": len(eligible),
            "paired_sites": len(paired),
            "paired_rgb_mae_m": mean_metric(paired, "paired_rgb_mae_m"),
            "paired_dsm_mae_m": mean_metric(paired, "paired_dsm_mae_m"),
            "dsm_mae_m": mean_metric([r["height_check"] for r in eligible], "dsm_mae_m"),
            "level_mae_m": mean_metric([r["height_check"] for r in eligible], "level_mae_m"),
            "coverage": round(
                float(
                    np.mean(
                        [
                            r["height_check"]["covered_pixels"] / r["height_check"]["test_pixels"]
                            for r in eligible
                        ]
                    )
                ),
                4,
            )
            if eligible
            else None,
            "by_site": {r["id"]: r["height_check"] for r in eligible},
        },
        "reviewed_lines": review,
        "model_house": {
            k: house[k] for k in ("counts", "comparison", "face_check", "settings", "wing_trial")
        }
        if house
        else None,
        "city_prior_training": city["training_count"],
        "sources": {**manifest["sources"], "schools": read(REGISTER)["source"]},
    }
    for key, name in (
        ("outline_trial", "outline-selector.json"),
        ("form_trial", "roof-form-trial.json"),
    ):
        path = root / name
        if path.exists():
            trial = read(path)
            if trial["manifest_sha256"] != summary["manifest_sha256"]:
                raise ValueError("Trial belongs to a different benchmark: " + name)
            summary[key] = trial["regression"]
            if key == "form_trial":
                predictions = {r["id"]: r["aerial"] for r in trial["rows"]}
                for row in rows:
                    if row["id"] in predictions:
                        row["form_proposal"] = predictions[row["id"]]
    atomic_json(root / "summary.json", summary)
    # A relative script makes the viewer usable over file:// without a local web server.
    payload = {"summary": summary, "rows": rows, "house": house}
    atomic_text(
        root / "benchmark-data.js",
        "window.ROOF_BENCHMARK="
        + json.dumps(payload, separators=(",", ":"), allow_nan=False)
        + ";\n",
    )
    atomic_text(
        root / "roof-structure.geojson",
        json.dumps(
            {"type": "FeatureCollection", "features": geo}, separators=(",", ":"), allow_nan=False
        ),
    )
    return payload


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--manifest", type=Path, default=MANIFEST)
    cli.add_argument(
        "--model-house", type=Path, default=Path(".run/cambridge-house-20261120/surface.json")
    )
    args = cli.parse_args()
    out = run(args.root, args.manifest, args.model_house)
    print(
        json.dumps(
            {
                k: out["summary"][k]
                for k in ("test", "counts", "measured_sites", "image_faces_sites")
            },
            indent=2,
        )
    )
