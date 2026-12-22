"""Train a use prior on mapped physical buildings outside every benchmark neighbourhood."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, shape
from shapely.ops import transform, unary_union
from shapely.strtree import STRtree

from ...scene_experiment import digest
from ...scene_training import atomic_json
from ...structure_kinds_model import MIN_LABELS_PER_CLASS, SoftmaxHead
from ...training.hires_teacher import lonlat_to_mga55
from .cases import CLASSES, HERE, MANIFEST, ROOT, land_use

CONTEXT = HERE / "city-use-prior-2018.json"
FEATURES = [
    "log_area",
    "log_height",
    "log_tiers",
    "compactness",
    "convex_share",
    "flat_share",
    "hip_share",
    "gable_share",
    "nearby_75m",
    "median_nearby_log_area",
    "median_nearby_log_height",
]


def freeze(source, manifest_path, out):
    manifest = json.loads(manifest_path.read_text())
    for name in ("footprints", "clue"):
        if digest(source / (name + ".json")) != manifest["source_sha256"][name]:
            raise ValueError("Source snapshot mismatch " + name)
    grouped = defaultdict(list)
    props = defaultdict(list)
    for row in json.loads((source / "footprints.json").read_text()):
        if (
            row["footprint_type"] == "Structure"
            and row["property_id"]
            and row["structure_id"]
            and row["geo_shape"]
        ):
            grouped[row["property_id"], row["structure_id"]].append(row)
    units = []
    for (prop, unit), rows in grouped.items():
        pieces = [shape(r["geo_shape"]["geometry"]) for r in rows]
        if not all(p.is_valid for p in pieces):
            continue
        # Topology in degrees, then project the simplified exterior once.
        footprint = transform(lonlat_to_mga55, unary_union(pieces))
        if footprint.geom_type != "Polygon" or not footprint.is_valid or footprint.area < 20:
            continue
        height = max(float(r["structure_extrusion"] or 0) for r in rows)
        point = footprint.representative_point()
        forms = Counter(r["roof_type"] for r in rows)
        f = [
            math.log(footprint.area),
            math.log1p(max(height, 0)),
            math.log1p(len(rows)),
            4 * math.pi * footprint.area / footprint.length**2,
            footprint.area / footprint.convex_hull.area,
            *(forms[k] / len(rows) for k in ("Flat", "Hip", "Gable")),
        ]
        props[prop].append(len(units))
        units.append((unit, footprint, point, f))
    xy = np.array([v[2].coords[0] for v in units])
    kd = cKDTree(xy)
    tree = STRtree([v[1] for v in units])
    base = np.array([v[3] for v in units])

    def features(i):
        near = kd.query_ball_point(xy[i], 75)
        near = [j for j in near if j != i]
        return base[i].tolist() + [
            math.log1p(len(near)),
            *np.median(base[near or [i]][:, [0, 1]], axis=0).tolist(),
        ]

    by_prop = defaultdict(list)
    for row in json.loads((source / "clue.json").read_text()):
        by_prop[row["property_id"]].append(row)
    cases = manifest["cases"]
    benchprops = {c["property_id"] for c in cases}
    benchgroups = {c["group"] for c in cases}
    centers = cKDTree([c["anchor_mga55"] for c in cases])
    school_names = {(c["name"] or "").strip().casefold() for c in cases if c["use"] == "school"}
    pool = defaultdict(list)
    training_keys = []
    for prop, records in sorted(by_prop.items()):
        if prop in benchprops or len(records) != 1 or prop not in props:
            continue
        row = records[0]
        use = land_use(row)
        if (
            not use
            or not row["location"]
            or (use == "school" and (row["building_name"] or "").strip().casefold() in school_names)
        ):
            continue
        point = Point(lonlat_to_mga55(row["longitude"], row["latitude"]))
        indices = sorted(
            props[prop], key=lambda i: (point.distance(units[i][1]), -units[i][1].area, units[i][0])
        )
        i = indices[0]
        east, north = xy[i]
        # Use the same snapped grouping as the cohort builder; also exclude a 205 m radius around every site.
        group = f"{round(east / 10) * 10 // 550}-{round(north / 10) * 10 // 550}"
        if (
            group in benchgroups
            or centers.query(xy[i])[0] < 205
            or point.distance(units[i][1]) > 25
        ):
            continue
        pool[use].append(features(i))
        training_keys.append([prop, group])
    rng = np.random.default_rng(2018)
    sample = []
    labels = []
    classes = [name for name in CLASSES if len(pool[name]) >= MIN_LABELS_PER_CLASS]
    per_class = max(len(pool[name]) for name in classes)
    for name in classes:
        # Give classes equal weight and use every unique building. A single
        # school remaining outside all reserved neighbourhoods cannot train a category.
        examples = np.asarray(pool[name])
        order = np.resize(rng.permutation(len(examples)), per_class)
        sample.extend(examples[order])
        labels.extend([name] * per_class)
    model = SoftmaxHead(classes, l2=0.025 * len(labels)).fit(np.asarray(sample), labels)
    hints = {}
    for c in cases:
        point = Point(c["anchor_mga55"])
        options = tree.query(point.buffer(8))
        index = (
            min(
                options,
                key=lambda i: (
                    point.distance(units[i][1]),
                    point.distance(units[i][2]),
                    units[i][0],
                ),
            )
            if len(options)
            else None
        )
        if index is None or point.distance(units[index][1]) > 8:
            hints[c["id"]] = None
        else:
            f = features(index)
            hints[c["id"]] = {
                "map_structure": units[index][0],
                "features": f,
                "probabilities": dict(
                    zip(classes, model.predict_proba(np.asarray([f]))[0], strict=True)
                ),
            }
    from ...scene_batch import signature

    atomic_json(
        out,
        {
            "source_sha256": manifest["source_sha256"],
            "manifest_sha256": digest(manifest_path),
            "features": FEATURES,
            "training_count": {k: len(pool[k]) for k in CLASSES},
            "training_property_group_sha256": signature(training_keys),
            "excluded_groups": sorted(benchgroups),
            "min_distance_m": 205,
            "model": model.to_json(),
            "cases": hints,
        },
    )


if __name__ == "__main__":
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=ROOT / "source")
    cli.add_argument("--manifest", type=Path, default=MANIFEST)
    cli.add_argument("--out", type=Path, default=CONTEXT)
    args = cli.parse_args()
    freeze(args.source, args.manifest, args.out)
