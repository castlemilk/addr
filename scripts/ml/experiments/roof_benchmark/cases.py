"""Freeze property-disjoint, spatially separated benchmark cases before inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from shapely.geometry import Point, mapping, shape
from shapely.ops import transform, unary_union

from ...scene_experiment import digest
from ...scene_training import atomic_json
from ...training.hires_teacher import lonlat_to_mga55, mga55_to_lonlat

VERSION = "melbourne-roofs-2018-v1"
HERE = Path(__file__).parent
MANIFEST = HERE / "melbourne-2018.json"
ROOT = Path(".run/roof-use-benchmark-20261120")
BASE = "https://data.melbourne.vic.gov.au/explore/dataset/"
SOURCES = {
    "footprints": BASE + "2018-building-footprints/",
    "clue": BASE + "buildings-with-name-age-size-accessibility-and-bicycle-facilities/",
    "aerial": BASE + "2018-aerial-imagery-true-ortho/",
    "surface": BASE + "digital-surface-model/",
}
CLASSES = ("residential", "commercial", "school", "industrial_storage", "healthcare")
SIZE = 700
GSD = 0.2


def land_use(row):
    use = row["predominant_space_use"]
    if use in ("House/Townhouse", "Residential Apartment"):
        return "residential"
    if use in ("Office", "Retail - Shop", "Retail - Showroom", "Commercial Accommodation"):
        return "commercial"
    if use in ("Manufacturing", "Storage", "Wholesale"):
        return "industrial_storage"
    if use == "Hospital/Clinic":
        return "healthcare"
    if use == "Educational/Research" and re.search(
        r"\b(?:primary|secondary|grammar|high) school\b", row.get("building_name") or "", re.I
    ):
        return "school"
    return None


def key(text):
    return hashlib.sha256((VERSION + "|" + text).encode()).hexdigest()


def freeze(source):
    footprints = defaultdict(lambda: defaultdict(list))
    for row in json.loads((source / "footprints.json").read_text()):
        if (
            row["footprint_type"] == "Structure"
            and row["property_id"]
            and row["structure_id"]
            and row["geo_shape"]
        ):
            footprints[row["property_id"]][row["structure_id"]].append(row)
    census = defaultdict(list)
    for row in json.loads((source / "clue.json").read_text()):
        if row["census_year"] != "2018":
            raise ValueError("Expected an exclusively 2018 CLUE export")
        census[row["property_id"]].append(row)
    eligible = []
    for prop, rows in census.items():
        if len(rows) != 1 or prop not in footprints:
            continue
        row = rows[0]
        use = land_use(row)
        if use is None or not row["location"]:
            continue
        point = Point(lonlat_to_mga55(row["longitude"], row["latitude"]))
        choices = []
        for unit, records in footprints[prop].items():
            pieces = [shape(r["geo_shape"]["geometry"]) for r in records]
            if not all(p.is_valid for p in pieces):
                continue
            poly = transform(lonlat_to_mga55, unary_union(pieces))
            if poly.geom_type != "Polygon" or not poly.is_valid or poly.area < 55:
                continue
            distance = poly.distance(point)
            if distance <= 25:
                choices.append((distance, -poly.area, unit, records, poly))
        if not choices:
            continue
        distance, _, unit, records, poly = min(choices, key=lambda x: x[:3])
        center = poly.representative_point()
        east, north = [round(v / 10) * 10 for v in center.coords[0]]
        if any(
            abs(v - c) > SIZE * GSD / 2 - 4
            for v, c in zip(poly.bounds, (east, north, east, north), strict=True)
        ):
            continue
        group = f"{east // 550}-{north // 550}"
        family = sorted({r["roof_type"] for r in records if r["roof_type"]})
        case = {
            "id": "com-" + unit,
            "use": use,
            "group": group,
            "anchor_mga55": [east, north],
            "property_id": prop,
            "structure_id": unit,
            "name": row.get("building_name"),
            "address": row["street_address"],
            "area": row["clue_small_area"],
            "source_use": row["predominant_space_use"],
            "wall_area_m2": round(poly.area, 2),
            "census_point_distance_m": round(distance, 2),
            "tiers": len(records),
            "roof_types": family,
            "wall_geometry": mapping(transform(mga55_to_lonlat, poly)),
        }
        eligible.append(case)
    groups = {}
    pools = defaultdict(list)
    # Stratify sparse uses before assigning other geographic cells by hash.
    for use in sorted(CLASSES, key=lambda use: sum(r["use"] == use for r in eligible)):
        cells = sorted({r["group"] for r in eligible if r["use"] == use}, key=key)
        if len(cells) < 18:
            for i, cell in enumerate(cells):
                groups.setdefault(cell, ("development", "test")[i % 2])
    for c in eligible:
        split = groups.get(c["group"], ("development", "test")[int(key(c["group"])[:8], 16) % 2])
        c["split"] = split
        pools[(c["use"], split)].append(c)
    chosen = []
    # Scarce strata select first. The diagonal of a 140 m chip is < 199 m.
    for (_, split), pool in sorted(pools.items(), key=lambda item: (len(item[1]), item[0])):
        count = 0
        for row in sorted(pool, key=lambda r: key(r["id"])):
            if any(math.dist(row["anchor_mga55"], c["anchor_mga55"]) < 205 for c in chosen):
                continue
            chosen.append(row)
            count += 1
            if count == (5 if split == "development" else 4):
                break
    if any(
        not any(c["use"] == use and c["split"] == split for c in chosen)
        for use in CLASSES
        for split in ("development", "test")
    ):
        raise ValueError("Each use requires separate development and test sites")
    return {
        "version": VERSION,
        "sources": SOURCES,
        "licence": "City of Melbourne, CC BY 4.0",
        "source_sha256": {p: digest(source / (p + ".json")) for p in ("clue", "footprints")},
        "crs": "EPSG:28355",
        "chip_pixels": SIZE,
        "pixel_m": GSD,
        "cases": sorted(chosen, key=lambda r: r["id"]),
    }


def chips(manifest, out, stream=False):
    import os
    import tempfile

    import numpy as np
    from PIL import Image

    from ...training.hires_teacher import georeference, open_glymur

    # Use the project's OpenJPEG resolver. Keep any generated library config
    # in this experiment's writable directory.
    out.mkdir(parents=True, exist_ok=True)
    geo = georeference(".")
    jp2 = next(Path("data/imagery/com-2018/mga55_gda94_10cm_2018_CoM_true_ortho").glob("*.jp2"))
    inputs = []
    source_hash = digest(jp2)
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        glymur = open_glymur(scratch)
        glymur.set_option("lib.num_threads", min(4, os.cpu_count() or 1))
        aerial = glymur.Jp2k(str(jp2))
        if not np.allclose([geo["gsd_x_m"], geo["gsd_y_m"]], [0.1, 0.1]):
            raise ValueError("Unexpected aerial pixel scale")
        for c in manifest["cases"]:
            x, y = c["anchor_mga55"]
            xpos = (x - SIZE * GSD / 2 - geo["origin_e"]) / GSD
            ypos = (geo["origin_n"] - y - SIZE * GSD / 2) / GSD
            left, top = math.floor(xpos), math.floor(ypos)
            path = out / (c["id"] + ".png")
            receipt = out / (c["id"] + ".json")
            spec = {
                "id": c["id"],
                "image": path.name,
                "gsd_m": GSD,
                "size": SIZE,
                "anchor_mga55": [x, y],
                "aerial_sha256": source_hash,
                "decoder": "openjpeg-r1-aligned-v1",
                "imagery": "City of Melbourne, May 2018, CC BY 4.0",
            }
            if path.exists() and receipt.exists():
                prior = json.loads(receipt.read_text())
                if all(prior.get(k) == v for k, v in spec.items()) and prior[
                    "source_sha256"
                ] == digest(path):
                    inputs.append(prior)
                    if stream:
                        print(json.dumps(prior), flush=True)
                    continue
            if (
                min(left, top) < 0
                or 2 * (top + SIZE + 2) > aerial.shape[0]
                or 2 * (left + SIZE + 2) > aerial.shape[1]
            ):
                raise ValueError("Window outside imagery")
            rgb = aerial[
                2 * top : 2 * (top + SIZE + 2) : 2, 2 * left : 2 * (left + SIZE + 2) : 2, :3
            ]
            # The fractional source origin is explicit. Every site lands on the
            # same exact 20 cm MGA grid as the elevation and reference layers.
            chip = Image.fromarray(np.ascontiguousarray(rgb)).transform(
                (SIZE, SIZE),
                Image.Transform.AFFINE,
                (1, 0, xpos - left, 0, 1, ypos - top),
                resample=Image.Resampling.BILINEAR,
            )
            chip.save(path)
            row = {**spec, "source_sha256": digest(path)}
            atomic_json(receipt, row)
            inputs.append(row)
            print(json.dumps(row) if stream else c["id"] + " aerial ready", flush=True)
    atomic_json(out / "inputs.json", inputs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "chips"))
    cli.add_argument("--source", type=Path, default=ROOT / "source")
    cli.add_argument("--manifest", type=Path, default=MANIFEST)
    cli.add_argument("--out", type=Path, default=ROOT / "chips")
    cli.add_argument(
        "--stream", action="store_true", help="Emit each completed input receipt as JSON lines"
    )
    args = cli.parse_args()
    if args.action == "freeze":
        frozen = freeze(args.source)
        atomic_json(args.manifest, frozen)
        print(Counter((c["use"], c["split"]) for c in frozen["cases"]))
    else:
        chips(json.loads(args.manifest.read_text()), args.out, args.stream)
