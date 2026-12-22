"""Prepare native Swiss aerial holdouts with a roof outline only as the model input."""

import argparse
import hashlib
import math
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely import union_all
from shapely.affinity import affine_transform
from shapely.geometry import Polygon

from . import swiss_valley_labels as survey
from .train_intersecting_pitches import CORPUS, rows
from .train_valleys import register_eaves
from .validate_valley_geographies import OUT, WORK, digest, read, write


def prior_fingerprints():
    data = [r for f in CORPUS.glob("*.jsonl") for r in rows(f.stem)]
    return (
        {r["id"] for r in data},
        {r["spatialGroup"] for r in data if re.fullmatch(r"\d{4}-\d{4}", r["spatialGroup"])},
        {v["sha256"] for r in data for v in (r["image"], r.get("registeredPhoto")) if v},
    )


def prepare(task):
    spec, limit, salt, fetch = task
    city, tile = spec["city"], spec["tile"]
    folder = WORK / city
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder / "source.json"
    write(manifest, spec)
    prior_ids, prior_tiles, prior_photos = prior_fingerprints()
    xy_tile = [int(v) for v in tile.split("-")]
    separation = min(
        math.dist(xy_tile, [int(v) for v in prior.split("-")]) for prior in prior_tiles
    )
    if separation < 5:
        raise ValueError(f"{city} is less than 5 km from a prior evaluation or fitting tile")
    with patch.object(survey, "MANIFEST", manifest):
        survey.sources(folder, fetch=fetch)
        survey.ensure_partitions(folder)
    records = read(folder / (tile + ".roofs.json"))
    ordered = sorted(
        records, key=lambda record: hashlib.sha256((salt + record[0]).encode()).digest()
    )
    g = 0.125
    cases, meshes, reasons = [], {}, Counter()
    with rasterio.open(folder / (tile + ".tif")) as source:
        expected_bounds = (
            xy_tile[0] * 1000,
            xy_tile[1] * 1000,
            (xy_tile[0] + 1) * 1000,
            (xy_tile[1] + 1) * 1000,
        )
        if (
            source.crs.to_epsg() != 2056
            or source.res != (0.1, 0.1)
            or tuple(source.bounds) != expected_bounds
        ):
            raise ValueError(f"Unregistered orthophoto on {city}")
        for uid, raw in ordered:
            if uid in prior_ids:
                raise ValueError(f"Existing corpus contains {uid}")
            if len(raw) > 240:
                reasons["over 240 roof triangles"] += 1
                continue
            mesh = np.asarray(raw)
            rim = union_all([Polygon(t[:, :2]) for t in mesh])
            if rim.geom_type != "Polygon" or not rim.is_valid or not 45 < rim.area < 900:
                reasons["multi-part, area or invalid outline"] += 1
                continue
            x, y, right, top = rim.bounds
            if min(x, y) <= 6 or max(right, top) >= 994 or max(right - x, top - y) > 54:
                reasons["scale or boundary"] += 1
                continue
            lo = np.floor((np.array([x, 1000 - top]) - 5) / g)
            hi = np.ceil((np.array([right, 1000 - y]) + 5) / g)
            w, h = (hi - lo).astype(int)
            window = Window(*(lo * g / source.res[0]), w * g / source.res[0], h * g / source.res[1])
            rgb = source.read(
                (1, 2, 3), window=window, out_shape=(3, h, w), resampling=Resampling.average
            )
            im = Image.fromarray(np.moveaxis(rgb, 0, 2))
            origin = np.array([-lo[0] - 0.5, 1000 / g - lo[1] - 0.5])
            affine = [1 / g, 0, 0, -1 / g]
            origin += register_eaves(im, affine_transform(rim, [*affine, *origin]), g)
            roof = affine_transform(rim.simplify(0.55, preserve_topology=True), [*affine, *origin])
            image = folder / (uid + ".png")
            im.save(image)
            sha = digest(image)
            if sha in prior_photos:
                raise ValueError(f"Repeated photograph on {city} {uid}")
            cases.append(
                dict(
                    id=uid,
                    region=city,
                    tile=tile,
                    group="survey",
                    metresPerPixel=g,
                    image=dict(path=str(image), sha256=sha),
                    eave=dict(
                        ring=list(roof.exterior.coords),
                        holes=[list(hole.coords) for hole in roof.interiors],
                    ),
                )
            )
            meshes[uid] = dict(mesh=raw, pixelOrigin=origin.tolist())
            if len(cases) == limit:
                break
    write(folder / "inputs.json", cases)
    write(folder / "answers.json", meshes)
    write(
        folder / "selection.json",
        dict(
            registered=len(records),
            selected=len(cases),
            skipsBeforeQuota=reasons,
            nearestPreviousTileCentresKm=round(separation, 3),
        ),
    )
    print(city, "sampled", len(cases), "from", len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    spec = read(OUT / "sources.json")
    jobs = [(city, spec["perTile"], spec["samplingSalt"], args.fetch) for city in spec["regions"]]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(prepare, jobs))
