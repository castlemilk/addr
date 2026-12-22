"""Reserve unseen imagery and prepare footprint-only inputs for the whole-wing roof test."""

import argparse
import hashlib
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from shapely.geometry import Polygon

from ..scene_training import atomic_json
from . import roof_face_confirmation as earlier
from . import roof_face_labels as labels
from . import swiss_valley_labels as survey
from .prepare_parallel_folds import compressed, saved
from .reserve_line_continuity import asset

WORK = Path(".run/roof-wing-axes-v33")
OUT = Path("docs/mooroolbark-residential/roof-wing-axes-v33")
FOLDER = WORK / "bern"
BERN = OUT / "bern.json"
SHAPES = OUT / "footprints.json.gz"
MANIFEST = OUT / "christchurch.json"
LATE = OUT / "verification-flight.json"
SWISS_SHAPES = OUT / "bern-inputs.json.gz"
TILES = ("2603-1198", "2604-1198", "2604-1199")
SHEET = "1167-31"
roster = partial(earlier.source.roster, MANIFEST, SHAPES)
inputs = partial(earlier.source.inputs, manifest=MANIFEST, shapes=SHAPES)


def reserve_swiss(
    *,
    folder=FOLDER,
    manifest=BERN,
    shapes=SWISS_SHAPES,
    tiles=TILES,
    sheet=SHEET,
    per_tile=55,
    seed="wing-axes/",
):
    manifest.parent.mkdir(parents=True, exist_ok=True)
    groups = list(survey.MANIFEST.parent.glob("bern-2021*.json"))
    groups.extend(manifest.parent.parent.glob("*/bern.json"))
    known = [earlier.source.read(p) for p in groups if p != manifest]
    if any(set(tiles).intersection(s.get("tiles", {})) for s in known):
        raise ValueError("Reserved Swiss tile has already been evaluated")
    template = earlier.source.read(earlier.BERN)
    if any(sheet in s.get("buildings", {}).get("url", "") for s in known):
        raise ValueError("Reserved survey sheet was used before")
    if not manifest.exists():
        tile, first = next(iter(template["tiles"].items()))
        image = first["url"]
        mesh = template["buildings"]["url"].replace("1166-23", sheet)
        atomic_json(
            manifest,
            {
                **template,
                "tiles": {k: {**asset(image.replace(tile, k)), "split": "test"} for k in tiles},
                "buildings": asset(mesh),
            },
        )
    orig = survey.MANIFEST
    try:
        survey.MANIFEST = manifest
        survey.sources(folder, fetch=True)
        survey.ensure_partitions(folder)
    finally:
        survey.MANIFEST = orig
    cv2.setNumThreads(1)
    keys = {}
    for t, spec in earlier.source.read(manifest)["tiles"].items():
        rows = []
        for uid, _, roof, g, *_ in labels.crests.registered_roofs(folder, t, spec):
            rows.append(
                dict(
                    id=uid,
                    g=g,
                    ring=np.asarray(roof.exterior.coords[:-1]).tolist(),
                    holes=[np.asarray(h.coords[:-1]).tolist() for h in roof.interiors],
                )
            )
        keys[t] = sorted(rows, key=lambda r: hashlib.sha256((seed + r["id"]).encode()).digest())[
            :per_tile
        ]
    if shapes.exists() and saved(shapes) != keys:
        raise ValueError("Frozen footprint roster changed")
    if not shapes.exists():
        compressed(shapes, keys)
    print("Reserved Swiss buildings", {t: len(v) for t, v in keys.items()}, flush=True)


def frames(city, key, *, folder=FOLDER, manifest=BERN, swiss_shapes=SWISS_SHAPES):
    if city == "Bern":
        spec = earlier.source.read(manifest)["tiles"][key]
        path = folder / (key + ".tif")
        survey.verify(path, spec)
        with rasterio.open(path) as ds:
            im = Image.fromarray(
                np.moveaxis(
                    ds.read((1, 2, 3), out_shape=(3, 4238, 4238), resampling=Resampling.average),
                    0,
                    2,
                )
            )
        for q in saved(swiss_shapes)[key]:
            yield q["id"], im, Polygon(q["ring"], q["holes"]), q["g"]
    else:
        im, roof, g, *_ = inputs(key)
        yield key, im, roof, g


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("region", choices=("Bern", "Christchurch"))
    if arg.parse_args().region == "Bern":
        reserve_swiss()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        earlier.reserve_nz(
            manifest=MANIFEST,
            shapes=SHAPES,
            extra_history=(earlier.SHAPES,),
            seed="wing-axes-v33/",
            per_group=12,
        )
