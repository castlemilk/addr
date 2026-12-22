"""Registered image, older surface for inference, later survey for judging and geometry-only splits."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon, box, shape

from .. import fold_retrace
from .. import roof_height_ridges as model
from . import evaluate_stepped_ridges as earlier
from . import reserve_stepped_ridges as v19
from . import reserve_weak_ridge_roofs as source
from . import train_fold_retrace as nz
from . import weak_ridge_heights as heights
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved

KINDS = ("ridge", "hip", "valley")


@dataclass
class Case:
    id: str
    split: str
    photo: Image.Image
    roof: Polygon
    g: float
    history: model.Surface
    judge: model.Surface
    mask: np.ndarray

    def classify(self, points):
        p = np.asarray(points, float).reshape(-1, 2, 2)
        if not len(p):
            return np.empty(0, int)
        return nz.height_labels(
            p, self.mask, self.judge.offset, self.g, self.judge.dsm, self.judge.terrain
        )

    def references(self):
        p, _ = fold_retrace.extract(self.photo, self.roof, self.g)
        c = self.classify(p)
        return {k: p[c == i].tolist() for i, k in enumerate(KINDS, 1)}


def surface(epoch, bounds, poly, g):
    zs, ground, offset = heights.grids(epoch, bounds, poly, g)
    return model.Surface(
        zs, ground, offset, g, heights.OLDER if epoch == "older" else nz.ELEVATION.name
    )


def case(uid, split, photo, roof, g, bounds):
    mask = np.zeros((photo.height, photo.width), np.uint8)
    for i, r in enumerate([roof.exterior, *roof.interiors]):
        cv2.fillPoly(mask, [np.rint(r.coords).astype(np.int32)], int(i == 0))
    return Case(
        uid,
        split,
        photo,
        roof,
        g,
        surface("older", bounds, roof, g),
        surface("judge", bounds, roof, g),
        mask,
    )


@lru_cache(maxsize=1)
def roster():
    reg = read(source.MANIFEST)
    if reg["shapesSha256"] != digest(source.SHAPES) or reg["previousModel"] != digest(
        model.parent.REGISTRATION
    ):
        raise ValueError("Frozen footprint sample or v19 changed")
    return reg, saved(source.SHAPES)


def fresh_cases(split):
    reg, rows = roster()
    for row in rows:
        if row["split"] == split:
            photo, roof, g = source.photo_case(row, reg)
            yield case(row["id"], split, photo, roof, g, row["bounds"])


def registered_cases(split, *, only_stepped=True):
    selected = {}
    for r in saved(earlier.REPORT / "held-out-roofs.json.gz"):
        if r["split"] == split:
            selected.setdefault(r["area"][0], set()).add(r["id"])
    registry = read(earlier.CHRISTCHURCH[split])
    for key, ids in selected.items():
        bounds = registry["windows"][key]["bounds"]
        meta = read(v19.NZ_ROOT / "windows" / (key + ".json"))
        path = v19.NZ_ROOT / "windows" / (key + ".png")
        if digest(path) != meta["sha256"]:
            raise ValueError("Registered source aerial changed")
        g = meta["transform"][1]
        with Image.open(path) as im:
            photo = im.convert("RGB")
        for f in read(v19.NZ_ROOT / "outlines" / (key + ".geojson"))["features"]:
            uid = str(f["properties"]["building_id"])
            if uid not in ids:
                continue
            roof = source.geometry_pixels(shape(f["geometry"]), bounds, g)
            if not only_stepped or model.parent.eave_groups(roof, g):
                yield case(uid, split, photo, roof, g, bounds)


def training_window(key, ids):
    from . import heldout_linz_branches as laser

    meta = read(nz.IMAGERY / "windows" / (key + ".json"))
    x, res, _, y, _, _ = meta["transform"]
    width = res * meta["shape"][1]
    bounds = (x, y - width, x + width, y)
    original = None
    for photo, roof, g, mask, offset, dsm, terrain, _, row in laser.reference_roofs(
        (key, "train", set(ids), None)
    ):
        if original is None:
            original = surface("older", bounds, box(0, 0, photo.width, photo.height), g)
        yield Case(
            str(row["building"]),
            "historical-train",
            photo,
            roof,
            g,
            original,
            model.Surface(dsm, terrain, offset, g, nz.ELEVATION.name),
            mask,
        )
