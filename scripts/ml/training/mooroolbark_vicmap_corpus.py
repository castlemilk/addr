"""Build source-native Vicmap chips and a spatially separated Mooroolbark learning corpus."""

import hashlib
import io
import json
import math
import os
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from shapely import make_valid, union_all
from shapely.geometry import Point, Polygon, box, shape

from ..imagery_sources import zoom_mpp
from .common import ZOOM, local_to_tile_xy, pixel_to_local

WORK = Path(".run/mooroolbark-vicmap-local")
REPORT = Path("docs/mooroolbark-residential/vicmap-local-lines")
SURVEY = Path("data/training/roof-surfaces/c4bb1dc7b0c99fad")
ARCHIVE = Path(
    os.environ.get("ADDR_VICMAP_TILE_ARCHIVE", "/Volumes/gamma-systems-2/addr-tiles/vicmap")
)
START = "mooroolbark-residential-roofs-20261123"
SCALE = 256 * (1 << (20 - ZOOM))


def digest(value):
    return hashlib.sha256(value).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows))


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def refresh():
    from ..commercial_outline_corrections import client, get

    api = client()
    for project in ("mooroolbark", "mooroolbark-review"):
        cursor, changes = "", []
        while True:
            page = get(
                api,
                "ListChanges",
                dict(projectId=project, cursor=cursor, limit=500, includeDocuments=True),
            )
            batch = page.get("changes", [])
            if not batch:
                break
            end = str(batch[-1]["cursor"])
            if end == cursor:
                raise ValueError("Fieldwork history did not advance")
            cursor = end
            changes.extend(batch)
        save(WORK / (project + "-history.json"), dict(cursor=cursor, changes=changes))


@lru_cache(maxsize=24)
def frame(scene, signature, photo):
    root = Path("data/scenes") / scene
    path = root / "models" / (signature + ".json")
    model = json.loads((path if path.is_file() else root / "latest.json").read_text())
    if model["image_sha256"] != photo:
        raise ValueError("Unbound scene frame: " + scene)
    return {k: model[k] for k in ("centroid", "pixel_to_meters", "image_width", "image_height")}


def world(points, scene):
    return local_to_tile_xy(pixel_to_local(points, scene), scene) * SCALE


def norm_geometry(annotation, meta):
    """Fieldwork stores these review polygons normalized to the display crop."""
    crop = meta["crop"]
    dims = np.array([crop["width"], crop["height"]])
    origin = np.array([crop["x0"], crop["y0"]])
    return [np.asarray(ring) * dims + origin for ring in annotation["geometry"]["coordinates"]]


def tile_keys(bounds):
    left, top, right, bottom = bounds
    return [
        (x, y)
        for x in range(left // 256, (right - 1) // 256 + 1)
        for y in range(top // 256, (bottom - 1) // 256 + 1)
    ]


class Archive:
    def __init__(self):
        url = (ARCHIVE / "tiles.db").resolve().as_uri() + "?mode=ro&immutable=1"
        with sqlite3.connect(url, uri=True) as db:
            self.index = {
                (x, y): (name, sha)
                for x, y, name, sha in db.execute("SELECT x,y,path,sha256 FROM tiles WHERE z=20")
            }
        self.workers = ThreadPoolExecutor(max_workers=8)
        self.tile = lru_cache(maxsize=384)(self.read_tile)

    def read_tile(self, key):
        name, sha = self.index[key]
        if Path(name).parts[0] != "AERIAL_WM_256":
            raise ValueError("Unexpected archive layer")
        data = (ARCHIVE / name).read_bytes()
        if digest(data) != sha:
            raise ValueError("Vicmap checksum mismatch: " + name)
        with Image.open(io.BytesIO(data)) as im:
            if im.size != (256, 256):
                raise ValueError("Unexpected archive tile dimensions")
            return im.convert("RGB")

    def chip(self, row, *, workspace=None):
        left, top, right, bottom = row["bounds"]
        keys = tile_keys(row["bounds"])
        if any(k not in self.index for k in keys):
            return False
        result = Image.new("RGB", (right - left, bottom - top))
        for (x, y), image in zip(keys, self.workers.map(self.tile, keys), strict=True):
            result.paste(image, (256 * x - left, 256 * y - top))
        row["tiles"] = [[x, y, self.index[x, y][1]] for x, y in keys]
        path = (workspace or WORK) / "chips" / (row["id"] + ".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        result.save(path, compress_level=2)
        row["chipSha256"] = digest(path.read_bytes())
        return True


def history_items(through=None):
    rows = json.loads((WORK / "mooroolbark-review-history.json").read_text())
    if through is not None and int(rows["cursor"]) < through:
        raise ValueError("Refresh Fieldwork history to reach the requested revision")
    items = {}
    for change in rows["changes"]:
        if through is not None and int(change["cursor"]) > through:
            break
        if change["kind"] == "item":
            if change["operation"] == "delete":
                items.pop(change["id"], None)
            else:
                items[change["id"]] = change["document"]
    return items, str(through) if through is not None else rows["cursor"]


def make_row(uid, scope, scene_id, photo, scene, rings, extent=None, **fields):
    rings = [world(points, scene) for points in rings]
    support = world(extent, scene) if extent is not None else rings[0]
    margin = 0 if extent is not None else 30
    origin = np.floor(support.min(axis=0) - margin).astype(int)
    end = np.ceil(support.max(axis=0) + margin).astype(int)
    bounds = np.r_[origin, end].tolist()
    return dict(
        id=uid,
        scope=scope,
        scene=scene_id,
        frame=photo,
        bounds=bounds,
        rings=[(p - origin).round(5).tolist() for p in rings],
        g=zoom_mpp(scene["centroid"]["lat"], 20),
        **fields,
    )


def signed_inputs():
    # This pass copies only the input geometry. The judge reads the signed folds after drawing.
    for ref in records(SURVEY / "human-evaluation.jsonl"):
        scene = frame(ref["scene"], ref["sourceModelSignature"], ref["image"]["sha256"])
        yield make_row(
            ref["id"],
            "signed-fold-test",
            ref["scene"],
            ref["image"]["sha256"],
            scene,
            [ref["eave"]["ring"], *ref["eave"]["holes"]],
            sourceSignature=ref["sourceModelSignature"],
            reviewSha=ref["reviewSha256"],
        )


def fieldwork_outlines(items):
    for doc in items.values():
        meta = doc["metadata"]["addr"]
        if meta.get("family") not in ("corner", "join"):
            continue
        for ann in doc["annotations"]:
            prop = ann.get("properties", {}).get("addr", {})
            override = prop.get("overrides", {})
            if (
                prop.get("fieldworkReview", {}).get("origin") != "fieldwork-user-feedback"
                or override.get("status") != "confirmed"
                or override.get("geometry_reviewed") is not True
                or ann["geometry"]["type"] != "Polygon"
            ):
                continue
            if meta["family"] == "corner" and meta.get("objectKind") != "building":
                continue
            base = meta["base"]
            scene = frame(meta["sceneId"], base["modelSignature"], base["imageSha256"])
            rings = norm_geometry(ann, meta)
            if override.get("ring"):
                rings = [
                    np.array(override["ring"]),
                    *(np.array(h) for h in override.get("holes", [])),
                ]
            frame_box = box(1, 1, scene["image_width"] - 1, scene["image_height"] - 1)
            if not frame_box.covers(Polygon(rings[0], rings[1:])):
                continue
            yield make_row(
                doc["id"],
                "human-eave",
                meta["sceneId"],
                base["imageSha256"],
                scene,
                rings,
                item=doc["id"],
                revision=doc["revision"],
                annotation=ann["id"],
                family=meta["family"],
            )


def starter(items):
    by_pfi = {}
    for doc in items.values():
        meta = doc["metadata"]["addr"]
        if meta.get("family") == "residential-roof-review" and meta.get("pfi"):
            by_pfi.setdefault(str(meta["pfi"]), []).append(doc)
    for homes in by_pfi.values():
        roots = [d for d in homes if START in d["tags"]]
        if not roots:
            continue
        original = roots[0]
        latest = max(homes, key=lambda d: (d["createdAt"], d["id"]))
        meta = latest["metadata"]["addr"]
        source = meta["base"]
        scene = frame(meta["sceneId"], source["modelSignature"], source["imageSha256"])
        candidates = [
            a
            for a in latest["annotations"]
            if a["labelId"].endswith(("-proposed", "-current"))
            and a.get("geometry", {}).get("type") == "Polygon"
        ]
        selected = (
            candidates[-1]
            if candidates and meta.get("disposition") in ("match", "draft", "shared")
            else None
        )
        crop = meta["crop"]
        x, y, w, h = [crop[k] for k in ("x0", "y0", "width", "height")]
        extent = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        yield make_row(
            "pfi-" + str(meta["pfi"]),
            "unlabelled-address",
            meta["sceneId"],
            source["imageSha256"],
            scene,
            norm_geometry(selected, meta) if selected else [],
            extent=extent,
            pfi=str(meta["pfi"]),
            address=original["metadata"]["addr"]["streetAddress"],
            item=latest["id"],
            revision=latest["revision"],
            disposition=meta.get("disposition"),
        )


def world_shape(row):
    p = np.array(row["bounds"][:2])
    if not row["rings"]:
        return box(*row["bounds"])
    rings = [p + np.array(ring) for ring in row["rings"]]
    return make_valid(Polygon(rings[0], rings[1:]))


def split(rows):
    # Allocate geography before seeing any internal marks. A source tile or saved frame used
    # by an evaluation chip cannot contribute a pixel to the fit, even across project items.
    assigned = {"test": [], "validation": [], "train": []}
    for row in rows:
        geom = world_shape(row)
        xy = np.array(geom.centroid.coords[0]) // SCALE
        cell = f"{int(xy[0])}/{int(xy[1])}"
        row["cell"] = cell
        role = (
            "test"
            if row["scope"] == "signed-fold-test"
            else "validation"
            if int(digest(cell.encode())[:8], 16) % 5 == 0
            else "train"
        )
        assigned[role].append(row)
    blocked_tiles, blocked_frames = set(), set()
    for role, members in assigned.items():
        kept = []
        for row in sorted(members, key=lambda r: r["id"]):
            keys = set(tile_keys(row["bounds"]))
            if row["frame"] in blocked_frames or keys & blocked_tiles:
                row["split"] = "excluded-overlap"
            else:
                row["split"] = role
                kept.append(row)
        blocked_tiles.update(k for r in kept for k in tile_keys(r["bounds"]))
        blocked_frames.update(r["frame"] for r in kept)


def prepare(through=None):
    items, cursor = history_items(through)
    signed, homes = list(signed_inputs()), list(starter(items))
    if len(homes) != 135 or len({r["pfi"] for r in homes}) != 135:
        raise ValueError("The initial address set changed")
    boundary_path = Path("data/suburbs/mooroolbark/boundary.geojson")
    boundary = union_all(
        [shape(f["geometry"]) for f in json.loads(boundary_path.read_text())["features"]]
    )
    checked, shapes = [], []
    outside = 0
    for row in sorted(fieldwork_outlines(items), key=lambda r: r["id"]):
        geom = world_shape(row)
        if geom.geom_type != "Polygon" or not (18 <= geom.area * row["g"] ** 2 <= 1200):
            continue
        centre = geom.centroid
        n = 256 * 2**20
        point = Point(
            centre.x / n * 360 - 180,
            math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * centre.y / n)))),
        )
        if not boundary.covers(point):
            outside += 1
            continue
        if any(
            geom.intersects(s) and geom.intersection(s).area / geom.union(s).area > 0.65
            for s in shapes
        ):
            continue
        checked.append(row)
        shapes.append(geom)
    archive = Archive()
    try:
        all_rows = [*signed, *homes, *checked]
        rows = [r for r in all_rows if archive.chip(r)]
    finally:
        archive.workers.shutdown()
    if len([r for r in rows if r["scope"] != "human-eave"]) != len(signed) + 135:
        raise ValueError("A benchmark or starter Vicmap crop is incomplete")
    split(rows)
    jsonl(REPORT / "corpus.jsonl", rows)
    save(
        REPORT / "sources.json",
        dict(
            provider="Vicmap AERIAL_WM_256",
            zoom=20,
            fieldworkReviewCursor=cursor,
            candidateOutlines=len(checked),
            missingArchiveChips=len(all_rows) - len(rows),
            outsideSuburbReviewRecords=outside,
            boundarySha256=digest(boundary_path.read_bytes()),
            counts={
                s: dict(Counter(r["split"] for r in rows if r["scope"] == s))
                for s in sorted({r["scope"] for r in rows})
            },
        ),
    )
    print((REPORT / "sources.json").read_text(), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--through-cursor", type=int)
    args = parser.parse_args()
    if args.refresh:
        refresh()
    prepare(args.through_cursor)
