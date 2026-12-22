"""Freeze completely disjoint aerial windows and their source footprints for a new valley comparison."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds
from shapely.geometry import box, shape

from ..scene_training import atomic_json
from . import swiss_valley_labels, teacher_outlines
from . import train_fold_retrace as nz
from .valley_endpoint_cases import WEST_BERN, bern_sets
from .valley_endpoint_cases import WORK as ENDPOINTS

WORK = Path(".run/valley-review-v6")
SWISS = WEST_BERN.with_name("bern-2021-valley-review-confirmation.json")
LINZ = WEST_BERN.with_name("christchurch-valley-review-confirmation.json")
SEALED_SWISS = SWISS.with_name("bern-2021-valley-review-verification.json")
SEALED_LINZ = LINZ.with_name("christchurch-valley-review-verification.json")


def registration(region):
    if region == "new-bern":
        return SWISS
    if region == "new-nz":
        return LINZ
    if region == "sealed-bern":
        return SEALED_SWISS
    if region == "sealed-nz":
        return SEALED_LINZ
    raise ValueError("Unrecognised verification cohort")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bern(sealed=False, *, manifest=None, directory=None, keys=None, exclude=()):
    manifest = manifest or (SEALED_SWISS if sealed else SWISS)
    directory = directory or WORK / ("verification-bern" if sealed else "confirmation-bern")
    directory.mkdir(parents=True, exist_ok=True)
    if not manifest.exists():
        spec = json.loads(WEST_BERN.read_bytes())
        template = next(iter(spec["tiles"].values()))["url"]
        tiles = {}
        keys = keys or (
            ("2594-1199", "2595-1199", "2596-1198")
            if sealed
            else ("2594-1198", "2595-1198", "2596-1199", "2597-1199")
        )
        used = (
            set(bern_sets())
            | set(exclude)
            | (set(json.loads(SWISS.read_bytes())["tiles"]) if sealed else set())
        )
        for key in keys:
            if key in used:
                raise ValueError("Geographic split collision")
            url = template.replace("2597-1198", key)
            with urlopen(Request(url, method="HEAD"), timeout=45) as r:
                digest = r.headers["x-amz-meta-sha256"]
            if not digest or len(digest) != 64:
                raise ValueError("Missing provider checksum")
            tiles[key] = dict(url=url, sha256=digest, split="test")
        atomic_json(manifest, {**spec, "tiles": tiles})
    source = directory / "bern.citygml.zip"
    if not source.exists():
        source.symlink_to((ENDPOINTS / "confirmation-west/bern.citygml.zip").resolve())
    prior = swiss_valley_labels.MANIFEST
    try:
        swiss_valley_labels.MANIFEST = manifest
        swiss_valley_labels.sources(directory, fetch=True)
        swiss_valley_labels.ensure_partitions(directory)
    finally:
        swiss_valley_labels.MANIFEST = prior


def disjoint_windows(sealed=False, *, exclude=(), limit=12, clearance=400):
    existing = (
        [box(*v["bounds"]).buffer(400) for v in json.loads(LINZ.read_bytes())["windows"].values()]
        if sealed
        else []
    )
    existing.extend(box(*bounds).buffer(clearance) for bounds in exclude)
    for path in (nz.IMAGERY / "windows").glob("*.json"):
        m = json.loads(path.read_bytes())
        x, r, _, y, _, s = m["transform"]
        h, w = m["shape"][:2]
        existing.append(box(x, y + h * s, x + w * r, y).buffer(2))
    elevation = []
    for path in (nz.ELEVATION / "dsm").glob("*.tiff"):
        with rasterio.open(path) as ds:
            elevation.append(box(*ds.bounds))
    candidates = []
    for path in sorted((nz.IMAGERY / "tiles").glob("*.tiff")):
        with rasterio.open(path) as ds:
            if ds.crs.to_epsg() != 2193 or ds.width > ds.height:
                continue
            for row in (0, ds.height - ds.width):
                win = Window(0, row, ds.width, ds.width)
                bounds = ds.window_bounds(win)
                poly = box(*bounds)
                if any(poly.intersects(p) for p in existing) or not any(
                    p.covers(poly) for p in elevation
                ):
                    continue
                key = f"valley-{path.stem.lower()}-{row}"
                candidates.append(
                    (hashlib.sha256(key.encode()).hexdigest(), key, path, row, bounds)
                )
    accepted = []
    for _, key, path, row, bounds in sorted(candidates):
        if any(box(*bounds).distance(box(*a[-1])) < 400 for a in accepted):
            continue
        accepted.append((key, path, row, bounds))
        if len(accepted) == limit:
            break
    return accepted


def christchurch(
    sealed=False, *, registry=None, root=None, exclude=(), limit=12, clearance=400, source_windows=None
):
    registry = registry or (SEALED_LINZ if sealed else LINZ)
    outlines = registry.with_suffix(".geojson.gz")
    root = root or WORK / ("verification-christchurch" if sealed else "confirmation-christchurch")
    windows = root / "windows"
    shapes = root / "outlines"
    windows.mkdir(parents=True, exist_ok=True)
    shapes.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(registry.read_bytes()) if registry.exists() else None
    if manifest:
        if checksum(outlines) != manifest["footprintsSha256"]:
            raise ValueError("Changed NZ footprints")
        frozen = json.loads(gzip.decompress(outlines.read_bytes()))
        choices = [
            (k, nz.IMAGERY / "tiles" / v["tile"], v["row"], v["bounds"])
            for k, v in manifest["windows"].items()
        ]
    else:
        frozen = {}
        choices = (
            source_windows()
            if source_windows is not None
            else disjoint_windows(sealed, exclude=exclude, limit=limit, clearance=clearance)
        )
        if not choices:
            raise ValueError("No disjoint windows available")
    records = {}
    for key, path, row, bounds in choices:
        png = windows / (key + ".png")
        with rasterio.open(path) as ds:
            win = from_bounds(*bounds, transform=ds.transform).round_lengths()
            win = Window(round(win.col_off), round(win.row_off), win.width, win.height)
            if win.row_off != row or win.width != win.height:
                raise ValueError("Registered square differs from the source grid")
            size = nz.SIZE
            pixels = ds.read(
                (1, 2, 3), window=win, out_shape=(3, size, size), resampling=Resampling.average
            )
            Image.fromarray(np.moveaxis(pixels, 0, 2)).save(png)
        west, south, east, north = bounds
        g = (east - west) / size
        meta = dict(
            id=key, transform=[west, g, 0, north, 0, -g], shape=[size, size], sha256=checksum(png)
        )
        atomic_json(windows / (key + ".json"), meta)
        if key not in frozen:
            envelope = teacher_outlines.envelope_lonlat({"crs": "EPSG:2193"}, bounds)
            data = teacher_outlines.query(teacher_outlines.LINZ_OUTLINES, envelope, 2193)
            if (
                data.get("properties", {}).get("exceededTransferLimit")
                or len(data["features"]) >= 2000
            ):
                raise ValueError("Incomplete building list")
            accepted = []
            interior = box(*bounds).buffer(-2)
            for f in data["features"]:
                p = shape(f["geometry"])
                ident = f["properties"]["building_id"]
                if (
                    p.geom_type == "Polygon"
                    and p.is_valid
                    and 35 <= p.area <= 1600
                    and interior.covers(p)
                ):
                    accepted.append(
                        dict(
                            type="Feature",
                            properties=dict(building_id=ident),
                            geometry=f["geometry"],
                        )
                    )
            frozen[key] = dict(
                type="FeatureCollection",
                features=sorted(accepted, key=lambda f: f["properties"]["building_id"]),
            )
        atomic_json(shapes / (key + ".geojson"), frozen[key])
        records[key] = dict(
            tile=path.name,
            row=row,
            bounds=list(bounds),
            tileSha256=checksum(path),
            imageSha256=meta["sha256"],
            buildings=[f["properties"]["building_id"] for f in frozen[key]["features"]],
        )
        if manifest and records[key] != manifest["windows"][key]:
            raise ValueError("Changed NZ confirmation registration")
    ids = [i for r in records.values() for i in r["buildings"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate confirmation building")
    if not manifest:
        outlines.write_bytes(
            gzip.compress(
                json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode(), mtime=0
            )
        )
        atomic_json(
            registry,
            dict(
                windows=records,
                footprintsSha256=checksum(outlines),
                provider=teacher_outlines.LINZ_OUTLINES,
                source="Christchurch 0.075 m Urban Aerial Photos (2025), Toitū Te Whenua LINZ",
            ),
        )
    print(
        "Reserved",
        len(records),
        "new Christchurch windows,",
        len(ids),
        "enclosed buildings",
        flush=True,
    )


def fresh_jobs(sealed=False):
    prefix = "sealed" if sealed else "new"
    return [
        (key, region)
        for group, field in (("bern", "tiles"), ("nz", "windows"))
        for region in (prefix + "-" + group,)
        for key in json.loads(registration(region).read_bytes())[field]
    ]


def fresh_roofs(job, *, registry=None, directory=None):
    from functools import partial

    import cv2

    from . import heldout_linz_branches as linz
    from .heldout_valley_roofs import surveyed_valleys
    from .train_valley_branches import CACHE
    from .train_valley_endpoints import nz_classes, nz_coordinates, swiss_classes
    from .train_valley_junctions import registered_roofs, world_points
    from .valley_endpoint_cases import nz_sets

    key, region = job
    cv2.setNumThreads(1)
    sealed = region.startswith("sealed-")
    registry = registry or registration(region)
    if region.endswith("bern"):
        spec = json.loads(registry.read_bytes())["tiles"][key]
        for ident, image, poly, g, shift, tri in registered_roofs(
            directory or WORK / ("verification-bern" if sealed else "confirmation-bern"), key, spec
        ):
            world = partial(world_points, shift=shift, gsd=g)
            yield (
                str(ident),
                image,
                poly,
                g,
                surveyed_valleys(tri),
                world,
                partial(swiss_classes, transform=world, triangles=tri),
            )
    else:
        ids = set(json.loads(registry.read_bytes())["windows"][key]["buildings"])
        if sealed and any(
            ids & set(row["buildings"]) for row in json.loads(LINZ.read_bytes())["windows"].values()
        ):
            raise ValueError("Repeated physical confirmation roof")
        if any(ids & j[2] for j in nz_sets().values()):
            raise ValueError("Previously used building in new Christchurch sample")
        for im, poly, g, mask, offset, height, ground, refs, row in linz.reference_roofs(
            (key, "test", ids, CACHE),
            root=directory
            or WORK / ("verification-christchurch" if sealed else "confirmation-christchurch"),
        ):
            classify = partial(
                nz_classes, mask=mask, offset=offset, gsd=g, surface=height, ground=ground
            )
            yield str(row["building"]), im, poly, g, refs, partial(nz_coordinates, gsd=g), classify


def freeze_snapshots(job):
    from .. import fold_retrace
    from .valley_endpoint_cases import snapshot

    key, region = job
    out = WORK / (key + "-snapshot.json")
    source = checksum(registration(region))
    signature = dict(
        source=source, model=fold_retrace.model_identity(endpoints=False)["checkpointSha256"]
    )
    if out.is_file() and json.loads(out.read_bytes()).get("signature") == signature:
        return
    roofs = {ident: snapshot(im, poly, g) for ident, im, poly, g, *_ in fresh_roofs(job)}
    atomic_json(out, dict(signature=signature, roofs=roofs))
    print(key, len(roofs), flush=True)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("bern", "christchurch", "snapshots"))
    parser.add_argument("--sealed", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.stage == "snapshots":
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(freeze_snapshots, fresh_jobs(args.sealed)))
    else:
        (bern if args.stage == "bern" else christchurch)(args.sealed)
