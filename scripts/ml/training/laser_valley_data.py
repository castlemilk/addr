"""Reserve a further survey area and acquire public, separately measured height rasters."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from urllib.request import Request, urlopen

import numpy as np
import rasterio

from ..scene_training import atomic_json
from . import missing_valley_inputs as data
from . import missing_valley_roster as roster
from .prepare_parallel_folds import compressed, saved

OUT = roster.OUT / "laser"
WORK = roster.WORK / "laser"
AREA = "new-sheet"
SHEET = "1167-12"
TILES = tuple(f"{x}-{y}" for x in (2607, 2608, 2609) for y in (1204, 1205))
MANIFEST, SHAPES = OUT / "source.json", OUT / "inputs.json.gz"
DSM = OUT / "height-sources.json"
BASE_URL = "https://data.geo.admin.ch/ch.swisstopo.swisssurface3d-raster"


def reserve():
    if not MANIFEST.exists():
        for path in roster.OUT.parent.rglob("*.json"):
            if path.name not in ("source.json", "bern.json") and not path.name.endswith(
                "-source.json"
            ):
                continue
            m = json.loads(path.read_bytes())
            if SHEET in m.get("buildings", {}).get("url", "") or set(TILES) & set(
                m.get("tiles", {})
            ):
                raise ValueError(f"New evaluation area overlaps {path}")
    roster.source.reserve_swiss(
        folder=WORK / AREA,
        manifest=MANIFEST,
        shapes=SHAPES,
        tiles=TILES,
        sheet=SHEET,
        per_tile=82,
        seed="laser-valleys-37.1",
    )
    ids = [q["id"] for block in saved(SHAPES).values() for q in block]
    seen = {u for _, u in roster.previous.drawings()}
    for area in ("detector", "scorer", "scorer-west", "fresh"):
        seen.update(q["id"] for rows in saved(roster.files(area)[2]).values() for q in rows)
    for p, key in (
        ("detector-fit.json", "trainingIds"),
        ("ranker-fit.json", "trainingIds"),
        ("calibration.json", "roofIds"),
    ):
        seen.update(json.loads((roster.OUT / p).read_bytes())[key])
    if seen & set(ids) or len(ids) != len(set(ids)) or not ids:
        raise ValueError("Further sheet is not independent")
    print("Further independent roofs", len(ids), flush=True)


def jobs(area):
    return [(area, t) for t in TILES] if area == AREA else data.jobs(area)


def files(area):
    return (WORK / AREA, MANIFEST, SHAPES) if area == AREA else roster.files(area)


def frames(area, tile):
    if area == AREA:
        folder, manifest, shapes = files(area)
        yield from roster.source.frames(
            "Bern", tile, folder=folder, manifest=manifest, swiss_shapes=shapes
        )
    else:
        yield from data.frames(area, tile)


def footprint_ties(area, t):
    """Return the geographic northwest bounds of the same 2D footprints used to register RGB.

    The decoder retains just two extrema per building. Heights, interior coordinates and
    roof-face membership are never returned to the detector.
    """
    if area == "calibration":
        folder, _ = data.old.run.old.prior.data.labels.crests.bern_sets()[t]
    else:
        folder, _, _ = files(area)
    ties = {}
    for uid, parts in json.loads((folder / (t + ".roofs.json")).read_bytes()):
        xy = np.asarray([[point[:2] for point in ring] for ring in parts]).reshape(-1, 2)
        ties[uid] = (xy[:, 0].min(), 1000 - xy[:, 1].max(), xy[:, 0].max(), 1000 - xy[:, 1].min())
    return ties


def grid_origin(bounds, roof, g, cell):
    anchored = np.asarray(bounds) / g - 0.5
    registered = np.asarray(roof.bounds)
    shift = registered[:2] - anchored[:2]
    if (
        not np.allclose(registered[2:] - anchored[2:], shift, atol=1e-5, rtol=0)
        or np.max(abs(shift)) * g > 3.001
    ):
        raise ValueError("Geographic and photographed roof extents differ")
    return np.full(2, cell / (2 * g) - 0.5) + shift


def new_baseline(tile):
    rows = []
    for uid, im, roof, g in frames(AREA, tile):
        raw, signed = data.old.run.batch.previous(uid, im, roof, g)
        parent = data.baseline.first.baseline.compute(
            im, roof, g, raw, data.old.run.options(uid, im, roof, g, raw, signed)
        )
        graph, opts = data.baseline.compute(im, roof, g, parent, compare=True)
        rows.append(
            dict(
                id=uid,
                input=signed,
                base={**data.old.compact(graph), "faceAudit": graph["faceAudit"]},
                candidates=[q["points"] for q in opts],
            )
        )
    compressed(
        data.base_path(AREA, tile),
        dict(checkpoint=data.baseline.first.digest(data.baseline.CARD), rows=rows),
    )
    print("Prepared v36.1", tile, len(rows), flush=True)


def acquire(tile):
    prefix = "swisssurface3d-raster_2023_" + tile
    url = f"{BASE_URL}/{prefix}/{prefix}_0.5_2056_5728.tif"
    path = WORK / "heights" / (tile + ".tif")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        with urlopen(Request(url, headers={"User-Agent": "addr-roof-research"}), timeout=60) as r:
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                while chunk := r.read(1024 * 1024):
                    f.write(chunk)
            tmp.replace(path)
    x, y = (int(v) * 1000 for v in tile.split("-"))
    with rasterio.open(path) as ds:
        if (
            ds.crs.to_epsg() != 2056
            or ds.count != 1
            or ds.res != (0.5, 0.5)
            or not np.allclose(tuple(ds.bounds), (x, y, x + 1000, y + 1000))
        ):
            raise ValueError("Unregistered height tile")
    print("Registered height tile", tile, flush=True)
    return tile, dict(url=url, sha256=data.baseline.first.digest(path), year=2023, cellM=0.5)


def fetch():
    areas = ("scorer", "scorer-west", "calibration", "confirmation", "fresh", AREA)
    tiles = sorted({t for area in areas for _, t in jobs(area)})
    with ThreadPoolExecutor(8) as pool:
        rows = dict(pool.map(acquire, tiles))
    desc = dict(
        product="swissSURFACE3D Raster", attribution="© swisstopo", crs="EPSG:2056", tiles=rows
    )
    if DSM.is_file() and json.loads(DSM.read_bytes()) != desc:
        raise ValueError("Public height source changed")
    atomic_json(DSM, desc)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("action", choices=("reserve", "fetch", "baseline"))
    action = arg.parse_args().action
    if action == "baseline":
        with ProcessPoolExecutor(6, initializer=data.old.run.train.dev.init) as pool:
            list(pool.map(new_baseline, TILES))
    elif action == "reserve":
        reserve()
    else:
        fetch()
