"""Mine additional physical sawtooth roofs from archived survey meshes, away from evaluation tiles."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely import union_all
from shapely.affinity import affine_transform
from shapely.geometry import Polygon

from . import first_valley_sources as data
from .heldout_valley_roofs import surveyed_valleys
from .prepare_roof_crests import surveyed_crests
from .train_intersecting_pitches import rows
from .train_valleys import register_eaves
from .validate_valley_geographies import WORK as PRIOR
from .validate_valley_geographies import digest, read, write

WORK = Path(".run/valley-selection/development")
OUT = Path("docs/mooroolbark-residential/valley-selection")
REGIONS = {
    "2612-1267": "train",
    "2696-1261": "train",
    "2665-1258": "calibration",
    "2585-1221": "calibration",
}


def candidates(job):
    region, split, file, excluded = job
    records = read(file)
    chosen = []
    for uid, raw in records:
        if uid in excluded or not 6 <= len(raw) <= 260:
            continue
        tri = np.asarray(raw)
        xy = tri[:, :, :2].reshape(-1, 2)
        if xy.min() < 6 or xy.max() > 994 or np.ptp(xy, axis=0).max() > 110:
            continue
        # Require several parallel long triangle sides before the more expensive drainage audit.
        edges = np.roll(tri, -1, axis=1) - tri
        flat = edges[
            (abs(edges[:, :, 2]) < 0.55) & (np.linalg.norm(edges[:, :, :2], axis=2) > 6), :2
        ]
        if len(flat) < 5:
            continue
        dirs = flat / np.linalg.norm(flat, axis=1)[:, None]
        if not (np.sum(abs(dirs @ dirs.T) > 0.997, axis=1) >= 5).any():
            continue
        valleys = np.asarray(surveyed_valleys(tri)).reshape(-1, 2, 2)
        if len(valleys) < 2:
            continue
        size = np.linalg.norm(valleys[:, 1] - valleys[:, 0], axis=1)
        valleys = valleys[size >= 5]
        if len(valleys) < 2:
            continue
        shape = union_all([Polygon(t[:, :2]) for t in tri])
        if shape.geom_type != "Polygon" or not shape.is_valid or not 65 < shape.area < 3900:
            continue
        from shapely.geometry import Point

        through = [v for v in valleys if all(shape.exterior.distance(Point(p)) < 0.8 for p in v)]
        for a in through:
            u = (a[1] - a[0]) / np.linalg.norm(a[1] - a[0])
            spans = [
                b for b in through if abs(u @ (b[1] - b[0])) > 0.994 * np.linalg.norm(b[1] - b[0])
            ]
            lateral = np.array([b.mean(0) @ (u[::-1] * [-1, 1]) for b in spans])
            if len(lateral) >= 2 and np.ptp(lateral) > 2:
                chosen.append(uid)
                break
    return dict(region=region, split=split, tile=file.name[:9], ids=chosen)


def inspect():
    protected = {
        r["id"]
        for p in ("train", "calibration", "test", "regression", "human-evaluation")
        for r in rows(p)
    }
    protected.update(r["id"] for split in ("train", "calibration") for r in data.population(split))
    held = read(PRIOR / "survey/roster.json") + read(data.WORK / "confirmation/roster.json")
    protected.update(r["id"] for r in held)
    tiles = {r["tile"] for r in held}
    rosters = {s: {r["spatialGroup"] for r in data.population(s)} for s in ("train", "calibration")}
    jobs = []
    for region, section in REGIONS.items():
        for f in sorted((data.WORK / "bay-calibration" / region).glob("*.roofs.json")):
            tile = f.name[:9]
            opposite = "calibration" if section == "train" else "train"
            if tile in rosters[opposite] or tile in tiles:
                continue
            jobs.append((region, section, f, protected))
    WORK.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(candidates, jobs, chunksize=2))
    write(WORK / "inventory.json", results)
    for region in REGIONS:
        best = sorted([v for v in results if v["region"] == region], key=lambda v: -len(v["ids"]))
        print(region, [(v["tile"], len(v["ids"])) for v in best[:5]], flush=True)


def acquire(spec, *, output=None):
    tile, region, section = spec["tile"], spec["region"], spec["split"]
    folder = WORK / section / tile
    folder.mkdir(parents=True, exist_ok=True)
    src = data.WORK / "bay-calibration" / region
    prior = read(src / "selected.json")
    mesh = src / (tile + ".roofs.json")
    seal = read(src / "survey-partitions.json")
    if digest(mesh) != seal["partitions"][tile] or seal["source"] != prior["survey"]["sha256"]:
        raise ValueError("Survey partition changed")
    path = folder / (tile + ".tif")
    if not path.exists():
        # Official STAC search picks the closest survey year among published 10 cm captures.
        world = [int(n) * 1000 for n in tile.split("-")]
        from rasterio.warp import transform

        xx, yy = transform("EPSG:2056", "EPSG:4326", [world[0] + 500], [world[1] + 500])
        lon, lat = xx[0], yy[0]
        site = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissimage-dop10/items"
        with urlopen(
            site + f"?bbox={lon - 0.0001},{lat - 0.0001},{lon + 0.0001},{lat + 0.0001}&limit=50",
            timeout=30,
        ) as response:
            features = json.load(response)["features"]
        assets = [
            (v["id"], a["href"])
            for v in features
            for a in v["assets"].values()
            if tile in a["href"] and a["href"].endswith("_0.1_2056.tif")
        ]
        if not assets:
            raise ValueError("No 10 cm aerial for " + tile)
        year = int(prior["primary"]["url"].split("swissimage-dop10_")[1][:4])
        asset, url = min(assets, key=lambda q: abs(int(q[0].split("_")[1][:4]) - year))
        with (
            urlopen(url, timeout=60) as response,
            path.with_suffix(".download").open("wb") as handle,
        ):
            import shutil

            shutil.copyfileobj(response, handle)
        path.with_suffix(".download").replace(path)
        write(
            folder / "source.json",
            dict(
                tile=tile,
                aerial=url,
                aerialSha=digest(path),
                survey=prior["survey"],
                meshSha=digest(mesh),
                split=section,
            ),
        )
    metadata = read(folder / "source.json")
    if output is not None:
        folder = output / section / tile
        folder.mkdir(exist_ok=True, parents=True)
    if digest(path) != metadata["aerialSha"]:
        raise ValueError("Aerial changed")
    cv2.setNumThreads(1)
    g = 0.125
    records = dict(read(mesh))
    out = []
    with rasterio.open(path) as tif:
        expected = tuple(int(i) * 1000 for i in tile.split("-"))
        if tif.crs.to_epsg() != 2056 or tif.res != (0.1, 0.1) or tif.bounds[:2] != expected:
            raise ValueError("Misregistered tile")
        for uid in spec["ids"]:
            tri = np.asarray(records[uid])
            shape = union_all([Polygon(t[:, :2]) for t in tri])
            x, y, right, top = shape.bounds
            lo = np.floor((np.array([x, 1000 - top]) - 5) / g)
            hi = np.ceil((np.array([right, 1000 - y]) + 5) / g)
            w, h = (hi - lo).astype(int)
            rgb = tif.read(
                (1, 2, 3),
                window=Window(*(lo * g / 0.1), w * g / 0.1, h * g / 0.1),
                out_shape=(3, h, w),
                resampling=Resampling.average,
            )
            im = Image.fromarray(np.moveaxis(rgb, 0, 2))
            origin = np.array([-lo[0] - 0.5, 1000 / g - lo[1] - 0.5])
            aff = [1 / g, 0, 0, -1 / g]
            origin += register_eaves(im, affine_transform(shape, [*aff, *origin]), g)
            roof = affine_transform(shape.simplify(0.55, preserve_topology=True), [*aff, *origin])
            file = folder / (uid + ".png")
            im.save(file)
            crests = surveyed_crests(tri)
            lines = [
                dict(kind=k, points=(p * [1, -1] / g + origin).tolist())
                for k, vals in (
                    ("valley", surveyed_valleys(tri)),
                    ("ridge", crests["ridge"]),
                    ("hip", crests["hip"]),
                )
                for p in np.asarray(vals)
            ]
            out.append(
                dict(
                    id=uid,
                    spatialGroup=tile,
                    split=section,
                    metresPerPixel=g,
                    image=dict(path=str(file), sha256=digest(file)),
                    internalLines=lines,
                    eave=dict(
                        ring=list(roof.exterior.coords),
                        holes=[list(h.coords) for h in roof.interiors],
                    ),
                )
            )
    write(folder / "rows.json", out)
    print(section, tile, len(out), flush=True)
    return metadata


def prepare():
    inventory = read(WORK / "inventory.json")
    todo = []
    for region in REGIONS:
        physical = sorted(
            (v for v in inventory if v["region"] == region and len(v["ids"]) >= 1),
            key=lambda v: (-len(v["ids"]), v["tile"]),
        )
        todo.extend(physical[:3])
    if len({job["tile"] for job in todo}) != len(todo):
        raise ValueError("Repeated tile")
    with ProcessPoolExecutor(4) as pool:
        specs = list(pool.map(acquire, todo))
    OUT.mkdir(exist_ok=True, parents=True)
    write(OUT / "added-sources.json", specs)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "inspect":
        inspect()
    else:
        prepare()
