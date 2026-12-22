"""Read original classified building returns from the public Christchurch 2020–21 survey."""

import argparse
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree

import numpy as np
import rasterio
import requests
from shapely.geometry import box

from ..scene_training import atomic_json
from . import reserve_plane_roofs as fresh
from . import reserve_ridge_confirmation as second
from . import reserve_weak_ridge_roofs as first
from . import teacher_sources
from . import train_fold_retrace as nz
from .evaluate_roof_crests import read
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import saved

WORK = Path(".run/roof-surfaces-v21")
REGISTER = first.MANIFEST.with_name("christchurch-roof-returns-v21.json")
ROOT = "https://opentopography.s3.sdsc.edu/pc-bulk"
PREFIX = "NZ20_Canterbury/"
EPOCH = "christchurch_2020-2021"
NAME = re.compile(r"CL2_([A-Z]{2}\d{2})_202[01]_1000_(\d{2})(\d{2})\.laz$")


@cache
def origins():
    origin = {}
    for path in sorted((nz.IMAGERY / "tiles").glob("*.tiff")):
        sheet, _, _, _ = teacher_sources.parse_tile_name(path.stem)
        if sheet not in origin:
            with rasterio.open(path) as ds:
                origin[sheet] = teacher_sources.sheet_origin_from_tile(
                    path.stem, ds.bounds.left, ds.bounds.top
                )
    return origin


def catalog():
    file = WORK / "public-tiles.json"
    if file.exists():
        return read(file)
    params = {"list-type": 2, "prefix": PREFIX + "CL2_", "max-keys": 1000}
    tiles = {}
    while True:
        response = requests.get(ROOT, params=params, timeout=45)
        response.raise_for_status()
        doc = ElementTree.fromstring(response.content)
        for entry in doc.findall("{*}Contents"):
            key = entry.findtext("{*}Key")
            name = Path(key).name
            match = NAME.fullmatch(name)
            if not match or match[1] not in origins():
                continue
            x, y = origins()[match[1]]
            x += 480 * (int(match[3]) - 1)
            y -= 720 * (int(match[2]) - 1)
            tiles[name] = dict(
                bytes=int(entry.findtext("{*}Size")),
                bounds=[round(x, 3), round(y - 720, 3), round(x + 480, 3), round(y, 3)],
            )
        token = doc.findtext("{*}NextContinuationToken")
        if not token:
            break
        params["continuation-token"] = token
    atomic_json(file, tiles)
    return tiles


def download(name, tile, pinned):
    path = WORK / "raw" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if (
        not path.exists()
        or path.stat().st_size != tile["bytes"]
        or (pinned and digest(path) != pinned)
    ):
        for trial in range(3):
            with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
            try:
                with requests.get(
                    ROOT + "/" + PREFIX + name, stream=True, timeout=(15, 60)
                ) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as dest:
                        for block in response.iter_content(1024 * 1024):
                            dest.write(block)
                if tmp.stat().st_size != tile["bytes"] or (pinned and digest(tmp) != pinned):
                    raise ValueError("Incomplete or changed survey tile")
                tmp.replace(path)
                break
            except (requests.RequestException, ValueError):
                if trial == 2:
                    raise
            finally:
                tmp.unlink(missing_ok=True)
    return path


def crop_key(uid, bounds):
    return uid + "-" + hashlib.sha256(np.asarray(bounds, dtype="<f8").tobytes()).hexdigest()[:12]


def save_points(path, points):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez_compressed(tmp, xyz=points)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def extract(job):
    import laspy

    name, tile, roofs, pinned = job
    path = download(name, tile, pinned)
    sha = digest(path)
    parts = {key: WORK / "parts" / sha / (key + ".npz") for key, _ in roofs}
    missing = {key: b for key, b in roofs if not parts[key].exists()}
    if missing:
        arrays = {key: [] for key in missing}
        with laspy.open(path) as src:
            h = src.header
            if not any(
                "New Zealand Transverse Mercator" in str(getattr(v, "string", "")) for v in h.vlrs
            ):
                # Vendors also abbreviate the NZTM2000 WKT projection name.
                if not any(
                    "NZTM" in str(getattr(v, "string", ""))
                    or "2193" in str(getattr(v, "string", ""))
                    for v in h.vlrs
                ):
                    raise ValueError(f"Unregistered LAS coordinate system on {name}")
            left, bottom, right, top = tile["bounds"]
            if (
                h.mins[0] < left - 0.1
                or h.maxs[0] > right + 0.1
                or h.mins[1] < bottom - 0.1
                or h.maxs[1] > top + 0.1
            ):
                raise ValueError("Source point tile extent differs from NZTM registration")
            for p in src.chunk_iterator(750000):
                take = (np.asarray(p.classification) == 6) & ~np.asarray(p.withheld, dtype=bool)
                if not take.any():
                    continue
                x = np.asarray(p.x)[take]
                y = np.asarray(p.y)[take]
                z = np.asarray(p.z)[take]
                for key, (west, south, east, north) in missing.items():
                    keep = (x >= west) & (x < east) & (y > south) & (y <= north)
                    if keep.any():
                        arrays[key].append(
                            np.column_stack((x[keep] - west, north - y[keep], z[keep])).astype(
                                np.float32
                            )
                        )
        for key, arr in arrays.items():
            save_points(parts[key], np.concatenate(arr) if arr else np.empty((0, 3), np.float32))
    return name, sha


def panels():
    rows = {
        r["id"]: r["bounds"] for r in saved(first.SHAPES) + saved(second.SHAPES) + fresh.roster()[1]
    }
    # The wide source windows for the three established controls are used as registered by v19.
    reg = read(first.previous.FINAL_MANIFEST)
    wanted = {"1941024", "1941983", "1941984"}
    for w in reg["windows"].values():
        for uid in set(map(str, w["buildings"])) & wanted:
            rows[uid] = w["bounds"]
    return rows


def prepare(workers=5, *, roofs=None, register=REGISTER, reservation=fresh.MANIFEST):
    roofs = panels() if roofs is None else roofs
    reg = read(register) if register.exists() else None
    tiles = reg["tiles"] if reg else catalog()
    tasks = {}
    by_roof = {}
    for uid, b in sorted(roofs.items()):
        key = crop_key(uid, b)
        bounds = box(*b)
        names = [n for n, t in tiles.items() if box(*t["bounds"]).intersection(bounds).area > 0]
        by_roof[key] = sorted(names)
        for name in names:
            tasks.setdefault(name, []).append((key, b))
    if reg and (reg["keys"] != by_roof or reg["reservation"] != digest(reservation)):
        raise ValueError("Raw point reservation changed")
    jobs = [
        (n, tiles[n], r, reg["tiles"][n]["sha256"] if reg else None)
        for n, r in sorted(tasks.items())
    ]
    with ThreadPoolExecutor(workers) as pool:
        verified = {}
        for i, (n, sha) in enumerate(pool.map(extract, jobs), 1):
            verified[n] = {**tiles[n], "sha256": sha}
            if i % 12 == 0:
                print(i, "of", len(jobs), "source tiles", flush=True)
    chips = {}
    for key, names in by_roof.items():
        arrays = []
        for n in names:
            with np.load(
                WORK / "parts" / verified[n]["sha256"] / (key + ".npz"), allow_pickle=False
            ) as part:
                arrays.append(part["xyz"])
        xyz = np.unique(np.concatenate(arrays), axis=0) if arrays else np.empty((0, 3), np.float32)
        path = WORK / "returns" / (key + ".npz")
        save_points(path, xyz)
        chips[key] = digest(path)
    output = dict(
        epoch=EPOCH,
        crs="EPSG:2193",
        verticalDatum="NZVD2016",
        source=ROOT + "/" + PREFIX,
        licence="CC BY 4.0",
        reservation=digest(reservation),
        tiles=verified,
        keys=by_roof,
        crops=chips,
    )
    if reg and output != reg:
        raise ValueError("A frozen source or roof changed")
    atomic_json(register, output)
    print(len(chips), "registered crops from", len(verified), "source tiles", flush=True)


@cache
def registry(register=REGISTER):
    return read(register)


def points(uid, bounds, g, *, register=REGISTER):
    key = crop_key(uid, bounds)
    path = WORK / "returns" / (key + ".npz")
    if registry(register)["crops"].get(key) != digest(path):
        raise ValueError("Raw roof returns do not match this image")
    with np.load(path, allow_pickle=False) as chip:
        return chip["xyz"].astype(float) - [g * 0.5, g * 0.5, 0.0]


def available_points(uid, bounds, g, *, register=REGISTER):
    key = crop_key(uid, bounds)
    if (
        not register.is_file()
        or key not in registry(register)["crops"]
        or not (WORK / "returns" / (key + ".npz")).is_file()
    ):
        return None
    return points(uid, bounds, g, register=register)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    prepare(parser.parse_args().workers)
