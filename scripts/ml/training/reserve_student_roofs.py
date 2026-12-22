"""Reserve new survey sheets geographically separate from the entire previous experiment."""

import hashlib
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import redirect_stdout
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window

from . import swiss_valley_labels as survey
from .student_roof_data import CHIPS, DEST, WORK, digest, prev, read, write

SITES = {
    "Wil": (2721, 1257, 2022, "1073-42"),
    "Wohlen": (2662, 1244, 2024, "1090-34"),
    "Sursee": (2650, 1224, 2024, "1129-23"),
    "Rapperswil": (2705, 1231, 2022, "1112-44"),
    "Bulle": (2570, 1163, 2023, "1225-31"),
}
BASE = "https://data.geo.admin.ch/ch.swisstopo."
ROOT = WORK / "sealed"


def fetch(path, product, stem, suffix):
    link = BASE + product + "/" + stem + "/" + stem + suffix
    pin = path.with_suffix(".source.json")
    if path.exists() and pin.exists():
        spec = read(pin)
        if spec["url"] != link or digest(path) != spec["sha256"]:
            raise ValueError("Changed source")
        return spec
    for i in range(3):
        try:
            partial = path.with_suffix(".part")
            with urlopen(link, timeout=100) as src, partial.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            partial.replace(path)
            spec = dict(url=link, sha256=digest(path))
            write(pin, spec)
            return spec
        except OSError:
            if i == 2:
                raise
            time.sleep(2 * (i + 1))


def prepare_site(name):
    x, y, year, sheet = SITES[name]
    folder = ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    product = "swissbuildings3d_3_0"
    z = fetch(
        folder / "bern.citygml.zip", product, f"{product}_{year}_{sheet}", "_2056_5728.citygml.zip"
    )
    tiles = [f"{u}-{v}" for u in range(x - 2, x + 3) for v in range(y - 2, y + 3)]
    spec = folder / "mesh.json"
    write(spec, dict(buildings=z, tiles=dict.fromkeys(tiles), triangulatedSubsetOnly=True))
    with (
        patch.object(survey, "MANIFEST", spec),
        (folder / "partition.log").open("w") as log,
        redirect_stdout(log),
    ):
        survey.ensure_partitions(folder)
    old = read(prev.WORK / "plan.json")
    previous = set(old["tiles"]) | set(old["oldTiles"])
    selected = []
    for t in tiles:
        n = len(read(folder / (t + ".roofs.json")))
        distance = min(
            float(
                np.linalg.norm(
                    np.array(list(map(int, t.split("-")))) - np.array(list(map(int, p.split("-"))))
                )
            )
            for p in previous
        )
        if distance >= 5 and n >= 30:
            selected.append((-n, t))
    # Select dense tiles by building count alone. Never count matches to decide inclusion.
    selected = [t for _, t in sorted(selected)[:5]]
    if not selected:
        raise ValueError(f"Empty source {name}")
    print(name, selected, flush=True)
    return [(name, t) for t in selected]


def image(job):
    name, t = job
    product = "swissimage-dop10"
    year = SITES[name][2]
    folder = ROOT / name
    photo = folder / (t + ".tif")
    try:
        ref = fetch(photo, product, f"{product}_{year}_{t}", "_0.1_2056.tif")
    except OSError as e:
        print("No matching photo", t, e)
        return dict(tile=t, site=name, skipped=str(e))
    with rasterio.open(photo) as src:
        if (
            src.res != (0.1, 0.1)
            or src.crs.to_epsg() != 2056
            or tuple([src.bounds.left, src.bounds.bottom])
            != tuple(int(x) * 1000 for x in t.split("-"))
        ):
            raise ValueError("Wrong grid")
    return dict(tile=t, site=name, photo=ref, mesh=read(folder / "bern.citygml.source.json"))


def generate(job):
    name, t = job
    path = ROOT / name / (t + ".roofs.json")
    stamp = ROOT / (t + "-checks.json")
    files = [ROOT / (t + suffix) for suffix in (".npy", "-inputs.json", "-labels.json")]
    if stamp.exists():
        record = read(stamp)
        if record[1] != [digest(f) for f in files]:
            raise ValueError("Changed confirmation")
    else:
        record = prev.large.tile_batch((path, set()), output=ROOT)
        if record is None:
            raise ValueError("Empty holdout")
        write(stamp, record)
    # Recover original source image windows only and require exact RGB byte matches.
    items = read(files[1])["items"]
    raw = dict(read(path))
    with rasterio.open(path.with_name(t + ".tif")) as raster:
        for uid, sha in {s["uid"]: s["sha"] for s in items}.items():
            target = CHIPS / (uid + ".png")
            if target.exists():
                with Image.open(target) as im:
                    if hashlib.sha256(im.tobytes()).hexdigest() != sha:
                        raise ValueError("Photo changed")
                continue
            p = prev.large.surface(raw[uid], np.zeros(2), 0.125)[0][2].simplify(0.96)
            lo = np.floor(np.array(p.bounds[:2]) + [0, 8000] - 120)
            w, h = (np.ceil(np.array(p.bounds[2:]) + [0, 8000] + 120) - lo).astype(int)
            win = Window(*(lo * 1.25), w * 1.25, h * 1.25)
            rgb = raster.read(
                (1, 2, 3), window=win, out_shape=(3, h, w), resampling=Resampling.average
            )
            a = np.moveaxis(rgb, 0, 2).copy()
            if hashlib.sha256(a.tobytes()).hexdigest() != sha:
                raise ValueError("Photo mismatch")
            Image.fromarray(a).save(target, compress_level=1)
    print(t, record[3], flush=True)
    return record


def reserve():
    CHIPS.mkdir(exist_ok=True, parents=True)
    DEST.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(4) as pool:
        tiles = [r for site in pool.map(prepare_site, SITES) for r in site]
    with ThreadPoolExecutor(4) as pool:
        sources = list(pool.map(image, tiles))
    write(
        DEST / "sources.json",
        dict(tiles=sources, product="SWISSIMAGE and swissBUILDINGS3D", attribution="© swisstopo"),
    )
    with ProcessPoolExecutor(4) as pool:
        records = list(
            pool.map(generate, [(v["site"], v["tile"]) for v in sources if "photo" in v])
        )
    old = read(prev.WORK / "plan.json")
    seen = set(old["excluded"])
    photos = set()
    for split in prev.SPLITS:
        for t, *_ in prev.manifest(split):
            rows = read(prev.WORK / (t + "-inputs.json"))["items"]
            photos.update(r["sha"] for r in rows)
            seen.update(r["uid"] for r in rows)
    for t, *_ in records:
        rows = read(ROOT / (t + "-inputs.json"))["items"]
        ids = {r["uid"] for r in rows}
        hashes = {r["sha"] for r in rows}
        if seen & ids or photos & hashes:
            raise ValueError("Duplicate address or image")
        seen |= ids
        photos |= hashes
    write(
        DEST / "reserve.json",
        dict(
            tiles=records,
            prior=digest(prev.WORK / "plan.json"),
            sources=digest(DEST / "sources.json"),
        ),
    )
    print("sealed", len(records), sum(r[2] for r in records), sum(r[3] for r in records))


if __name__ == "__main__":
    reserve()
