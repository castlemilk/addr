"""Fetch independent surface data, then register by matching photographs without labels."""

import json
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np
import rasterio
from rasterio.warp import transform

from .lower_section_neighbours import locations
from .section_contact_data import DEST, SPLITS, WORK, bank, digest, read, write
from .section_rank_data import TESTS, large

STAC = (
    "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swisssurface3d-raster/items"
)
LASER = WORK / "surface"
ORIGINS = WORK / "alignment"
SOURCES = DEST / "surfaces.json"
GROUPS = (*SPLITS, *TESTS, "wide")


def frames(groups=GROUPS):
    by = defaultdict(list)
    plan = read(WORK / "plan.json")
    maps = locations()
    old = {p.name[:9]: p for root in large.TILES for p in Path(root).glob("*.roofs.json")}
    for g in groups:
        photos = read(bank.WORK / (g + "-images.json"))["photos"] if g in TESTS else {}
        for r in read(WORK / (g + "-contact.json"))["rows"]:
            if r["j"] is None:
                continue
            uid = r["uid"]
            if g in SPLITS:
                t = r["tile"]
                mesh = Path(plan["tiles"][t])
                im = WORK / "chips" / (uid + ".png")
            elif g == "wide":
                t = r["tile"]
                mesh = old[t]
                im = large.DIR / (uid[3:11] + ".png")
                # Only a subset of these frames was saved by the previous viewer.
                if not im.exists():
                    im = None
            else:
                frame = photos[uid]
                t = frame["tile"]
                mesh = maps[t][0]
                im = Path(frame["path"])
            by[t].append((uid, mesh.with_name(t + ".tif"), im))
    return by


def valid(path, t):
    x, y = (int(v) * 1000 for v in t.split("-"))
    with rasterio.open(path) as src:
        if not (
            src.count == 1
            and src.res == (0.5, 0.5)
            and src.crs.to_epsg() == 2056
            and np.allclose(src.bounds, (x, y, x + 1000, y + 1000), rtol=0, atol=0.001)
        ):
            raise ValueError("Wrong surface grid")


def obtain(t):
    cached = [
        Path(".run/missing-valleys-v37/laser/heights") / (t + ".tif"),
        Path(".run/local-terrace-steps/height-tiles") / (t + ".tif"),
        LASER / (t + ".tif"),
    ]
    for f in cached:
        if f.exists():
            valid(f, t)
            source = read(f.with_suffix(".json")) if f.with_suffix(".json").exists() else {}
            sha = digest(f)
            if source.get("sha256", sha) != sha:
                raise ValueError("Changed surface")
            return dict(path=str(f), tile=t, sha256=sha, url=source.get("url"))
    x, y = (int(v) * 1000 for v in t.split("-"))
    lon, lat = [c[0] for c in transform("EPSG:2056", "EPSG:4326", [x + 500], [y + 500])]
    query = (
        STAC + f"?bbox={lon - 0.00001},{lat - 0.00001},{lon + 0.00001},{lat + 0.00001}&limit=100"
    )
    headers = {"User-Agent": "addr-roof-research"}
    for attempt in range(3):
        try:
            with urlopen(Request(query, headers=headers), timeout=30) as resp:
                records = json.load(resp)["features"]
            assets = [
                (abs(int(v["id"].split("_")[1]) - 2023), a["href"])
                for v in records
                if v["id"].endswith("_" + t)
                for name, a in v["assets"].items()
                if name.endswith("_0.5_2056_5728.tif")
            ]
            if not assets:
                return dict(tile=t, unavailable=True)
            url = min(assets)[1]
            if urlparse(url).hostname != "data.geo.admin.ch" or not url.startswith("https://"):
                raise ValueError("Unexpected provider")
            f = cached[-1]
            tmp = f.with_suffix(".part")
            with urlopen(Request(url, headers=headers), timeout=55) as resp, tmp.open("wb") as file:
                shutil.copyfileobj(resp, file)
            valid(tmp, t)
            tmp.replace(f)
            item = dict(path=str(f), tile=t, sha256=digest(f), url=url)
            write(f.with_suffix(".json"), item)
            return item
        except OSError as e:
            if attempt == 2:
                print("unavailable", t, str(e))
                return dict(tile=t, unavailable=True)
            time.sleep(attempt + 1)


def acquire():
    LASER.mkdir(exist_ok=True)
    groups = frames()
    with ThreadPoolExecutor(5) as pool:
        data = {}
        for item in pool.map(obtain, groups):
            data[item["tile"]] = item
            if len(data) % 25 == 0:
                print(len(data), len(groups))
    write(SOURCES, dict(product="swissSURFACE3D Raster", attribution="© swisstopo", tiles=data))
    print("available", sum("path" in x for x in data.values()), len(groups))


if __name__ == "__main__":
    acquire()
