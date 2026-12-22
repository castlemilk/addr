"""Optional measured-height comparison. Register by archived crop and verify RGB hash."""

import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely import from_wkt

from .. import roof_section_relief as heights
from .contact_heights import obtain
from .student_roof_data import DEST, WORK, G, digest, prev, read, write

ROOT = WORK / "sealed"


def cloud(t, site, items, source, *, with_edges=False):
    mesh = dict(read(ROOT / site / (t + ".roofs.json")))
    sha = {r["uid"]: r["sha"] for r in read(ROOT / (t + "-inputs.json"))["items"]}
    with rasterio.open(source["path"]) as grid:
        h = grid.read(1, masked=True).astype("f4").filled(np.nan)
    loc = {}
    with rasterio.open(ROOT / site / (t + ".tif")) as src:
        for r in items:
            uid = r["uid"]
            if uid not in loc:
                base = prev.large.surface(mesh[uid], np.zeros(2), G)[0][2].simplify(0.96)
                lo = np.floor(np.array(base.bounds[:2]) + [0, 8000] - 120)
                w, b = (np.ceil(np.array(base.bounds[2:]) + [0, 8000] + 120) - lo).astype(int)
                view = src.read(
                    (1, 2, 3),
                    window=Window(*(lo * 1.25), w * 1.25, b * 1.25),
                    out_shape=(3, b, w),
                    resampling=Resampling.average,
                )
                if hashlib.sha256(np.moveaxis(view, 0, 2).tobytes()).hexdigest() != sha[uid]:
                    raise ValueError("Mismatched photo window")
                loc[uid] = lo * G
            v = heights.relief(h, from_wkt(r["p"]), r["ring"], G, loc[uid])
            if v is not None:
                if with_edges:
                    from ..roof_eave_profiles import profiles

                    yield r["position"], v, profiles(h, r["ring"], G, loc[uid])
                else:
                    yield r["position"], v


def acquire():
    sites = {r["tile"]: r["site"] for r in read(DEST / "sources.json")["tiles"] if "photo" in r}
    f = DEST / "surfaces.json"
    if not f.exists():
        with ThreadPoolExecutor(4) as pool:
            data = {r["tile"]: r for r in pool.map(obtain, sites)}
        write(f, dict(product="swissSURFACE3D Raster", attribution="© swisstopo", tiles=data))
    items = defaultdict(list)
    for r in read(WORK / "new-photo.json")["rows"]:
        if "position" in r:
            items[r["tile"]].append(r)
    grid = np.full((sum(map(len, items.values())), 52), np.nan, dtype="f4")
    for t, source in read(f)["tiles"].items():
        if "path" not in source:
            continue
        if digest(Path(source["path"])) != source["sha256"]:
            raise ValueError("Changed grid")
        for i, v in cloud(t, sites[t], items[t], source):
            grid[i] = v
        print(t, int(np.isfinite(grid).all(1).sum()), flush=True)
    out = WORK / "new-relief.npy"
    np.save(out, grid)
    write(
        out.with_suffix(".json"),
        dict(
            positions=digest(WORK / "new-photo.json"),
            source=digest(f),
            data=digest(out),
            code=digest(Path(heights.__file__)),
        ),
    )


def measured(g):
    if g == "local":
        return None
    if g != "new":
        from .measure_section_relief import relief_bank

        return relief_bank(g)
    f = WORK / "new-relief.npy"
    m = read(f.with_suffix(".json"))
    if (
        m["source"] != digest(DEST / "surfaces.json")
        or m["positions"] != digest(WORK / "new-photo.json")
        or m["data"] != digest(f)
        or m["code"] != digest(Path(heights.__file__))
    ):
        raise ValueError("Mismatched surface")
    return np.load(f)


if __name__ == "__main__":
    acquire()
