"""Reserve additional, previously uncropped buildings directly from archived 10 cm Swiss aerial tiles."""

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window
from shapely import union_all
from shapely.affinity import affine_transform
from shapely.geometry import Polygon

from . import natural_crest_roofs as roofs
from . import terrace_samples as source
from .notched_surface_corpus import store_image

OUT, WORK, old = roofs.OUT, roofs.WORK, roofs.old
TILES = ("2592-1204", "2618-1205", "2622-1197", "2697-1245", "2682-1224", "2745-1254")


FINAL_TILES = ("2618-1170", "2664-1259", "2709-1268", "2576-1183", "2667-1257", "2689-1283")


def photos(group="confirmation"):
    return old.read(OUT / group / "photos.json")


def enroll(group="confirmation"):
    tiles = FINAL_TILES if group == "junction-confirmation" else TILES
    dest = OUT / group / "photos.json"
    if dest.exists():
        return photos(group)
    blocked = set()
    reserved = old.read(OUT / "enrollment.json")
    fit_cells = {r["cell"] for k in ("train", "dev") for r in reserved[k]}
    if fit_cells & set(tiles):
        raise ValueError("Reused fitting or development geography")
    for p in roofs.cases.corpus.SURVEY.glob("*.jsonl"):
        blocked.update(r["id"] for r in old.corpus.records(p))
    for r in old.corpus.records(roofs.bound("drawings.jsonl")):
        blocked.add(r["id"])
    for directory, dirs, files in os.walk(".run"):
        if directory.startswith(str(WORK)):
            dirs[:] = []
            continue
        for name in files:
            if name.startswith("ID_"):
                blocked.add(name[:39])
    chips = {r["chip"] for rows in reserved.values() for r in rows}
    if group == "junction-confirmation":
        blocked.update(r["id"] for r in photos())
        chips.update(r["image"]["sha256"] for r in photos())
    items = native_windows(
        tiles, blocked, chips, WORK / "originals", "native-crest-confirmation/", 20
    )
    if not items:
        raise ValueError("No unseen roofs")
    old.corpus.save(dest, items)
    print("Registered new native roof windows", len(items), flush=True)
    return items


def native_windows(tiles, blocked, chips, directory, salt, per_tile):
    """Read integer-pixel RGB windows while reserving unique buildings and source photos."""
    items = []
    for tile in tiles:
        spec = source.bank.source_sets()[tile]
        file = Path(spec["folder"]) / (tile + ".tif")
        source.bank.aerial.survey.verify(file, spec["primary"])
        m = source.survey(tile)
        n = 0
        with rasterio.open(file) as src:
            if src.res != (0.1, 0.1) or src.shape != (10000, 10000):
                raise ValueError("Unexpected original grid")
            g = src.res[0]
            for uid in sorted(
                set(m) - blocked,
                key=lambda s: hashlib.sha256((salt + s).encode()).hexdigest(),
            ):
                tri = np.asarray(m[uid])
                rim = union_all([Polygon(c[:, :2]) for c in tri])
                if rim.geom_type != "Polygon" or not rim.is_valid or not 45 < rim.area < 900:
                    continue
                xy = np.asarray(rim.exterior.coords)
                if xy.min() <= 6 or xy.max() >= 994 or max(np.ptp(xy, axis=0)) > 48:
                    continue
                lo = np.floor([xy[:, 0].min() / g - 50, (1000 - xy[:, 1].max()) / g - 50]).astype(
                    int
                )
                hi = np.ceil([xy[:, 0].max() / g + 50, (1000 - xy[:, 1].min()) / g + 50]).astype(
                    int
                )
                window = Window(*lo.tolist(), *(hi - lo).tolist())
                array = src.read((1, 2, 3), window=window)
                image = Image.fromarray(np.moveaxis(array, 0, 2))
                origin = np.array([-lo[0] - 0.5, 1000 / g - lo[1] - 0.5])
                aff = [1 / g, 0, 0, -1 / g]
                origin += source.bank.aerial.register_eaves(
                    image, affine_transform(rim, [*aff, *origin]), g
                )
                eave = affine_transform(rim.simplify(0.55, preserve_topology=True), [*aff, *origin])
                p = directory / (uid + ".png")
                p.parent.mkdir(exist_ok=True, parents=True)
                image.save(p)
                im = store_image(p, source.digest(p))
                if im["sha256"] in chips:
                    continue
                items.append(
                    dict(
                        id=uid,
                        source="Swiss roof survey",
                        spatialGroup=tile,
                        image=im,
                        eave=source.bank.outline(eave),
                        metresPerPixel=g,
                        pixelOrigin=origin.tolist(),
                        window=[
                            int(v)
                            for v in (window.col_off, window.row_off, window.width, window.height)
                        ],
                        sourceSha256=spec["primary"]["sha256"],
                        sourcePath=str(file),
                    )
                )
                chips.add(im["sha256"])
                blocked.add(uid)
                n += 1
                if n == per_tile:
                    break
    return items


def baseline(group="confirmation"):
    enrolled = enroll(group)
    rows = [r for r in enrolled if old.roofs.sources.viable(r)]
    old.corpus.save(
        OUT / group / "eligible.json",
        {
            "ids": [r["id"] for r in rows],
            "invalidOutline": [r["id"] for r in enrolled if not old.roofs.sources.viable(r)],
        },
    )
    jobs = [(roofs.ROLE, roofs.clean(r)) for r in rows]
    old.roofs.source.vectors.make_maps(jobs)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(old.fit.prepared, jobs, chunksize=2))
    with ProcessPoolExecutor(6) as pool:
        values = list(pool.map(roofs.baseline, [r for _, r in jobs], chunksize=2))
    old.corpus.jsonl(WORK / (group + "-baseline.jsonl"), values)
    print("Native confirmations ready", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group",
        nargs="?",
        default="confirmation",
        choices=("confirmation", "junction-confirmation"),
    )
    baseline(parser.parse_args().group)
