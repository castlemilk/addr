"""Additional test only. Wider real aerials, registered against the initial level alone."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely import union_all
from shapely.affinity import translate

from .annotate_shadow_eaves import classify
from .collect_lower_sections import GROUPS, WORK, digest, read, roof, roster, segments, write
from .lower_section_neighbours import mapped
from .shadow_eave_reference import surface
from .train_valleys import register_eaves

DIR = WORK / "wide"
TILES = (
    ".run/roof-junction-graph-v50/unseen",
    ".run/aerial-valleys-v49/confirmation/unseen",
    ".run/aerial-valleys-v49/southwest/unseen",
    ".run/aerial-valleys-v49/northwest/unseen",
    ".run/roof-junction-graph-v50-1/unseen",
    ".run/full-valley-lines-v35/west",
    ".run/valley-endpoint-drawing-v34/east",
    ".run/valley-edge-junction-v36/confirmation",
    ".run/continuous-gable-valleys-v44/confirmation/unseen",
)


def tile_batch(job, *, output=DIR, allowed=None):
    path, seen = job
    g = 0.125
    tile = path.name[:9]
    cv2.setNumThreads(1)
    inputs = []
    ys = []
    features = []
    projections = {}
    photo = path.with_name(tile + ".tif")
    with rasterio.open(photo) as raster:
        if (
            raster.crs.to_epsg() != 2056
            or raster.res != (0.1, 0.1)
            or (raster.bounds.left, raster.bounds.bottom)
            != tuple(int(s) * 1000 for s in tile.split("-"))
        ):
            raise ValueError("Wrong map")
        for uid, raw in read(path):
            if uid in seen or (allowed is not None and uid not in allowed) or len(raw) > 240:
                continue
            levels = surface(raw, np.zeros(2), g)
            policy, full = classify(levels, g)
            if (
                policy not in ("intact", "separate")
                or full.geom_type != "Polygon"
                or full.interiors
                or not full.is_valid
                or not 45 < full.area * g * g < 900
            ):
                continue
            p = levels[0][2].simplify(0.12 / g)
            if p.area * g * g < 30:
                continue
            lo = np.floor(np.array(p.bounds[:2]) + [0, 1000 / g] - 15 / g)
            hi = np.ceil(np.array(p.bounds[2:]) + [0, 1000 / g] + 15 / g)
            if min(lo) < 0 or max(hi) > 1000 / g or max(hi - lo) * g > 84:
                continue
            w, h = (hi - lo).astype(int)
            crop = Window(*(lo * g * 10), w * g * 10, h * g * 10)
            rgb = np.moveaxis(
                raster.read(
                    (1, 2, 3), window=crop, out_shape=(3, h, w), resampling=Resampling.average
                ),
                0,
                2,
            ).copy()
            start = np.array([0, 1000 / g]) - lo - 0.5
            origin = start + register_eaves(Image.fromarray(rgb), translate(p, *start), g)
            projections[uid] = (origin, np.array([w, h]), g)
            p = translate(p, *origin)
            rest = union_all([q[2] for q in levels[1:]]).difference(levels[0][2])
            ref = p.union(translate(rest, *origin)) if not rest.is_empty else p
            if not ref.is_valid or ref.geom_type != "Polygon" or ref.interiors:
                del projections[uid]
                continue
            jobs = [("intact", ref)]
            if (ref.area - p.area) * g * g >= 18:
                jobs.append(("level", p))
            lines = segments(rgb, g)
            for kind, shape in jobs:
                choices = roof.offers(shape, rgb, g, lines)
                if choices:
                    features.append(roof.features(rgb, g, choices, lines))
                inputs.append(
                    dict(
                        uid=uid,
                        tile=tile,
                        p=shape.wkt,
                        sha=hashlib.sha256(rgb.tobytes()).hexdigest(),
                        q=[q.tolist() for k, q, z in choices],
                        edges=[k for k, q, z in choices],
                    )
                )
                ys.append(dict(uid=uid, reference=ref.wkt, kind=kind))
    neighbours, stamp = mapped(path, projections)
    if not inputs:
        return None
    np.save(output / (tile + ".npy"), np.vstack(features))
    write(
        output / (tile + "-inputs.json"),
        dict(items=inputs, neighbours=neighbours, source=stamp, photo=digest(photo)),
    )
    write(output / (tile + "-labels.json"), ys)
    return (
        tile,
        [digest(output / (tile + s)) for s in (".npy", "-inputs.json", "-labels.json")],
        len(inputs),
        len(projections),
    )


def prepare():
    DIR.mkdir(parents=True, exist_ok=True)
    tiles = set()
    uids = set()
    for group in GROUPS:
        for _, item in roster(group):
            tiles.add(item["input"]["tile"])
            uids.add(item["input"]["id"])
    for row in read(WORK / "additional.json")["data"]:
        tiles.add(row["tile"])
        uids.add(row["uid"])
    paths = [p for place in TILES for p in sorted(Path(place).glob("*.roofs.json"))]
    if (
        len(paths) != len(TILES) * 9
        or len({p.name[:9] for p in paths}) != len(paths)
        or {p.name[:9] for p in paths} & tiles
    ):
        raise ValueError("Wide test must use separate tiles")
    with ProcessPoolExecutor(3) as pool:
        stats = [s for s in pool.map(tile_batch, [(p, uids) for p in paths]) if s]
    for tile, _, _, _ in stats:
        ids = {x["uid"] for x in read(DIR / (tile + "-inputs.json"))["items"]}
        if uids & ids:
            raise ValueError("Repeated building")
        uids.update(ids)
    write(
        DIR / "manifest.json",
        dict(tiles=stats, code=digest(Path(__file__)), features=digest(Path(roof.__file__))),
    )
    print(sum(s[3] for s in stats), "complete", sum(s[2] - s[3] for s in stats), "lower")


if __name__ == "__main__":
    prepare()
