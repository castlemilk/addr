"""Mine surveyed junctions and full-width troughs on the established fitting tiles only."""

import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely import union_all
from shapely.affinity import affine_transform
from shapely.geometry import Polygon

from . import terrace_samples
from .heldout_valley_roofs import surveyed_valleys
from .train_intersecting_pitches import rows
from .train_valleys import register_eaves
from .validate_valley_geographies import WORK as PRIOR
from .validate_valley_geographies import digest, read, write

WORK = Path(".run/first-valley-junction")
OUT = Path("docs/mooroolbark-residential/first-valley-junction")


def key(uid):
    return hashlib.sha256(("first-fold-development-1/" + uid).encode()).digest()


def mine(task):
    split, tile, excluded = task
    cv2.setNumThreads(1)
    extra = {
        s["tile"]: s for f in (WORK / "bay-calibration").glob("*/selected.json") for s in [read(f)]
    }
    spec = extra.get(tile) or terrace_samples.bank.source_sets()[tile]
    file = Path(spec["folder"]) / (tile + ".tif")
    if digest(file) != spec["primary"]["sha256"]:
        raise ValueError("Changed source aerial")
    selected = defaultdict(list)
    counts = Counter()
    if tile in extra:
        mesh = Path(spec["folder"]) / (tile + ".roofs.json")
        seal = read(mesh.parent / "survey-partitions.json")
        if digest(mesh) != seal["partitions"][tile] or seal["source"] != spec["survey"]["sha256"]:
            raise ValueError("Changed calibration survey")
        records = read(mesh)
    else:
        records = terrace_samples.survey(tile).items()
    for uid, raw in sorted(records, key=lambda pair: key(pair[0])):
        if uid in excluded or len(raw) > 500:
            continue
        tri = np.asarray(raw)
        xy = tri[:, :, :2].reshape(-1, 2)
        if np.ptp(xy, axis=0).max() > 108 or xy.min() < 6 or xy.max() > 994:
            continue
        shape = union_all([Polygon(t[:, :2]) for t in tri])
        if shape.geom_type != "Polygon" or not shape.is_valid or not 45 < shape.area < 3900:
            continue
        vals = np.asarray(surveyed_valleys(tri)).reshape(-1, 2, 2)
        size = np.linalg.norm(vals[:, 1] - vals[:, 0], axis=1)
        if (size >= 8).sum() >= 2:
            group = "repeated or long"
        elif (size >= 6).any():
            group = "long"
        elif len(size):
            group = "short"
        else:
            group = "control"
        counts[group] += 1
        if (
            len(selected[group])
            < {"repeated or long": 45, "long": 24, "short": 18, "control": 24}[group]
        ):
            selected[group].append((uid, shape, vals, tri))
    folder = WORK / "additional" / split / tile
    folder.mkdir(parents=True, exist_ok=True)
    samples = []
    g = 0.125
    with rasterio.open(file) as source:
        for group, items in selected.items():
            for uid, shape, vals, tri in items:
                x, y, right, top = shape.bounds
                lo = np.floor((np.array([x, 1000 - top]) - 5) / g)
                hi = np.ceil((np.array([right, 1000 - y]) + 5) / g)
                w, h = (hi - lo).astype(int)
                region = Window(*(lo * g / 0.1), w * g / 0.1, h * g / 0.1)
                rgb = source.read(
                    (1, 2, 3), window=region, out_shape=(3, h, w), resampling=Resampling.average
                )
                im = Image.fromarray(np.moveaxis(rgb, 0, 2))
                origin = np.array([-lo[0] - 0.5, 1000 / g - lo[1] - 0.5])
                aff = [1 / g, 0, 0, -1 / g]
                origin += register_eaves(im, affine_transform(shape, [*aff, *origin]), g)
                roof = affine_transform(
                    shape.simplify(0.55, preserve_topology=True), [*aff, *origin]
                )
                path = folder / (uid + ".png")
                im.save(path)
                points = (vals * [1, -1] / g + origin).tolist()
                from .prepare_roof_crests import surveyed_crests

                crests = surveyed_crests(tri)
                extra_lines = [
                    dict(kind=kind, points=(np.asarray(p) * [1, -1] / g + origin).tolist())
                    for kind in ("ridge", "hip")
                    for p in crests[kind]
                ]
                samples.append(
                    dict(
                        id=uid,
                        spatialGroup=tile,
                        split=split,
                        sourceGroup=group,
                        metresPerPixel=g,
                        image=dict(path=str(path), sha256=digest(path)),
                        eave=dict(
                            ring=list(roof.exterior.coords),
                            holes=[list(h.coords) for h in roof.interiors],
                        ),
                        internalLines=[dict(kind="valley", points=v) for v in points] + extra_lines,
                    )
                )
    write(folder / "rows.json", samples)
    print(split, tile, len(samples), dict(counts), flush=True)


def prepare():
    groups = {
        s: rows(s) for s in ("train", "calibration", "test", "regression", "human-evaluation")
    }
    skip = {r["id"] for batch in groups.values() for r in batch}
    held = {r["tile"] for r in read(PRIOR / "survey/roster.json")}
    skip.update(r["id"] for r in read(PRIOR / "survey/roster.json"))
    jobs = [
        (s, t, skip)
        for s in ("train", "calibration")
        for t in sorted({r["spatialGroup"] for r in groups[s]})
    ]
    jobs.extend(
        (
            "train" if f.parent.name in ("2612-1267", "2696-1261") else "calibration",
            read(f)["tile"],
            skip,
        )
        for f in (WORK / "bay-calibration").glob("*/selected.json")
    )
    if any(t in held for _, t, _ in jobs):
        raise ValueError("Fresh survey region in development")
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(mine, jobs))


def population(split):
    data = rows(split)
    yes = [r for r in data if any(q["kind"] == "valley" for q in r["internalLines"])]
    no = [r for r in data if not any(q["kind"] == "valley" for q in r["internalLines"])]
    extras = [
        r for file in sorted((WORK / "additional" / split).glob("*/rows.json")) for r in read(file)
    ]
    return yes + sorted(no, key=lambda r: key(r["id"]))[: 350 if split == "train" else 280] + extras


if __name__ == "__main__":
    prepare()
