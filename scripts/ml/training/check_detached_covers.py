"""Audit review questions using existing small mapped polygons on the first Swiss check."""

import hashlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window
from shapely import Polygon, STRtree, from_wkt, union_all
from shapely.affinity import translate

from .. import roof_cover_layers as model
from .check_cover_layers import CACHE, OUT, check, read, write
from .collect_cover_options import NAME, bundle, frames, photo
from .freeze_join_review import CHIPS


def small_gardens(draws, network):
    """Inspect the size range left out of the house benchmark, with original 10 cm pixels."""
    with np.load(CACHE / (NAME + "-chips.npz")) as chips:
        if chips["uid"].tolist() != draws["uid"]:
            raise ValueError("Wrong candidate list")
        small = set(chips["uid"][chips["x"][:, 2] < 36])
    folder = CACHE / "garden"
    folder.mkdir(exist_ok=True)
    records = []
    for tile, src in photo.meshes(NAME).items():
        geometry = {}
        for uid, triangles in read(src / (tile + ".roofs.json")):
            # Use the roof surface projection, retaining real concavities and separate levels.
            faces = [
                Polygon(f) for f in np.asarray(triangles)[:, :, :2] * [10, -10] + [-0.5, 9999.5]
            ]
            footprint = union_all([q for q in faces if q.area > 1e-5 and q.is_valid])
            if not footprint.is_empty:
                geometry[uid] = footprint
        all_ids = list(geometry)
        tree = STRtree(list(geometry.values()))
        with rasterio.open(src / (tile + ".tif")) as raster:
            if (
                raster.res != (0.1, 0.1)
                or raster.crs.to_epsg() != 2056
                or raster.shape != (10000, 10000)
            ):
                raise ValueError(tile)
            for uid in sorted(set(geometry) & small):
                p = geometry[uid]
                info = dict(uid=uid, tile=tile, status="Uncertain shape")
                records.append(info)
                if p.geom_type != "Polygon" or p.interiors:
                    continue
                # Avoid claiming separation where the tile ends inside the clearance.
                lo, hi = np.asarray(p.bounds).reshape(2, 2)
                if min(*lo, *(9999 - hi)) < 35:
                    info.update(status="Near tile edge")
                    continue
                others = [
                    geometry[all_ids[i]]
                    for i in tree.query(p, predicate="dwithin", distance=250)
                    if all_ids[i] != uid
                ]
                if not others:
                    info.update(status="No neighbour within 25 m")
                    continue
                adjacent = min(others, key=p.distance)
                gap = p.distance(adjacent) * 0.1
                if gap <= 1.25:
                    info.update(status="Nearby or touching", gap=gap)
                    continue
                x, y = np.clip(np.round((hi + lo) / 2 - 120), 0, 9760).astype(int)
                rgb = (
                    raster.read((1, 2, 3), window=Window(x, y, 240, 240)).transpose(1, 2, 0).copy()
                )
                patch = translate(p, -x, -y)
                hint = model.detached_hint(translate(adjacent, -x, -y), patch, rgb, 0.1, network)
                info.update(gap=gap)
                if not hint:
                    continue
                assert (
                    hint["relation"] == "separate"
                    and not hint["confirmed"]
                    and "outline" not in hint
                )
                if not cv2.imwrite(str(folder / (uid + ".png")), rgb[:, :, ::-1]):
                    raise OSError(uid)
                info.update(
                    status=hint["question"],
                    hint=hint,
                    sha=hashlib.sha256(rgb.tobytes()).hexdigest(),
                )
    assert len(records) == len(small)
    return records


def inspect():
    check()
    draws = read(CACHE / "typed-draws.json")
    if photo.digest(CACHE / "typed-draws.json") != read(OUT.parent / "appearance.json")["locked"]:
        raise ValueError("Changed photo predictions")
    small = set(draws["uid"])
    rows = read(CACHE / (NAME + "-layers.json"))
    records = []
    network = bundle()[1]
    seen = set()
    it = iter(rows)
    for job, items, near in frames(NAME):
        for a in items:
            row = next(it)
            uid = a["uid"]
            assert row["uid"] == uid and row["tile"] == job[1]
            if row["kind"] != "intact" or uid not in small:
                continue
            if uid in seen:
                raise ValueError(uid)
            seen.add(uid)
            p = from_wkt(a["p"])
            others = near[uid]
            item = dict(uid=uid, tile=job[1], status="No nearby polygon")
            records.append(item)
            if not others:
                continue
            # Nearest mapped neighbour tests separation only. No parent or ownership label.
            adjacent = min(others, key=p.distance)
            gap = p.distance(adjacent) * 0.125
            rgb = cv2.imread(str(CHIPS / (uid + ".png")))[:, :, ::-1].copy()
            if hashlib.sha256(rgb.tobytes()).hexdigest() != a["sha"]:
                raise ValueError(uid)
            hint = model.detached_hint(adjacent, p, rgb, 0.125, network)
            item.update(
                gap=gap, status="Nearby or touching" if gap <= 1.25 else "Uncertain geometry"
            )
            if not hint:
                continue
            assert (
                gap > 1.25
                and hint["review"]
                and not hint["confirmed"]
                and hint["relation"] == "separate"
                and "outline" not in hint
            )
            item.update(status=hint["question"], hint=hint)
    assert next(it, None) is None
    garden = small_gardens(draws, network)
    if any(r["uid"] in seen for r in garden):
        raise ValueError("Overlapping groups")
    records.extend(garden)
    # The structural label is only an open-building proxy. It cannot confirm use.
    for r, t in zip(records, photo.target(NAME, [x["uid"] for x in records]), strict=True):
        r["cohort"] = "existing" if r["uid"] in seen else "small"
        r["structure"] = {-1: "unknown", 0: "single building", 1: "open building"}[t]
    stats = {
        k: dict(Counter(r["structure"] for r in records if r["status"] == k))
        for k in sorted({r["status"] for r in records})
    }
    write(
        OUT / "detached.json",
        dict(summary=stats, records=records, script=photo.digest(Path(__file__))),
    )
    print(len(records), stats)


if __name__ == "__main__":
    inspect()
