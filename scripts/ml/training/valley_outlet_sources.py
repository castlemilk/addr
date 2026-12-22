"""Expand the labelled development set using additional buildings in the archived tiles."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely import union_all
from shapely.geometry import Polygon

from . import valley_selection_sources as tiles
from .train_valley_forks import rosters as original
from .validate_valley_geographies import digest, read, write

WORK = Path(".run/valley-outlets")
OUT = Path("docs/mooroolbark-residential/valley-outlets")


def mine(job):
    parent, excluded = job
    region = parent.parent.name
    key = parent.name[:9]
    section = tiles.REGIONS[region]
    spec = dict(tile=key, region=region, split=section)
    yes, controls = [], []
    for uid, raw in read(parent):
        if uid in excluded or len(raw) > 140 or len(raw) < 3:
            continue
        tri = np.asarray(raw)
        xy = tri[:, :, :2].reshape(-1, 2)
        if xy.min() < 7 or xy.max() > 993 or np.ptp(xy, axis=0).max() > 68:
            continue
        shape = union_all([Polygon(t[:, :2]) for t in tri])
        if shape.geom_type != "Polygon" or not shape.is_valid or not 48 < shape.area < 1800:
            continue
        if tiles.surveyed_valleys(tri):
            yes.append(uid)
        else:
            controls.append(uid)
    # Include plain and stepped controls from the same capture.
    selected = sorted(yes) + sorted(controls)[: max(20, len(yes) // 2)]
    metadata = tiles.acquire(dict(**spec, ids=selected), output=WORK / "extended")
    path = WORK / "extended" / section / key / "rows.json"
    return dict(
        **spec,
        withValleys=len(yes),
        controls=len(selected) - len(yes),
        source=metadata["aerialSha"],
        mesh=metadata["meshSha"],
        rows=digest(path),
    )


def prepare():
    excluded = {
        r["id"]
        for key in ("train", "calibration", "test", "regression", "human-evaluation")
        for r in tiles.rows(key)
    }
    groups = original()
    excluded.update(r["id"] for rows in groups.values() for r in rows)
    excluded.update(
        r["id"]
        for p in (tiles.PRIOR / "survey/roster.json", tiles.data.WORK / "confirmation/roster.json")
        for r in read(p)
    )
    jobs = []
    for file in sorted(tiles.WORK.glob("*/*/source.json")):
        tile = file.parent.name
        (mesh,) = list((tiles.data.WORK / "bay-calibration").glob("*/" + tile + ".roofs.json"))
        if tiles.REGIONS[mesh.parent.name] != file.parent.parent.name:
            raise ValueError("Inconsistent development tile")
        jobs.append((mesh, excluded))
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        runs = list(pool.map(mine, jobs))
    write(OUT / "extended-sources.json", runs)
    print(Counter(v["split"] for v in runs))


def rosters():
    groups = original()
    photos = {r["image"]["sha256"] for rr in groups.values() for r in rr}
    ids = {r["id"] for rr in groups.values() for r in rr}
    reserved = tiles.read(tiles.PRIOR / "survey/roster.json") + tiles.read(
        tiles.data.WORK / "confirmation/roster.json"
    )
    ids.update(r["id"] for r in reserved)
    photos.update(r["image"]["sha256"] for r in reserved)
    for spec in read(OUT / "extended-sources.json"):
        key = spec["split"]
        file = WORK / "extended" / key / spec["tile"] / "rows.json"
        if digest(file) != spec["rows"] or spec["tile"] not in {
            r["spatialGroup"] for r in groups[key]
        }:
            raise ValueError("Invalid tile assignment")
        for row in read(file):
            uid, sha = row["id"], row["image"]["sha256"]
            if uid in ids or sha in photos or row["spatialGroup"] != spec["tile"]:
                raise ValueError("Training image repeated or assigned to a reserved tile")
            ids.add(uid)
            photos.add(sha)
            groups[key].append(row)
    return groups


if __name__ == "__main__":
    prepare()
