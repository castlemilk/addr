"""Freeze disjoint Swiss photo cohorts. Survey heights belong only to the target files."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import check_eave_strips as previous
from .backtest_shadow_eaves import stream, verify
from .predict_shadow_eaves import digest, read, write

WORK = Path(".run/eave-junctions")
OUT = previous.OUT.parent / "eave-junctions"


def inherited(part):
    for folder, suffix in [(previous.gate.OUT / "development", ""), (previous.OUT, "-extra")]:
        yield from stream(folder / (part + suffix + ".jsonl.gz"))


def frozen():
    groups, archive, _ = previous.inputs()
    rows = archive + [r for items in groups.values() for r in items]
    tags = {z["tile"]: "archive" for z in stream(previous.gate.PRIOR / "cases.jsonl.gz")}
    tags.update({r["tile"]: "archive" for cases in groups.values() for r in cases})
    for part in ("train", "validation"):
        for s in inherited(part):
            rows.append(s["input"])
            tags[s["input"]["tile"]] = part
    return groups, tags, {r["id"] for r in rows}, {r["image"]["sha256"] for r in rows}


SOURCE_HASH = "3c0137bda40309cdc0018fbb9543a14a3449777b3b2004a4e6578eda33860f5b"


REPLICATION_HASH = "db05d4541cd9a9c162e2b26edc95f8de9cf7dc5565f67f01b8d3e0574adf58c2"


def checked_inputs(*, include_replication=True):
    """Identify each crop by tile, building and photo. Do not read test targets here."""
    verify(OUT / "sources.json", SOURCE_HASH)
    manifest = read(OUT / "sources.json")
    verify(previous.OUT / "lock.json", previous.LOCK)
    for filename, sha in read(previous.OUT / "lock.json")["inputs"].items():
        verify(previous.OUT / filename, sha)
    groups, tiles, ids, hashes = frozen()
    if include_replication:
        verify(OUT / "replication.json", REPLICATION_HASH)
        manifest["replication"] = read(OUT / "replication.json")
    for part in manifest:
        subset = manifest[part]
        for kind in ("inputs", "labels"):
            verify(OUT / (part + "-" + kind + ".jsonl.gz"), subset[kind])
        allowed = {s["tile"] for s in subset["sources"]}
        for tile in allowed:
            if tiles.setdefault(tile, part) != part:
                raise ValueError("Overlapping source tile " + tile)
        items = list(stream(OUT / (part + "-inputs.jsonl.gz")))
        if len(items) != subset["count"]:
            raise ValueError("Incomplete cohort")
        for r in items:
            uid, sha = r["id"], r["image"]["sha256"]
            if r["tile"] not in allowed or uid in ids or sha in hashes:
                raise ValueError("Overlapping roof " + uid)
            ids.add(uid)
            hashes.add(sha)
        if part in ("fresh", "replication"):
            groups[part] = items
    return groups


def development_jobs():
    from . import terrace_samples as terraces

    bank = terraces.bank.source_sets()
    for part, tiles in [("train", terraces.TRAIN), ("validation", terraces.CALIBRATE)]:
        for tile in tiles:
            s = bank[tile]
            yield (part, tile, Path(s["folder"]), s["primary"], s["survey"], None)


def jobs(replication):
    if not replication:
        yield from development_jobs()
    regions = [
        ("train", "missing-valleys-v37", ("detector", "scorer-west", "scorer")),
        ("validation", "full-valley-lines-v35", ("east",)),
        ("fresh", "full-valley-lines-v35", ("west",)),
        ("fresh", "aerial-valleys-v49", ("southwest",)),
    ]
    if replication:
        regions = [
            ("replication", "aerial-valleys-v49", ("confirmation", "northwest")),
            ("replication", "valley-edge-junction-v36", ("southeast",)),
        ]
    for part, root, areas in regions:
        for area in areas:
            docs = OUT.parent / root
            folder = Path(".run") / root / area
            if root == "aerial-valleys-v49":
                spec = read(docs / area / "source.json")
                folder /= "unseen"
            else:
                spec = read(docs / (area + "-source.json"))
            for tile, src in sorted(spec["tiles"].items()):
                if replication and tile == "2592-1204":  # Present in the archive.
                    continue
                yield (part, tile, folder, src, spec["buildings"], "Bern region")
    towns = ["LaChauxDeFonds", "Bellinzona", "Sarnen"]
    base = Path(".run/first-valley-junction/confirmation")
    if replication:
        towns.append("Lugano")
        base = Path(".run/plane-intersections/fresh")
    for name in towns:
        folder = base / name
        spec = read(folder / "source.json")
        tile = spec["tile"]
        mesh = spec["buildings"]
        if replication:
            mesh = dict(mesh, triangulatedSubsetOnly=spec["triangulatedSubsetOnly"])
            verify(folder / "bern.citygml.zip", mesh["sha256"])
        yield (
            "replication" if replication else "fresh",
            tile,
            folder,
            spec["tiles"][tile],
            mesh,
            name,
        )


def crop(job, *, workspace=WORK):
    import cv2
    import numpy as np
    import rasterio
    from PIL import Image
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    from shapely import union_all
    from shapely.affinity import affine_transform
    from shapely.geometry import Polygon

    from .annotate_shadow_eaves import annotate
    from .train_valleys import register_eaves

    cv2.setNumThreads(1)
    (part, tile, src, photo, mesh, region), skip = job
    seal = read(src / "survey-partitions.json")
    raw = src / (tile + ".roofs.json")
    path = src / (tile + ".tif")
    verify(raw, seal["partitions"][tile])
    verify(path, photo["sha256"])
    subset = "-triangulated-buildings-only" if mesh.get("triangulatedSubsetOnly") else ""
    if mesh["sha256"] + subset != seal["source"]:
        raise ValueError("Wrong survey " + tile)
    meta = dict(
        tile=tile,
        folder=str(src),
        orthophoto=photo,
        survey=mesh,
        partition=seal["partitions"][tile],
    )
    dest = workspace / part / tile
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "completed.json").exists() and read(dest / "completed.json") == meta:
        return meta
    g = 0.125
    rows = []
    answers = {}
    with rasterio.open(path) as source:
        x, y = (int(v) * 1000 for v in tile.split("-"))
        if (
            source.crs.to_epsg() != 2056
            or tuple(source.bounds) != (x, y, x + 1000, y + 1000)
            or source.res != (0.1, 0.1)
        ):
            raise ValueError("Wrong georeference " + tile)
        for uid, tri in read(raw):
            if uid in skip or len(tri) > 240:
                continue
            rim = union_all([Polygon(np.asarray(t)[:, :2]) for t in tri])
            if rim.geom_type != "Polygon" or not rim.is_valid or not 45 < rim.area < 900:
                continue
            left, b, r, t = rim.bounds
            if min(left, b) <= 6 or max(r, t) >= 994 or max(r - left, t - b) > 54:
                continue
            lo = np.floor((np.array([left, 1000 - t]) - 5) / g)
            hi = np.ceil((np.array([r, 1000 - b]) + 5) / g)
            w, h = (hi - lo).astype(int)
            window = Window(*(lo * g * 10), w * g * 10, h * g * 10)
            rgb = source.read(
                (1, 2, 3), window=window, out_shape=(3, h, w), resampling=Resampling.average
            )
            im = Image.fromarray(np.moveaxis(rgb, 0, 2))
            origin = np.array([-lo[0] - 0.5, 1000 / g - lo[1] - 0.5])
            scale = [1 / g, 0, 0, -1 / g]
            origin += register_eaves(im, affine_transform(rim, [*scale, *origin]), g)
            outline = affine_transform(rim.simplify(0.55), [*scale, *origin])
            file = dest / (uid + ".png")
            im.save(file)
            rows.append(
                dict(
                    id=uid,
                    tile=tile,
                    region=region,
                    metresPerPixel=g,
                    image=dict(path=str(file), sha256=digest(file)),
                    eave=previous.engine.polygon(outline),
                )
            )
            answers[uid] = dict(mesh=tri, pixelOrigin=origin.tolist())
    write(dest / "inputs.json", rows)
    write(dest / "answers.json", answers)
    labels = [
        annotate(r, part if part in ("train", "validation") else "evaluation-only") for r in rows
    ]
    write(dest / "labels.json", labels)
    write(dest / "completed.json", meta)
    print(part, tile, len(rows), flush=True)
    return meta


def build(replication=False):
    from .annotate_shadow_eaves import save_frozen

    _, used, ids, hashes = frozen()
    if replication:
        checked_inputs(include_replication=False)
        for part, info in read(OUT / "sources.json").items():
            for s in info["sources"]:
                used[s["tile"]] = part
            for r in stream(OUT / (part + "-inputs.jsonl.gz")):
                ids.add(r["id"])
                hashes.add(r["image"]["sha256"])
    roster = list(jobs(replication))
    if len(set(j[1] for j in roster)) != len(roster):
        raise ValueError("Duplicate source tile")
    for part, tile, *_ in roster:
        if used.get(tile, part) != part:
            raise ValueError("Shared tile " + tile)
    OUT.mkdir(exist_ok=True, parents=True)
    manifest = {}
    with ProcessPoolExecutor(4) as pool:
        for part in ("replication",) if replication else ("train", "validation", "fresh"):
            entries = [q for q in roster if q[0] == part]
            sources = list(pool.map(crop, [(q, ids) for q in entries]))
            data = {"inputs": [], "labels": []}
            for s in sources:
                dest = WORK / part / s["tile"]
                for r, z in zip(
                    read(dest / "inputs.json"), read(dest / "labels.json"), strict=True
                ):
                    if part in ("train", "validation") and z["policy"] == "review":
                        continue
                    uid, sha = r["id"], r["image"]["sha256"]
                    if uid in ids or sha in hashes or uid != z["id"] or sha != z["photo"]:
                        raise ValueError("Duplicate or mismatched roof " + uid)
                    ids.add(uid)
                    hashes.add(sha)
                    data["inputs"].append(r)
                    data["labels"].append(z)
            result = dict(sources=sources, count=len(data["inputs"]))
            for suffix, items in data.items():
                file = OUT / (part + "-" + suffix + ".jsonl.gz")
                raw = "".join(
                    json.dumps(o, separators=(",", ":"), allow_nan=False) + "\n" for o in items
                ).encode()
                save_frozen(file, gzip.compress(raw, mtime=0))
                result[suffix] = digest(file)
            manifest[part] = result
            print(part, result["count"], "additional roofs", flush=True)
    if replication:
        save_frozen(
            OUT / "replication.json",
            (json.dumps(manifest["replication"], indent=2) + "\n").encode(),
        )
    else:
        save_frozen(OUT / "sources.json", (json.dumps(manifest, indent=2) + "\n").encode())


if __name__ == "__main__":
    build()
    build(replication=True)
