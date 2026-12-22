"""Disjoint photo and survey cohorts for a second decision on proposed eaves."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from . import eave_junction_samples as earlier
from .backtest_shadow_eaves import stream, verify
from .predict_shadow_eaves import digest, read

WORK = Path(".run/eave-choice")
OUT = earlier.OUT.parent / "eave-choice"
TILES = {
    "train": (
        "missing-valleys-v37/fresh",
        "roof-plane-network-v38",
        "roof-fold-refinement-v46/east",
        "roof-wing-channels-v48/wing-west",
        "roof-junction-completion-v45",
        "roof-shapes-v47/shape-south",
        "gable-valley-length-v43-1",
    ),
    "validation": (
        "roof-wing-channels-v48/wing-east",
        "roof-fold-refinement-v46/north",
        "roof-shapes-v47/valley-check",
    ),
    "fresh": (
        "valley-edge-junction-v36/northeast",
        "full-valley-lines-v35.1/north",
        "roof-shapes-v47/shape-east",
        "roof-wing-channels-v48/confirmation",
    ),
}
SEAL = "c93e6294c49c0866ea2dd1b6a14db673bce78dfbf2b11735e2b15a8f983425fd"


CITY_SEAL = "bd7f031399d5be1625c7ab3a058ecfc7e2a0230ce988657a90d120065fe0b21a"


def sources(part):
    if part == "cities":
        for tile, r in read(OUT.parent / "valley-endpoint-choice/test-sources.json").items():
            city = r["split"].split("-")[-1].title()
            root = Path(".run/valley-endpoint-choice/sources") / r["split"]
            yield part, tile, root, r["primary"], r["survey"], city
        for folder, meta in (("thun", "thun"), ("confirm-source", "confirmation")):
            d = read(OUT.parent / "stepped-eave-review" / (meta + "-sources.json"))
            for tile, photo in d["tiles"].items():
                yield (
                    part,
                    tile,
                    Path(".run/rear-returns-v2") / folder,
                    photo,
                    d["buildings"],
                    "Thun",
                )
        return
    for area in TILES[part]:
        folder = Path(".run") / area / "unseen"
        spec = OUT.parent / area / "source.json"
        if area.endswith(("/fresh", "/northeast", "/north")) and not spec.exists():
            root, sub = area.split("/")
            spec = OUT.parent / root / (sub + "-source.json")
            folder = Path(".run") / area
            if root == "full-valley-lines-v35.1":
                folder = folder.parent
        data = read(spec)
        for tile, photo in sorted(data["tiles"].items()):
            yield part, tile, folder, photo, data["buildings"], "Bern region"


def reserved():
    earlier.checked_inputs()
    _, used, ids, hashes = earlier.frozen()
    for part in ("train", "validation", "fresh", "replication"):
        for r in stream(earlier.OUT / (part + "-inputs.jsonl.gz")):
            used[r["tile"]] = part
            ids.add(r["id"])
            hashes.add(r["image"]["sha256"])
    return set(used), ids, hashes


def validate(rows, allowed, ids, hashes):
    for r in rows:
        uid, photo = r["id"], r["image"]["sha256"]
        if uid in ids or photo in hashes or r["tile"] not in allowed:
            raise ValueError("Overlapping split " + uid)
        ids.add(uid)
        hashes.add(photo)


def load(*, cities=True):
    verify(OUT / "sources.json", SEAL)
    manifest = read(OUT / "sources.json")
    tiles, ids, hashes = reserved()
    groups = {}
    if cities:
        verify(OUT / "cities.json", CITY_SEAL)
        manifest["cities"] = read(OUT / "cities.json")
    for part in manifest:
        spec = manifest[part]
        for kind in ("inputs", "labels"):
            verify(OUT / (part + "-" + kind + ".jsonl.gz"), spec[kind])
        allowed = {s["tile"] for s in spec["sources"]}
        if allowed & tiles or len(allowed) != len(spec["sources"]):
            raise ValueError("Overlapping tile")
        tiles.update(allowed)
        rows = list(stream(OUT / (part + "-inputs.jsonl.gz")))
        if len(rows) != spec["count"]:
            raise ValueError("Incomplete " + part)
        validate(rows, allowed, ids, hashes)
        groups[part] = rows
    return groups


def build(*, cities=False):
    from .annotate_shadow_eaves import save_frozen

    tiles, ids, hashes = reserved()
    if cities:
        for rows in load(cities=False).values():
            for r in rows:
                tiles.add(r["tile"])
                ids.add(r["id"])
                hashes.add(r["image"]["sha256"])
    parts = ("cities",) if cities else TILES
    roster = [job for part in parts for job in sources(part) if job[1] not in tiles]
    for _, tile, folder, *_ in roster:
        if tile in tiles or not (folder / (tile + ".tif")).exists():
            raise ValueError(("Check source", tile, folder))
        tiles.add(tile)
    manifest = {}
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(4) as pool:
        for part in parts:
            jobs = [(job, ids) for job in roster if job[0] == part]
            meta = list(pool.map(partial(earlier.crop, workspace=WORK), jobs))
            inputs, labels = [], []
            for source in meta:
                p = WORK / part / source["tile"]
                for r, z in zip(read(p / "inputs.json"), read(p / "labels.json"), strict=True):
                    if part in ("train", "validation") and z["policy"] == "review":
                        continue
                    if z["id"] != r["id"] or z["photo"] != r["image"]["sha256"]:
                        raise ValueError("Wrong link")
                    inputs.append(r)
                    labels.append(z)
            validate(inputs, {s["tile"] for s in meta}, ids, hashes)
            group = manifest[part] = dict(sources=meta, count=len(inputs))
            for key, rows in (("inputs", inputs), ("labels", labels)):
                path = OUT / (part + "-" + key + ".jsonl.gz")
                raw = "".join(
                    json.dumps(x, separators=(",", ":"), allow_nan=False) + "\n" for x in rows
                )
                save_frozen(path, gzip.compress(raw.encode(), mtime=0))
                group[key] = digest(path)
            print(part, len(inputs), flush=True)
    file, source = ("cities.json", manifest["cities"]) if cities else ("sources.json", manifest)
    save_frozen(OUT / file, (json.dumps(source, indent=2) + "\n").encode())


if __name__ == "__main__":
    build()
    build(cities=True)
