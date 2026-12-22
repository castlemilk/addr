"""A topology-specific holdout for rare four-valley crossings in the same Swiss survey."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from . import joint_pitch_sources as source
from . import swiss_valley_labels as survey
from .heldout_valley_roofs import surveyed_valleys
from .joint_pitch_sources import FRESH, WORK
from .validate_valley_geographies import digest, read, write

ROOT = WORK / "crossing"
ARCHIVE = ROOT / "index"


def scan(city):
    folder = ARCHIVE / city
    folder.mkdir(exist_ok=True, parents=True)
    original = FRESH / city
    info = read(original / "source.json")
    path = folder / "bern.citygml.zip"
    if not path.exists():
        path.symlink_to((original / path.name).resolve())
    x, y = map(int, info["tile"].split("-"))
    keys = [f"{i}-{j}" for i in range(x - 5, x + 6) for j in range(y - 5, y + 6)]
    manifest = folder / "manifest.json"
    write(manifest, {**info, "tiles": dict.fromkeys(keys)})
    if not all((folder / (key + ".roofs.json")).exists() for key in keys):
        with patch.object(survey, "MANIFEST", manifest):
            survey.partition(folder)
    selected = {}
    for key in keys:
        for uid, raw in read(folder / (key + ".roofs.json")):
            if not 8 <= len(raw) <= 240:
                continue
            v = np.asarray(surveyed_valleys(np.array(raw)))
            if len(v) < 4:
                continue
            shared = np.linalg.norm(v.reshape(-1, 1, 1, 2) - v, axis=3).min(axis=2) < 0.60
            if shared.sum(1).max() >= 4:
                selected.setdefault(key, []).append(uid)
    print(city, {k: len(v) for k, v in selected.items()}, flush=True)
    write(folder / "meetings.json", selected)


def keys():
    previous = {
        r["tile"]
        for root in (source.prior.WORK, source.prior.first.source.prior.FRESH, source.FRESH)
        for r in read(root / "roster.json")
    }
    previous.update(
        read(WORK.parent / "wider-valley-validation" / city / "source.json")["tile"]
        for city in source.TILES
    )
    return [
        (city, tile)
        for city in sorted(source.TILES)
        for tile in sorted(read(ARCHIVE / city / "meetings.json"))
        if tile not in previous
    ]


def download(job):
    from urllib.request import urlopen

    city, tile = job
    folder = ROOT / tile / city
    folder.mkdir(parents=True, exist_ok=True)
    spec = read(FRESH / city / "source.json")
    year = spec["buildings"]["edition"]
    name = f"swissimage-dop10_{year}_{tile}"
    leaf = name + "_0.1_2056.tif"
    url = (
        "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissimage-dop10/items/"
        + name
    )
    manifest = folder / "source.json"
    if not manifest.exists():
        with urlopen(url, timeout=24) as f:
            asset = json.load(f)["assets"][leaf]
        expected = "https://data.geo.admin.ch/ch.swisstopo.swissimage-dop10/" + name + "/" + leaf
        sha = asset["checksum:multihash"].lower()
        if not sha.startswith("1220") or asset["href"] != expected:
            raise ValueError("Unexpected asset")
        write(
            manifest,
            {
                **spec,
                "tile": tile,
                "tiles": {tile: dict(edition=year, url=expected, sha256=sha[4:])},
            },
        )
    for name in ["bern.citygml.zip", tile + ".roofs.json"]:
        file = folder / name
        if not file.exists():
            file.symlink_to((ARCHIVE / city / name).resolve())
    info = read(manifest)
    write(
        folder / "survey-partitions.json",
        dict(
            source=info["buildings"]["sha256"] + "-triangulated-buildings-only",
            partitions={tile: digest(folder / (tile + ".roofs.json"))},
        ),
    )
    with patch.object(survey, "MANIFEST", manifest):
        survey.sources(folder, fetch=True)
    print(city, tile, "verified", flush=True)


def fetch():

    jobs = keys()
    print("Selected", jobs, flush=True)
    with ProcessPoolExecutor(3, initializer=source.prev.initialise_runtime) as pool:
        tasks = [pool.submit(download, job) for job in jobs]
        for job, task in zip(jobs, tasks, strict=True):
            if task.exception():
                print(job, task.exception(), flush=True)
        for task in tasks:
            task.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["scan", "fetch"])
    step = parser.parse_args().step
    if step == "scan":
        with ProcessPoolExecutor(4, initializer=source.prev.initialise_runtime) as pool:
            list(pool.map(scan, sorted(source.TILES)))
    else:
        fetch()
