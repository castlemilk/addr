"""Reserve new tiles before selecting valleys. Only the boundary reaches inference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

from . import evaluate_pitch_meetings as prev
from . import valley_release_sources as upstream
from .validate_valley_geographies import digest, read, write

WORK = Path(".run/valley-stops")
OUT = Path("docs/mooroolbark-residential/valley-stops")
FRESH = WORK / "fresh"
TILES = {
    "Sarnen": ("2663-1194", "110c5848d6c21f08ae90d7db7f4ed828d0b693105bb748375508a1171a9b33a1"),
    "Bellinzona": ("2722-1116", "5200c2882ebcf3bfea5b7f6b6f66da13ec931c749dc5435badf10941c22fd027"),
    "Lugano": ("2718-1097", "ee101af9e8a734d8564401504869c0d746510e5505332a3ed0acf70393c07492"),
    "LaChauxDeFonds": (
        "2553-1217",
        "03149d03aa93380ac42b17caf8c692e86acf2c23cb5f833d5297e74dfaa80fa9",
    ),
}
SALT = "addr-valley-stops-2026-12"
QUOTA = 100


def reserve(city, fetch):
    folder = FRESH / city
    folder.mkdir(parents=True, exist_ok=True)
    archived = upstream.sources.WORK / city
    old = read(archived / "source.json")
    oldkey = old["tile"]
    newkey, sha = TILES[city]
    current = old["tiles"][oldkey]
    item = dict(current, url=current["url"].replace(oldkey, newkey), sha256=sha)
    spec = dict(old, tile=newkey, tiles={newkey: item}, triangulatedSubsetOnly=True)
    if spec["buildings"]["edition"] != item["edition"]:
        raise ValueError("Different epochs")
    data = folder / "bern.citygml.zip"
    if not data.exists():
        data.symlink_to((archived / data.name).resolve())
    with patch.object(upstream.sources, "WORK", FRESH):
        upstream.sources.prepare((spec, QUOTA, SALT, fetch))
    rows = read(folder / "inputs.json")
    if len(rows) != QUOTA:
        raise ValueError(city)
    return rows


def separate(rows):
    old = [r for subset in prev.old.splits().values() for r in subset]
    old += read(prev.FRESH / "roster.json") + read(prev.REMAINING / "roster.json")
    if {r["tile"] for r in rows} & {r.get("tile") for r in old}:
        raise ValueError("Earlier tile")
    for key in [lambda v: v["id"], lambda v: v["image"]["sha256"]]:
        ids = set(map(key, rows))
        if len(ids) != len(rows) or ids.intersection(map(key, old)):
            raise ValueError("Earlier sample")


def collect(fetch=False):
    OUT.mkdir(parents=True, exist_ok=True)
    if not (FRESH / "roster.json").exists():
        with ProcessPoolExecutor(4, initializer=upstream.initialise_runtime) as pool:
            groups = pool.map(partial(reserve, fetch=fetch), TILES)
            rows = [r for group in groups for r in group]
        write(FRESH / "roster.json", rows)
    rows = read(FRESH / "roster.json")
    separate(rows)
    record = dict(
        roster=digest(FRESH / "roster.json"),
        salt=SALT,
        quota=QUOTA,
        cities={
            k: dict(
                source=read(FRESH / k / "source.json"), answers=digest(FRESH / k / "answers.json")
            )
            for k in TILES
        },
        inputs=[dict(id=r["id"], sha=r["image"]["sha256"], tile=r["tile"]) for r in rows],
    )
    if (OUT / "sample.json").exists() and record != read(OUT / "sample.json"):
        raise ValueError("Sample changed")
    write(OUT / "sample.json", record)
    graphs = FRESH / "graphs"
    graphs.mkdir(exist_ok=True)
    code = prev.fingerprint()
    files = {}
    with ProcessPoolExecutor(7, initializer=upstream.initialise_runtime) as pool:
        for i, (uid, sha) in enumerate(pool.map(partial(upstream.before, folder=FRESH), rows), 1):
            files[uid] = sha
            if i % 25 == 0:
                print(i, "prepared", flush=True)
    if code != prev.fingerprint():
        raise ValueError("Upstream drift")
    write(graphs / "seal.json", dict(code=code, drawings=files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    collect(parser.parse_args().fetch)
