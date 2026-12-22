"""Independent, geographically balanced replication of the frozen branch detector."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from unittest.mock import patch

from . import branch_plane_sources as first
from . import evaluate_branch_planes as study
from .validate_valley_geographies import digest, read, write

WORK = first.WORK / "next"
OUT = first.OUT / "replication"
SALT = "independent-branch-replication-1"

# Official SWISSIMAGE DOP10 STAC checksums, same editions as the existing CityGML.
TILES = {
    "Sarnen": ("2662-1194", "f0867519589471864d06c919a9fc64a75a10fe6f7cb56c7e911c21071653e96b"),
    "Bellinzona": ("2721-1116", "8cd316949a25676343d050ee7afe0d028727917b222ea7903b962b00ba1b560e"),
    "LaChauxDeFonds": (
        "2552-1216",
        "c6c3fb78150f355d23ad3441b10fd984f8dc719059ce7cd8bb98f2afa6d8ecce",
    ),
    "Lugano": ("2718-1096", "0b76f66d391f5d73a01a73a523b15556a13dbe21ea8cdbe4b51bfe31991fee40"),
}


def reserve(city, fetch):
    folder = WORK / city
    folder.mkdir(parents=True, exist_ok=True)
    previous = first.source.prior.FRESH / city
    spec = read(previous / "source.json")
    old = spec["tile"]
    key, sha = TILES[city]
    original = spec["tiles"][old]
    selected = dict(original, url=original["url"].replace(old, key), sha256=sha)
    if selected["edition"] != spec["buildings"]["edition"]:
        raise ValueError("Mismatched epochs")
    source = dict(spec, tile=key, tiles={key: selected})
    archive = folder / "bern.citygml.zip"
    if not archive.exists():
        archive.symlink_to((previous / archive.name).resolve())
    data = first.source.upstream.sources
    with patch.object(data, "WORK", WORK):
        data.prepare((source, 100, SALT, fetch))
    rows = read(folder / "inputs.json")
    if len(rows) != 100:
        raise ValueError("Incomplete tile " + city)
    return rows


def verify(rows):
    first.separate(rows)
    before = read(first.FRESH / "roster.json")
    for key in [lambda r: r["id"], lambda r: r["image"]["sha256"], lambda r: r["tile"]]:
        if set(map(key, rows)) & set(map(key, before)):
            raise ValueError("Repeated roof or tile")
    card = study.model.weights()[0]
    if set(card["train"]["tiles"] + card["calibration"]["tiles"]) & {r["tile"] for r in rows}:
        raise ValueError("Contamination")
    if study.fingerprint() != read(first.OUT / "comparison.json")["model"]:
        raise ValueError("Model drift")


def prepare(fetch=False):
    OUT.mkdir(parents=True, exist_ok=True)
    roster = WORK / "roster.json"
    if not roster.exists():
        with ProcessPoolExecutor(4, initializer=study.initialise_runtime) as pool:
            groups = pool.map(partial(reserve, fetch=fetch), TILES)
            rows = [r for group in groups for r in group]
        write(roster, rows)
    rows = read(roster)
    verify(rows)
    manifest = dict(
        roster=digest(roster),
        salt=SALT,
        model=study.fingerprint(),
        sources={
            k: dict(
                manifest=read(WORK / k / "source.json"), answers=digest(WORK / k / "answers.json")
            )
            for k in TILES
        },
        inputs=[dict(id=r["id"], sha=r["image"]["sha256"], tile=r["tile"]) for r in rows],
    )
    if (OUT / "sample.json").exists() and read(OUT / "sample.json") != manifest:
        raise ValueError("Changed manifest")
    write(OUT / "sample.json", manifest)
    (WORK / "graphs").mkdir(exist_ok=True)
    (WORK / "checked").mkdir(exist_ok=True)
    hashes = {}
    with ProcessPoolExecutor(7, initializer=study.initialise_runtime) as pool:
        for i, (uid, sha) in enumerate(pool.map(draw, rows), 1):
            hashes[uid] = sha
            if i % 40 == 0:
                print(i, "sealed", flush=True)
    if len(hashes) != 400 or study.fingerprint() != manifest["model"]:
        raise ValueError("Invalid replication")
    write(WORK / "seal.json", dict(sample=digest(OUT / "sample.json"), drawings=hashes))


def draw(row):
    try:
        first.source.before(row, root=WORK)
    except ValueError as exc:
        if not str(exc).startswith("Roof skeleton could not be constructed: Antiparallel segments"):
            raise
        # The shared upstream geometry stage failed. Count an abstention for
        # both arms rather than replacing the property or dropping its labels.
        graph = dict(lines=[], roofFaces=[], visibleSeams=[], source="abstain", error=str(exc))
        write(
            WORK / "graphs" / (row["id"] + ".json"),
            dict(id=row["id"], sha=row["image"]["sha256"], graph=graph),
        )
    with patch.object(study, "FRESH", WORK), patch.object(study, "FROZEN", WORK / "checked"):
        return study.draw(("fresh", row))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    prepare(args.fetch)
