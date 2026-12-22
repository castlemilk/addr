"""A disjoint hash sample on four archived SWISSIMAGE tiles."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

from . import evaluate_plane_intersections as prev
from . import plane_intersection_confirm as earlier
from . import plane_intersection_sources as source
from .validate_valley_geographies import digest, read, write

WORK = Path(".run/shadow-planes")
OUT = Path("docs/mooroolbark-residential/shadow-planes")
FRESH = WORK / "fresh"
SALT = "shadow-planes/1"
LIMITS = {"Sarnen": 9, "Lugano": 130, "Bellinzona": 130, "LaChauxDeFonds": 131}


def reserve(city):
    # First two earlier samples are already excluded by the shared sampler.
    exclude = {q["id"] for q in read(earlier.FRESH / city / "inputs.json")}

    def filtered(path):
        rows = read(path)
        if path.name.endswith(".roofs.json"):
            return [r for r in rows if r[0] not in exclude]
        return rows

    with patch.object(source, "QUOTA", LIMITS[city]), patch.object(source, "read", filtered):
        return source.reserve(city, root=FRESH, salt=SALT)


def separate(rows):
    earlier.separate(rows)
    last = read(earlier.FRESH / "roster.json")
    for f in [lambda r: r["id"], lambda r: r["image"]["sha256"]]:
        keys = set(map(f, rows))
        if len(keys) != 400 or keys.intersection(map(f, last)):
            raise ValueError("Reused address or image")


def collect():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (FRESH / "roster.json").exists():
        with ProcessPoolExecutor(4, initializer=source.upstream.initialise_runtime) as pool:
            rows = [r for group in pool.map(reserve, LIMITS) for r in group]
        write(FRESH / "roster.json", rows)
    rows = read(FRESH / "roster.json")
    separate(rows)
    record = dict(
        roster=digest(FRESH / "roster.json"),
        salt=SALT,
        limits=LIMITS,
        cities={
            k: dict(
                source=read(FRESH / k / "source.json"), answers=digest(FRESH / k / "answers.json")
            )
            for k in LIMITS
        },
        inputs=[dict(id=r["id"], sha=r["image"]["sha256"], tile=r["tile"]) for r in rows],
    )
    if (OUT / "sample.json").exists() and read(OUT / "sample.json") != record:
        raise ValueError("Changed roster")
    write(OUT / "sample.json", record)
    graphs = FRESH / "graphs"
    graphs.mkdir(exist_ok=True)
    code = prev.fingerprint()
    files = {}
    with ProcessPoolExecutor(7, initializer=source.upstream.initialise_runtime) as pool:
        for j, (uid, sig) in enumerate(pool.map(partial(source.before, root=FRESH), rows), 1):
            files[uid] = sig
            if j % 25 == 0:
                print(j, "ready", flush=True)
    if code != prev.fingerprint():
        raise ValueError("Changed parent")
    write(graphs / "seal.json", dict(code=code, drawings=files))


if __name__ == "__main__":
    collect()
