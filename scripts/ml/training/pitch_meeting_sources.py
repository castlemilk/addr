"""Reserve a new survey batch, excluding all prior studies before inference."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

from . import evaluate_valley_release as old
from . import valley_release_sources as parent
from .validate_valley_geographies import digest, read, write

WORK = Path(".run/pitch-meetings")
OUT = Path("docs/mooroolbark-residential/pitch-meetings")
FRESH = WORK / "fresh"
COUNTS = {"Sarnen": 20, "Lugano": 80, "Bellinzona": 150, "LaChauxDeFonds": 150}
SALT = "pitched-intersections-400-1"


REMAINING = WORK / "remaining"


def reserve(city, remaining=False):
    prior = tuple(parent.SAMPLES)
    if remaining:
        config = ("remaining.json", SALT, None, (*prior, FRESH))
        dest = REMAINING
    else:
        config = ("sample.json", SALT, COUNTS[city], prior)
        dest = FRESH
    with patch.dict(parent.SAMPLES, {dest: config}):
        return parent.sample(city, dest, SALT)


def collect(remaining=False):
    folder = REMAINING if remaining else FRESH
    OUT.mkdir(exist_ok=True, parents=True)
    manifest = OUT / ("remaining.json" if remaining else "sample.json")
    if not (folder / "roster.json").exists():
        with ProcessPoolExecutor(4, initializer=parent.initialise_runtime) as pool:
            rows = [
                r
                for group in pool.map(partial(reserve, remaining=remaining), COUNTS)
                for r in group
            ]
        write(folder / "roster.json", rows)
    rows = read(folder / "roster.json")
    previous = [r for group in old.splits().values() for r in group]
    if remaining:
        previous.extend(read(FRESH / "roster.json"))
    for key in [lambda q: q["id"], lambda q: q["image"]["sha256"]]:
        s = set(map(key, rows))
        if (
            len(s) != len(rows)
            or not s
            or (not remaining and len(s) != 400)
            or s.intersection(map(key, previous))
        ):
            raise ValueError("Not an unseen roof")
    card = dict(
        salt=SALT,
        counts={k: sum(r["region"] == k for r in rows) for k in COUNTS},
        roster=digest(folder / "roster.json"),
        answers={k: digest(folder / k / "answers.json") for k in COUNTS},
        inputs=[dict(id=r["id"], tile=r["tile"], sha=r["image"]["sha256"]) for r in rows],
    )
    if manifest.exists() and card != read(manifest):
        raise ValueError("Sample changed")
    write(manifest, card)
    code = old.fingerprint()
    (folder / "graphs").mkdir(exist_ok=True)
    with ProcessPoolExecutor(7, initializer=parent.initialise_runtime) as pool:
        files = {}
        for i, (uid, sha) in enumerate(pool.map(partial(parent.before, folder=folder), rows), 1):
            files[uid] = sha
            if i % 40 == 0:
                print(i, "prepared", flush=True)
    if code != old.fingerprint():
        raise ValueError("Changed upstream model")
    write(folder / "graphs/seal.json", dict(code=code, drawings=files))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--remaining", action="store_true")
    collect(parser.parse_args().remaining)
