"""Reserve four unused survey tiles, predict the checked baseline with boundary and RGB only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

from shapely.geometry import Polygon

from .. import roof_checked_branches as parent
from . import branch_plane_confirm as prior
from . import evaluate_branch_planes as prev
from .validate_valley_geographies import digest, read, write

WORK = Path(".run/joint-pitches")
FRESH = WORK / "fresh"
OUT = Path("docs/mooroolbark-residential/joint-pitches")
SALT = "joint-pitches-independent-1"
TILES = {
    "LaChauxDeFonds": [
        "2552-1215",
        "0503d7973c38b613f7376e75242393b428a3b561d26c11565d5a626cf9407b22",
    ],
    "Sarnen": ["2663-1195", "a268e82718073c33de2e9ace9ea12521dc9b41c2b8ff9cca63981d39d44b3b15"],
    "Bellinzona": ["2722-1118", "211a191b1ec345bcff08e4807462e7e3de0e138e997d282d4d93034718f4d333"],
    "Lugano": ["2716-1096", "3111e9ad726d587d0d6deb39f110c322dcedac5bd4d604854c08a43f6a56ef25"],
}


def fingerprint():
    return {
        **prev.fingerprint(),
        "checked": digest(Path(parent.__file__)),
        "check": digest(prev.OUT / "guard.json"),
    }


def reserve(city, fetch):
    with patch.multiple(prior, WORK=FRESH, TILES=TILES, SALT=SALT):
        return prior.reserve(city, fetch)


def verify(rows):
    prior.verify(rows)
    last = read(prior.WORK / "roster.json")
    for f in [lambda r: r["id"], lambda r: r["tile"], lambda r: r["image"]["sha256"]]:
        if set(map(f, rows)) & set(map(f, last)):
            raise ValueError("Duplicate held-out building, tile or photograph")
    if len(rows) != 400 or any(sum(r["region"] == k for r in rows) != 100 for k in TILES):
        raise ValueError("Bad roster")
    if fingerprint()["checked"] != read(prev.OUT / "guard.json")["source"]:
        raise ValueError("Changed parent")


def baseline(b, shape, g, photo):
    old = prev.old
    for rev in (
        old.old.old.old.old.model,
        old.old.old.old.model,
        old.old.old.model,
        old.old.model,
        old.old.roles,
        old.model,
        parent,
    ):
        b = rev.revise(b, photo, shape, g)
    return b


def predict(row):
    uid = row["id"]
    sha = row["image"]["sha256"]
    path = FRESH / "base" / (uid + ".json")
    if path.exists() and read(path)["sha"] == sha:
        return uid, digest(path)
    try:
        prior.first.source.before(row, root=FRESH)
    except ValueError as exc:
        if not str(exc).startswith("Roof skeleton could not be constructed:"):
            raise
        write(
            FRESH / "graphs" / (uid + ".json"),
            dict(
                id=uid,
                sha=sha,
                graph=dict(
                    lines=[], roofFaces=[], visibleSeams=[], source="abstain", error=str(exc)
                ),
            ),
        )
    source = read(FRESH / "graphs" / (uid + ".json"))
    if source["sha"] != sha:
        raise ValueError("Photo mismatch")
    roof = Polygon(row["eave"]["ring"], row["eave"]["holes"])
    shape = parent.trial.planes.base.first.active(roof, source["graph"])
    b = baseline(source["graph"], shape, row["metresPerPixel"], prev.image(row))
    write(
        path,
        dict(
            sha=sha,
            graph=b,
            shape=dict(
                ring=list(shape.exterior.coords), holes=[list(h.coords) for h in shape.interiors]
            ),
        ),
    )
    return uid, digest(path)


def prepare(fetch=False):
    OUT.mkdir(parents=True, exist_ok=True)
    roster = FRESH / "roster.json"
    if not roster.exists():
        with ProcessPoolExecutor(4, initializer=prev.initialise_runtime) as pool:
            rows = [
                r for batch in pool.map(partial(reserve, fetch=fetch), sorted(TILES)) for r in batch
            ]
        write(roster, rows)
    rows = read(roster)
    verify(rows)
    manifest = dict(
        roster=digest(roster),
        salt=SALT,
        model=fingerprint(),
        sources={
            k: dict(
                manifest=read(FRESH / k / "source.json"), answers=digest(FRESH / k / "answers.json")
            )
            for k in TILES
        },
        inputs=[dict(id=r["id"], sha=r["image"]["sha256"], tile=r["tile"]) for r in rows],
    )
    if (OUT / "sample.json").exists() and read(OUT / "sample.json") != manifest:
        raise ValueError("Changed sample")
    write(OUT / "sample.json", manifest)
    for k in ("base", "graphs"):
        (FRESH / k).mkdir(exist_ok=True)
    hashes = {}
    with ProcessPoolExecutor(6, initializer=prev.initialise_runtime) as pool:
        for i, (uid, sha) in enumerate(pool.map(predict, rows), 1):
            hashes[uid] = sha
            if i % 40 == 0:
                print(i, "ready", flush=True)
    if len(hashes) != 400 or manifest["model"] != fingerprint():
        raise ValueError("Parent drift")
    write(FRESH / "seal.json", dict(sample=digest(OUT / "sample.json"), drawings=hashes))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    prepare(p.parse_args().fetch)
