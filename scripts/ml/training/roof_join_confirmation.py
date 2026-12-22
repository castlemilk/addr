"""Reserve three further tiles outside both development and the first whole-roof comparison."""

import json
from concurrent.futures import ProcessPoolExecutor

from . import roof_plane_roster as first

OUT = first.OUT / "joined"
WORK = first.WORK / "joined"
TILES = ("2619-1200", "2619-1201", "2619-1202")


def configure():
    # Reuse the parent inference and metric with distinct manifests and separate caches.
    first.OUT, first.WORK, first.TILES = OUT, WORK, TILES
    first.MANIFEST, first.SHAPES, first.HEIGHTS = (
        OUT / "source.json",
        OUT / "footprints.json.gz",
        OUT / "heights.json",
    )


def acquire():
    configure()
    for path in OUT.parent.parent.rglob("*.json"):
        if path == first.MANIFEST or (
            not path.name.endswith("source.json") and path.name != "bern.json"
        ):
            continue
        if set(TILES) & set(json.loads(path.read_bytes()).get("tiles", {})):
            raise ValueError(f"New tiles already used in {path}")
    first.prior.roster.source.reserve_swiss(
        folder=WORK / first.FRESH,
        manifest=first.MANIFEST,
        shapes=first.SHAPES,
        tiles=TILES,
        sheet=first.SHEET,
        per_tile=35,
        seed="whole-roof-supported-joins/v38.1",
    )
    earlier = {q["id"] for q in first.saved(OUT.parent / "drawings.json.gz")}
    new = [q["id"] for block in first.saved(first.SHAPES).values() for q in block]
    if not new or len(new) != len(set(new)) or set(new) & earlier:
        raise ValueError("New roof identity overlap")
    first.acquire()
    print("Reserved", len(new), "new confirmation roofs", flush=True)


def parent(t):
    configure()
    first.baseline(t)


if __name__ == "__main__":
    import sys

    if sys.argv[-1] == "acquire":
        acquire()
    else:
        with ProcessPoolExecutor(3, initializer=first.previous.old.run.train.dev.init) as pool:
            list(pool.map(parent, TILES))
