"""Reserve disjoint buildings on archived tiles before selecting valleys. Only the boundary reaches inference."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

from . import evaluate_valley_stops as prev
from . import valley_release_sources as upstream
from . import valley_stop_sources as prior
from .validate_valley_geographies import digest, read, write

WORK = Path(".run/plane-intersections")
OUT = Path("docs/mooroolbark-residential/plane-intersections")
FRESH = WORK / "fresh"
TILES = prior.TILES
SALT = "addr-plane-intersections-2026-12"
QUOTA = 100


def reserve(city, *, root, salt):
    folder = root / city
    folder.mkdir(parents=True, exist_ok=True)
    archived = prior.FRESH / city
    spec = read(archived / "source.json")
    tile = spec["tile"]
    for name in ("bern.citygml.zip", "survey-partitions.json", tile + ".roofs.json", tile + ".tif"):
        if not (folder / name).exists():
            (folder / name).symlink_to((archived / name).resolve())
    blocked = {r["id"] for r in read(archived / "inputs.json")}

    if root != FRESH:
        blocked.update(r["id"] for r in read(FRESH / city / "inputs.json"))

    def exclude(path):
        rows = read(path)
        return (
            [v for v in rows if v[0] not in blocked] if path.name.endswith(".roofs.json") else rows
        )

    with (
        patch.object(upstream.sources, "WORK", root),
        patch.object(upstream.sources, "read", exclude),
    ):
        upstream.sources.prepare((spec, QUOTA, salt, False))
    rows = read(folder / "inputs.json")
    if len(rows) != QUOTA:
        raise ValueError(city)
    return rows


def separate(rows):
    prior.separate(rows)
    old = read(prior.FRESH / "roster.json")
    if len(rows) != 4 * QUOTA:
        raise ValueError("Incomplete sample")
    for key in [lambda v: v["id"], lambda v: v["image"]["sha256"]]:
        ids = set(map(key, rows))
        if len(ids) != len(rows) or ids.intersection(map(key, old)):
            raise ValueError("Earlier sample")


def before(row, *, root):
    try:
        return upstream.before(row, folder=root)
    except ValueError as exc:
        if "Zero time should have called `_find_skeleton_node()` instead." not in str(exc):
            raise
        # A degenerate skeleton counts as an abstention in both arms.
        dest = root / "graphs" / (row["id"] + ".json")
        blank = dict(lines=[], roofFaces=[], visibleSeams=[], source="abstain", error=str(exc))
        write(dest, dict(id=row["id"], sha=row["image"]["sha256"], graph=blank))
        return row["id"], digest(dest)


def collect(root=FRESH, salt=SALT, name="sample.json", validator=separate):
    OUT.mkdir(parents=True, exist_ok=True)
    if not (root / "roster.json").exists():
        with ProcessPoolExecutor(4, initializer=upstream.initialise_runtime) as pool:
            groups = pool.map(partial(reserve, root=root, salt=salt), TILES)
            rows = [r for group in groups for r in group]
        write(root / "roster.json", rows)
    rows = read(root / "roster.json")
    validator(rows)
    record = dict(
        roster=digest(root / "roster.json"),
        salt=salt,
        quota=QUOTA,
        cities={
            k: dict(
                source=read(root / k / "source.json"), answers=digest(root / k / "answers.json")
            )
            for k in TILES
        },
        inputs=[dict(id=r["id"], sha=r["image"]["sha256"], tile=r["tile"]) for r in rows],
    )
    if (OUT / name).exists() and record != read(OUT / name):
        raise ValueError("Sample changed")
    write(OUT / name, record)
    graphs = root / "graphs"
    graphs.mkdir(exist_ok=True)
    code = prev.fingerprint()
    files = {}
    with ProcessPoolExecutor(6, initializer=upstream.initialise_runtime) as pool:
        for i, (uid, sha) in enumerate(pool.map(partial(before, root=root), rows), 1):
            files[uid] = sha
            if i % 25 == 0:
                print(i, "prepared", flush=True)
    if code != prev.fingerprint():
        raise ValueError("Upstream drift")
    write(graphs / "seal.json", dict(code=code, drawings=files))


if __name__ == "__main__":
    collect()
