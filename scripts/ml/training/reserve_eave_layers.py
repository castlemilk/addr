"""Reserve disjoint training and survey records and verify the previous locked decision."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import check_eave_strips as archive
from . import gate_eave_ownership as parent
from . import maps_eave_ownership as maps
from .reserve_eave_ownership import (
    LOCAL,
    PRIOR,
    bank,
    cities,
    digest,
    manifest,
    read,
    save,
)
from .reserve_eave_ownership import (
    OUT as PREV,
)
from .reserve_eave_ownership import (
    PARENT as PRE,
)

OUT = PREV.parent / "eave-layers"
WORK = Path(".run/roof-model-loop/eave-layers")
HOLD = OUT / "split.json"
PEERS = WORK / "peers.json"
SETS = ("audit", "confirmation")
__all__ = [
    "LOCAL",
    "PRIOR",
    "PREV",
    "PRE",
    "OUT",
    "WORK",
    "PEERS",
    "HOLD",
    "bank",
    "read",
    "digest",
    "save",
    "maps",
    "parent",
    "data",
    "files",
]


def files(split):
    lock = archive.OUT / "lock.json"
    if digest(lock) != archive.LOCK:
        raise ValueError("Invalid source manifest")
    meta = read(lock)["inputs"]
    for kind in ("inputs", "labels"):
        f = archive.OUT / f"{split}-{kind}.jsonl.gz"
        if digest(f) != meta[f.name]:
            raise ValueError("Unverified input")
        yield f


def data(split):
    if split in SETS:
        xs, ys = files(split)
        rows = []
        for x, y in zip(cities.stream(xs), cities.stream(ys), strict=True):
            if (
                x["id"] != y["id"]
                or x["image"]["sha256"] != y["photo"]
                or y["usage"] != "evaluation-only"
            ):
                raise ValueError("Unbound survey")
            rows.append((len(rows), dict(input=x, reference=y)))
        allowed = {v[0] for v in read(HOLD)["groups"][split]}
        rows = [r for r in rows if r[1]["input"]["id"] in allowed]
    else:
        rows = bank.roster(split)
    if manifest(rows) != read(HOLD)["groups"][split]:
        raise ValueError("Roster drift")
    return [r for i, r in rows]


def main():
    if not parent.verify():
        raise ValueError("Wrong parent")
    sets = read(PRE / "splits.json")
    sets["repeat"] = read(PRE / "replication.json")["manifest"]
    for k in ["roster", "replica", "holdout"]:
        sets[k] = read(PREV / (k + ".json"))["cases"]
    groups = {k: sets[k] for k in ("train", "calibration", "local")}
    registry = {j: {v[j] for group in sets.values() for v in group} for j in range(3)}
    tiles = maps.source.locations()
    tasks = defaultdict(list)
    omitted = {}
    for name in SETS:
        xs, _ = files(name)
        entries = list(cities.stream(xs))
        allowed = [
            r
            for r in entries
            if r["tile"] not in registry[1]
            and r["id"] not in registry[0]
            and r["image"]["sha256"] not in registry[2]
        ]
        roster = [[r["id"], r["tile"], r["image"]["sha256"]] for r in allowed]
        for j in range(3):
            new = {m[j] for m in roster}
            if registry[j] & new or j != 1 and len(new) != len(roster):
                raise ValueError("Collision")
            registry[j].update(new)
        groups[name] = roster
        omitted[name] = len(entries) - len(roster)
        for tile in sorted({r["tile"] for r in allowed}):
            opts = tiles[tile]
            if len({digest(p) for p in opts}) != 1:
                raise ValueError("Ambiguous map")
            path = next(p for p in opts if (p.parent / "survey-partitions.json").is_file())
            tasks[path].extend(r for r in allowed if r["tile"] == tile)
        print(name, len(roster), len({r[1] for r in roster}), flush=True)
    masks = {}
    sources = {}
    with ProcessPoolExecutor(4) as pool:
        for path, (values, sha) in zip(
            tasks, pool.map(maps.index_one, tasks.items()), strict=True
        ):
            if any(
                k in masks or any(other == k for other, _ in peers) for k, peers in values.items()
            ):
                raise ValueError("Target leak")
            sources[str(path)] = sha
            masks.update(values)
    if set(masks) != {a[0] for k in SETS for a in groups[k]}:
        raise ValueError("Missing neighbours")
    save(PEERS, masks)
    save(
        HOLD,
        dict(
            groups=groups,
            maps=sources,
            omitted=omitted,
            context=digest(PEERS),
            parent=parent.PIN,
            packet=digest(OUT / "packet.json"),
            wide=digest(OUT / "wide.json"),
            labels=digest(LOCAL / "local-labels.json"),
            code=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
