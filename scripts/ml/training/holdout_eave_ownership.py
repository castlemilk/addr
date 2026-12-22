"""Reserve an additional independent evaluation and explicitly disallow shared sources."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import eave_junction_samples as extra
from . import maps_eave_ownership as maps
from .reserve_eave_ownership import OUT, PARENT, SPLIT, WORK, digest, read, save

MANIFEST = OUT / "holdout.json"
CONTEXT = WORK / "additional-maps.json"


def rows():
    meta = extra.OUT / "sources.json"
    if digest(meta) != extra.SOURCE_HASH:
        raise ValueError("Changed archive")
    sources = read(meta)["fresh"]
    for k in ("labels", "inputs"):
        if digest(extra.OUT / ("fresh-" + k + ".jsonl.gz")) != sources[k]:
            raise ValueError("Changed batch")
    items = list(extra.stream(extra.OUT / "fresh-inputs.jsonl.gz"))
    ids = [[i["id"], i["tile"], i["image"]["sha256"]] for i in items]
    prior = read(PARENT / "splits.json")
    prior["repeat"] = read(PARENT / "replication.json")["manifest"]
    prior["cities"] = read(SPLIT)["cases"]
    if len(items) != sources["count"]:
        raise ValueError("Incomplete")
    for j in range(3):
        seen = {r[j] for group in prior.values() for r in group}
        batch = {r[j] for r in ids}
        if (j != 1 and len(batch) != len(items)) or seen & batch:
            raise ValueError(("Overlap", j, len(seen & batch)))
    return items, ids


def data():
    items, ids = rows()
    if read(MANIFEST)["cases"] != ids:
        raise ValueError("Different order")
    for r, y in zip(items, extra.stream(extra.OUT / "fresh-labels.jsonl.gz"), strict=True):
        if (
            r["id"] != y["id"]
            or r["image"]["sha256"] != y["photo"]
            or y["usage"] != "evaluation-only"
        ):
            raise ValueError("Wrong survey")
        yield dict(input=r, reference=y)


def main():
    items, ids = rows()
    by_tile = maps.source.locations()
    work = defaultdict(list)
    paths = {}
    for r in items:
        tile = r["tile"]
        if tile not in paths:
            options = by_tile[tile]
            if len({digest(p) for p in options}) != 1:
                raise ValueError("Ambiguous sheet")
            paths[tile] = next(
                p for p in options if (p.parent / "survey-partitions.json").is_file()
            )
        work[paths[tile]].append(r)
    print(len(ids), len(paths), flush=True)
    ctx = {}
    hashes = {}
    with ProcessPoolExecutor(4) as pool:
        for path, (peers, sha) in zip(work, pool.map(maps.index_one, work.items()), strict=True):
            hashes[str(path)] = sha
            if any(k in ctx or any(j == k for j, _ in v) for k, v in peers.items()):
                raise ValueError("Self")
            ctx.update(peers)
    if set(ctx) != {i[0] for i in ids}:
        raise ValueError("Missing")
    save(CONTEXT, ctx)
    save(
        MANIFEST, dict(cases=ids, archive=extra.SOURCE_HASH, maps=hashes, context=digest(CONTEXT))
    )


if __name__ == "__main__":
    main()
