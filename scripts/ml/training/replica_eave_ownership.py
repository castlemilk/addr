"""Reserve another series of survey sheets with no shared inputs, including photo hashes."""

from concurrent.futures import ProcessPoolExecutor

from . import holdout_eave_ownership as hold
from .reserve_eave_ownership import OUT, PARENT, SPLIT, WORK, digest, read, save

MANIFEST = OUT / "replica.json"
CONTEXT = WORK / "replica-maps.json"


def inputs():
    x = hold.extra
    meta = x.OUT / "replication.json"
    if digest(meta) != x.REPLICATION_HASH:
        raise ValueError("Archive changed")
    sources = read(meta)
    for k in ("labels", "inputs"):
        if digest(x.OUT / ("replication-" + k + ".jsonl.gz")) != sources[k]:
            raise ValueError("Changed bank")
    rows = list(x.stream(x.OUT / "replication-inputs.jsonl.gz"))
    ids = [[r["id"], r["tile"], r["image"]["sha256"]] for r in rows]
    prior = read(PARENT / "splits.json")
    prior["repeat"] = read(PARENT / "replication.json")["manifest"]
    prior["cities"] = read(SPLIT)["cases"]
    prior["extra"] = read(hold.MANIFEST)["cases"]
    if len(ids) != sources["count"]:
        raise ValueError("Coverage")
    for j in range(3):
        seen = {r[j] for group in prior.values() for r in group}
        new = {r[j] for r in ids}
        if seen & new or (j != 1 and len(new) != len(ids)):
            raise ValueError("Duplicate")
    return rows, ids


def data():
    rows, ids = inputs()
    if read(MANIFEST)["cases"] != ids:
        raise ValueError("Roster")
    refs = hold.extra.stream(hold.extra.OUT / "replication-labels.jsonl.gz")
    for r, y in zip(rows, refs, strict=True):
        if (
            r["id"] != y["id"]
            or r["image"]["sha256"] != y["photo"]
            or y["usage"] != "evaluation-only"
        ):
            raise ValueError("Wrong reference")
        yield dict(input=r, reference=y)


def main():
    rows, ids = inputs()
    files = hold.maps.source.locations()
    jobs = {}
    for tile in sorted({r["tile"] for r in rows}):
        if len({digest(p) for p in files[tile]}) != 1:
            raise ValueError("Ambiguous")
        path = next(p for p in files[tile] if (p.parent / "survey-partitions.json").is_file())
        jobs[path] = [r for r in rows if r["tile"] == tile]
    ctx = {}
    hashes = {}
    with ProcessPoolExecutor(4) as pool:
        for path, (peers, sha) in zip(
            jobs, pool.map(hold.maps.index_one, jobs.items()), strict=True
        ):
            hashes[str(path)] = sha
            if any(k in ctx or any(j == k for j, _ in v) for k, v in peers.items()):
                raise ValueError("Self")
            ctx.update(peers)
    if set(ctx) != {i[0] for i in ids}:
        raise ValueError("Missing")
    save(CONTEXT, ctx)
    save(
        MANIFEST,
        dict(
            cases=ids, context=digest(CONTEXT), maps=hashes, archive=hold.extra.REPLICATION_HASH
        ),
    )
    print(len(ids), len(jobs), digest(MANIFEST))


if __name__ == "__main__":
    main()
