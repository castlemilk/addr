"""Snapshot the inputs to the shadow stage, never replacing the previous trial."""

import gzip
from concurrent.futures import ProcessPoolExecutor

from .predict_shadow_eaves import OUT, ROOT, digest, read, write
from .shadow_eave_sources import PRIOR, earlier
from .validate_valley_geographies import compact

CACHE = ROOT / "archive"


def restore(job):
    part, row, expected = job
    uid = row["id"]
    path = earlier.PRED / (uid + ".json")
    if digest(path) != expected["prior"]:
        raise ValueError("Prior changed " + uid)
    old = read(path)
    b, photo, shape, g = earlier.prepare(part, row)
    graph = earlier.model.apply(b, photo, shape, g)
    if compact(graph) != old["after"] or old["sha"] != row["image"]["sha256"]:
        raise ValueError("Upstream model or photograph changed " + uid)
    dest = CACHE / (uid + ".json")
    write(
        dest,
        dict(
            id=uid,
            image=row["image"],
            g=g,
            graph=graph,
            shape=dict(
                ring=list(shape.exterior.coords), holes=[list(h.coords) for h in shape.interiors]
            ),
        ),
    )
    return uid, digest(dest)


def build():
    seal = PRIOR / "drawings.json"
    if digest(seal) != read(PRIOR / "comparison.json")["predictions"]:
        raise ValueError("Archived evaluation changed")
    record = read(seal)
    if earlier.version() != record["version"]["parent"]:
        raise ValueError("Wrong parent model")
    rows = record["roofs"]
    jobs = [
        (part, r, rows[r["id"]])
        for new in (True, False)
        for part, batch in earlier.datasets(new).items()
        for r in batch
    ]
    if len(jobs) != len(rows) or {r["id"] for _, r, _ in jobs} != set(rows):
        raise ValueError("Incomplete comparison")
    # Prepare the known regressions first.
    jobs.sort(key=lambda j: not (j[2].get("proposal") or j[0] in ("test", "controls")))
    CACHE.mkdir(exist_ok=True, parents=True)
    state = {}
    with ProcessPoolExecutor(2, initializer=earlier.study.initialise_runtime) as pool:
        for i, (uid, sha) in enumerate(pool.map(restore, jobs, chunksize=5), 1):
            state[uid] = sha
            if i % 200 == 0:
                print(i, "of", len(jobs), flush=True)
    if earlier.version() != record["version"]["parent"] or len(state) != len(rows):
        raise ValueError("Incomplete archive")
    write(ROOT / "archive.json", dict(original=digest(seal), files=state))
    print(len(state), "verified parents", flush=True)


def pack():
    seal = read(ROOT / "archive.json")
    if seal["original"] != digest(PRIOR / "drawings.json") or set(seal["files"]) != set(
        read(PRIOR / "drawings.json")["roofs"]
    ):
        raise ValueError("Wrong parent roster")
    rows = []
    for uid, sha in sorted(seal["files"].items()):
        path = CACHE / (uid + ".json")
        if digest(path) != sha:
            raise ValueError("Parent changed " + uid)
        rows.append(path.read_bytes())
    frozen = OUT / "parents.jsonl.gz"
    data = gzip.compress(b"".join(rows), mtime=0, compresslevel=6)
    if frozen.exists() and frozen.read_bytes() != data:
        raise ValueError("Refusing to replace frozen parents")
    OUT.mkdir(exist_ok=True, parents=True)
    if not frozen.exists():
        frozen.write_bytes(data)
    print(len(rows), "parents", digest(frozen), flush=True)


if __name__ == "__main__":
    build()
    pack()
