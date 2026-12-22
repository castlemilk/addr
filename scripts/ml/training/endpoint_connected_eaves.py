"""Freeze the adjacency-only ablation. The prior global envelope remains independently replayable."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from shapely.geometry import mapping

from .. import roof_connected_endpoint as model
from . import finish_connected_eaves as previous
from .reserve_connected_eaves import OUT, WORK, check, digest, read, save

run = previous.run
stress = previous.stress
source = run.source
LOCK = OUT / "endpoint-lock.json"
PRED = WORK / "endpoint.json"


def revised(row):
    p = source.poly(row["shapes"]["before"])
    q = source.poly(row["shapes"]["after"])
    if p.equals(q):
        return row
    g = row["g"]
    _, axes = run.model.graft.corner.net.scene(p, run.prior.image(row["photo"]), g)
    result = model.tie(p, q, g, axes)
    return dict(row, shapes=dict(before=row["shapes"]["before"], after=source.dump(result)))


def build():
    check()
    if previous.signature() != read(previous.LOCK) or previous.setting() is not None:
        raise ValueError("Changed candidate")
    sets = run.merge()
    inputs = {r["code"]: previous.context(r) for r in run.prior.first.first.local()}
    swaps = []
    for group, rows in sets.items():
        for r in rows:
            if r["status"] != "corner":
                continue
            p = source.poly(r["shapes"]["before"])
            q = source.poly(r["shapes"]["after"])
            fixed = model.tie(p, q, r["g"], r["fit"]["axes"], *inputs.get(r["code"], (None, [])))
            if not fixed.equals(q):
                swaps.append(
                    dict(group=group, code=r["code"], kind=r["kind"], q=source.dump(fixed))
                )
    with ProcessPoolExecutor(4, initializer=run.prior.first.first.initialize) as pool:
        tests = list(pool.map(revised, read(stress.PRED), chunksize=20))
    return dict(updates=swaps, extra=tests)


def merge():
    items = run.merge()
    lookup = {(x["group"], x["code"], x["kind"]): x["q"] for x in read(PRED)["updates"]}
    for k, records in items.items():
        for r in records:
            r["shapes"]["initialCorner"] = r["shapes"]["after"]
            key = (k, r["code"], r["kind"])
            if key not in lookup:
                continue
            q = lookup.pop(key)
            u = r["upper"]
            top = source.poly(u["after"]) if u["after"] != u["before"] else None
            main, low = run.prior.first.select.partition(source.poly(q), top)
            r["shapes"]["after"] = q
            r["main"] = source.dump(main)
            r["lower"] = mapping(low)
    if lookup:
        raise ValueError("Unpaired")
    return items


def signature():
    return {
        str(f): digest(f) for f in [Path(__file__), Path(model.__file__), previous.LOCK, PRED]
    }


if __name__ == "__main__":
    if LOCK.exists():
        raise ValueError("Frozen")
    results = build()
    save(PRED, results)
    save(LOCK, signature())
    print(len(results["updates"]), digest(LOCK))
