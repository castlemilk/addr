"""Lock the final image-axis completion and its independent clipped-corner stress trials."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from shapely.geometry import mapping

from . import (
    margin_connected_eaves as fit,
)
from . import (
    reconcile_connected_eaves as run,
)
from . import (
    stress_connected_eaves as stress,
)
from .reserve_connected_eaves import OUT, WORK, check, digest, read, save

source = run.source
PRED = WORK / "finish.json"
LOCK = OUT / "finish-lock.json"


def setting():
    report = read(fit.REPORT)
    for f, h in report["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    return report["margin"]


def context(item):
    return item["frame"], [
        n for n in item["neighbours"] if not run.model.same_extent(item["p"], n)
    ]


def revised(row):
    p = source.poly(row["shapes"]["before"])
    q = source.poly(row["shapes"]["after"])
    if p.equals(q):
        return row
    g = row["g"]
    _, axes = run.model.graft.corner.net.scene(p, run.prior.image(row["photo"]), g)
    final = fit.model.envelope(p, q, g, axes)
    return dict(row, shapes=dict(before=row["shapes"]["before"], after=source.dump(final)))


def build():
    check()
    if read(run.LOCK) != run.signature() or read(stress.LOCK) != stress.signature():
        raise ValueError("Unsealed")
    margin = setting()
    prior = read(run.PRED)
    scenarios = read(run.prior.first.PRED)
    inputs = {r["code"]: context(r) for r in run.prior.first.first.local()}
    updates = []
    for k, cases in scenarios.items():
        for r, a in zip(cases, prior[k], strict=True):
            if r["code"] != a["code"]:
                raise ValueError("Mismatch")
            q = fit.model.project(r, a, margin, inputs[r["code"]] if k == "local" else (None, ()))
            if not q.equals(source.poly(a["result"])):
                updates.append(dict(group=k, code=r["code"], kind=r["kind"], q=source.dump(q)))
    with ProcessPoolExecutor(4, initializer=run.prior.first.first.initialize) as pool:
        extra = list(pool.map(revised, read(stress.PRED), chunksize=25))
    return dict(updates=updates, extra=extra)


def merge():
    items = run.merge()
    lookup = {(r["group"], r["code"], r["kind"]): r for r in read(PRED)["updates"]}
    for k, records in items.items():
        for r in records:
            r["shapes"]["initialCorner"] = r["shapes"]["after"]
            key = (k, r["code"], r["kind"])
            if key in lookup:
                q = lookup.pop(key)["q"]
                u = r["upper"]
                top = source.poly(u["after"]) if u["after"] != u["before"] else None
                main, lower = run.prior.first.select.partition(source.poly(q), top)
                r["shapes"]["after"] = q
                r["main"] = source.dump(main)
                r["lower"] = mapping(lower)
    if lookup:
        raise ValueError("No match")
    return items


def signature():
    return {str(f): digest(f) for f in [Path(__file__), fit.REPORT, stress.LOCK, run.LOCK, PRED]}


if __name__ == "__main__":
    if LOCK.exists():
        raise ValueError("Frozen")
    results = build()
    save(PRED, results)
    save(LOCK, signature())
    print(len(results["updates"]), digest(LOCK))
