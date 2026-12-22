"""Keep the earlier trials frozen. Re-run inference for same-grid overlaps and clean exports."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from shapely.geometry import mapping

from .. import roof_connected_repair as model
from . import protect_connected_eaves as prior
from .reserve_connected_eaves import OUT, WORK, check, digest, read, save

PRED = WORK / "reconciled.json"
LOCK = OUT / "reconciled-lock.json"
source = prior.source


def predict(job):
    rows, frame, others = job
    rgb = prior.image(rows[0]["photo"])
    output = []
    for case in rows:
        if case["photo"] != rows[0]["photo"]:
            raise ValueError("Photo")
        q, reason, rating = model.repair(case, rgb, prior.forest, prior.limit, frame, others)
        u = case["upper"]
        top = source.poly(u["after"]) if u["before"] != u["after"] else None
        main, lower = prior.first.select.partition(q, top)
        output.append(
            dict(
                code=case["code"],
                kind=case["kind"],
                status=reason,
                result=source.dump(q),
                main=source.dump(main),
                lower=mapping(lower),
                score=rating,
                repeats=sum(
                    model.same_extent(source.poly(case["shapes"]["before"]), n) for n in others
                ),
            )
        )
    return output


def run():
    check()
    if prior.signature() != read(prior.LOCK) or prior.first.signature() != read(prior.first.LOCK):
        raise ValueError("Invalid prior")
    output = {}
    with ProcessPoolExecutor(4, initializer=prior.initialize) as pool:
        for k, cases in read(prior.first.PRED).items():
            batch = [
                a for pair in pool.map(predict, prior.jobs(k, cases), chunksize=12) for a in pair
            ]
            print(k, len(batch), sum(a["status"] != "hold" for a in batch))
            output[k] = batch
    return output


def merge():
    previous = prior.merge()
    results = read(PRED)
    for k, cases in previous.items():
        for a, b in zip(cases, results[k], strict=True):
            if any(a[t] != b[t] for t in ("code", "kind")):
                raise ValueError("Reordered")
            a["shapes"]["partial"] = a["shapes"]["after"]
            a["shapes"]["after"] = b["result"]
            for field in ("main", "lower", "status", "score", "repeats"):
                a[field] = b[field]
    return previous


def signature():
    return {str(f): digest(f) for f in [Path(__file__), prior.LOCK, Path(model.__file__), PRED]}


if __name__ == "__main__":
    if LOCK.exists():
        raise ValueError("Frozen")
    save(PRED, run())
    save(LOCK, signature())
    print(digest(LOCK))
