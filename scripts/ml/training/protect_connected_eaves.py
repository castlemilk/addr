"""Lock the connected partial repair before the second, diagnostic replay."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import mapping

from .. import roof_connected_graft as model
from . import angle_connected_eaves as angle
from . import freeze_connected_eaves as first
from .reserve_connected_eaves import OUT, WORK, check, digest, read, save

PRED = WORK / "protected.json"
LOCK = OUT / "protected-lock.json"
source = first.source


def initialize():
    global forest, limit
    first.first.initialize()
    forest, limit = angle.model()


def image(info):
    path = Path(info["path"])
    if digest(path) != info["sha256"]:
        raise ValueError(path)
    return np.asarray(Image.open(path).convert("RGB"))


def predict(job):
    rows, frame, others = job
    rgb = image(rows[0]["photo"])
    output = []
    for case in rows:
        if case["photo"] != rows[0]["photo"]:
            raise ValueError("Photo")
        q, reason, rating = model.repair(case, rgb, forest, limit, frame, others)
        # Repartition only the surface allowed through the level model.
        upper = case["upper"]
        high = source.poly(upper["after"]) if upper["before"] != upper["after"] else None
        main, lower = first.select.partition(q, high)
        output.append(
            dict(
                code=case["code"],
                kind=case["kind"],
                status=reason,
                result=source.dump(q),
                main=source.dump(main),
                lower=mapping(lower),
                score=rating,
            )
        )
    return output


def jobs(group, cases):
    if group == "local":
        for r, a in zip(first.first.local(), cases, strict=True):
            if r["code"] != a["code"]:
                raise ValueError("Wrong local pair")
            yield [a], r["frame"], r["neighbours"]
    else:
        for i in range(0, len(cases), 3):
            batch = cases[i : i + 3]
            if [r["kind"] for r in batch] != ["intact", "connected", "shift"]:
                raise ValueError("Order")
            yield batch, None, []


def run():
    check()
    if first.signature() != read(first.LOCK):
        raise ValueError("First model drift")
    output = {}
    with ProcessPoolExecutor(5, initializer=initialize) as pool:
        for k, cases in read(first.PRED).items():
            batch = [a for pair in pool.map(predict, jobs(k, cases), chunksize=10) for a in pair]
            print(k, len(batch), sum(a["status"] != "hold" for a in batch))
            output[k] = batch
    return output


def merge():
    previous = read(first.PRED)
    results = read(PRED)
    for k, cases in previous.items():
        for a, b in zip(cases, results[k], strict=True):
            if any(a[t] != b[t] for t in ("code", "kind")):
                raise ValueError("Reordered")
            a["shapes"]["unrestricted"] = a["shapes"]["after"]
            a["shapes"]["after"] = b["result"]
            for field in ("main", "lower", "status", "score"):
                a[field] = b[field]
    return previous


def signature():
    return {
        str(f): digest(f)
        for f in [Path(__file__), first.LOCK, angle.FIT, Path(model.__file__), PRED]
    }


if __name__ == "__main__":
    if LOCK.exists():
        raise ValueError("Frozen")
    save(PRED, run())
    save(LOCK, signature())
    print(digest(LOCK))
