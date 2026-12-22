"""Cache the unchanged v14 prediction on every roof in the reserved Swiss strip."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import cv2

from .. import roof_valley_recovery as base
from . import fresh_fold_roofs as fresh
from . import reserve_fold_consensus as reserve
from .prepare_direct_valleys import digest
from .prepare_parallel_folds import compact, compressed, saved


def records(tile, prepare=False, *, work=reserve.WORK, directory=reserve.DIRECTORY, manifest=reserve.MANIFEST):
    path = work / "drawings" / (tile + ".json.gz")
    binding = [digest(base.REGISTRATION), digest(manifest)]
    cached = saved(path) if path.exists() else None
    if cached is not None and cached["binding"] != binding:
        raise ValueError("The reserved source or base model changed")
    if cached is None and not prepare:
        raise FileNotFoundError(path)
    items = {}
    for uid, photo, roof, g, refs, clf in fresh.cases(tile, directory, manifest):
        key = hashlib.sha256(roof.wkb).hexdigest()
        if cached is None:
            old = base.predict(photo, roof, g)
            row = dict(automatic=compact(old), review=compact(old["reviewCrests"]), geo=key, g=g)
            items[uid] = row
        else:
            row = cached["items"].pop(uid)
            if (row["geo"], row["g"]) != (key, g):
                raise ValueError("Reserved geometry changed")
        yield uid, photo, roof, g, refs, clf, {**row["automatic"], "reviewCrests": row["review"]}
    if cached is None:
        compressed(path, dict(binding=binding, items=items))
    elif cached["items"]:
        raise ValueError("Missing reserved roofs")


def prepare(tile):
    cv2.setNumThreads(1)
    print(tile, sum(1 for _ in records(tile, True)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, reserve.TILES))
