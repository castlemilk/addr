"""Recover multi-level supervision and expose the selector to whole chains of damaged eaves."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import torch
from shapely import Polygon

from . import material_connected_eaves as prep
from .reserve_connected_eaves import OUT, SEED, WORK, archive, check, data, digest, read, save

first = prep.first
EXTRA = OUT / "extended.json"


def distort(p, g, rng):
    if p.interiors:
        return None
    # Coarse mask edges can drift together over several eaves or cut across a small return.
    verts = np.array(p.simplify(0.12 / g).exterior.coords)
    a = []
    for left, r in zip(verts[:-1], verts[1:], strict=True):
        n = min(5, max(1, round(np.linalg.norm(left - r) * g / 3.5)))
        a.extend(np.linspace(left, r, n, endpoint=False))
    a = np.asarray(a)
    for _ in range(5):
        offset = rng.normal(0, 0.56, a.shape)
        shift = rng.normal(0, 0.34, 2)
        b = a + (0.9 * offset + 0.4 * np.roll(offset, 1, axis=0) + shift) / g
        q = Polygon(b).simplify(0.23 / g)
        if (
            q.is_valid
            and q.geom_type == "Polygon"
            and not q.is_empty
            and 0.7 < q.area / p.area < 1.3
            and q.hausdorff_distance(p) * g > 0.5
        ):
            return q


def jobs(group, targets):
    if group not in ("train", "calibration"):
        raise ValueError("Development only")
    records = data(group)
    rng = np.random.default_rng(SEED + 9)
    base = set(read(first.META)[group]["indices"])
    for j, row in enumerate(records):
        x = row["input"]
        g = x["metresPerPixel"]

        def example(kind, q, y, x=x, g=g):
            targets.append(y)
            return dict(
                code=x["id"],
                kind=kind,
                p=q,
                g=g,
                photo=x["image"],
                rgb=np.asarray(archive.bank.image(x)),
            )

        if row["reference"]["levelCount"] > 1:
            assert j not in base
            for k, p, y in first.experiments(row, j, group):
                if k == "upper":
                    yield example(k, p, y)
        elif j in base:
            p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
            q = distort(p, g, rng)
            if q is not None:
                yield example("rough", q, p)


def signature():
    return {str(f): digest(f) for f in [Path(__file__), prep.META, first.META]}


def main():
    check()
    first.initialize()
    torch.set_num_threads(3)
    net = first.trainer.load()
    meta = {}
    with ProcessPoolExecutor(5, initializer=first.initialize) as pool:
        for group in ("train", "calibration"):
            file = WORK / ("extend-" + group + ".joblib")
            targets = []
            records = list(first.proposals(net, jobs(group, targets), pool))
            print(group, len(records), flush=True)
            bands = list(pool.map(prep.collect, records, chunksize=5))
            result = list(zip(records, bands, targets, strict=True))
            joblib.dump(result, file, compress=1)
            meta[group] = dict(
                file=str(file),
                sha=digest(file),
                count=len(records),
                levels=sum(r["kind"] == "upper" for r in records),
            )
            print(meta[group])
    save(EXTRA, dict(source=signature(), groups=meta))


if __name__ == "__main__":
    main()
