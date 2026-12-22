"""Build supervised candidates on separate Swiss development sheets."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely import Polygon

from .. import roof_eave_shade as layer
from . import train_eave_height as fit
from .reserve_eave_shade import OUT, SPLIT, WORK, archive, digest, read, save

SEED = 161625


def source():
    return {
        str(f): digest(f)
        for f in (
            Path(__file__),
            Path(fit.__file__),
            Path(fit.geom.__file__),
            Path(layer.__file__),
            SPLIT,
        )
    }


def boxes(p, g, seed):
    rng = np.random.default_rng(SEED + seed)
    for c, d, e, convex in layer.inward(p, g):
        if convex:
            # Hide the labels and use the same distribution of spans on roofs and open space.
            span = rng.uniform(0.73, 3.25, size=2)
            if np.prod(span) > 6.5:
                span[0] *= 0.6
            if min(layer.mag(d) * g - span[0], layer.mag(e) * g - span[1]) < 0.3:
                continue
            u = layer.unit(d) * span[0] / g
            v = layer.unit(e) * span[1] / g
            yield [c, c + u, c + u + v, c + v]
        else:
            # Rotate a small open rectangle about a real inside corner.
            size = np.minimum(
                rng.uniform(0.78, 3.30, size=2), np.array([layer.mag(d), layer.mag(e)]) * g
            )
            if np.prod(size) > 6.5:
                size[1] *= 0.6
            u = layer.unit(d) * size[0] / g
            v = layer.unit(e) * size[1] / g
            yield [c + u + v, c + u, c, c + v]


def example(job):
    idx, r = job
    x = r["input"]
    g = x["metresPerPixel"]
    p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
    if p.is_empty or not p.is_valid or p.interiors or len(p.exterior.coords) > 65:
        return None, None
    rgb = np.asarray(archive.bank.image(x))
    top, full = archive.prior.score.fit.truth(r)
    items = fit.geom.splits(p, g)
    levels = None
    if items:
        mesh = fit.answers(Path(x["image"]["path"]).parent / "answers.json")[x["id"]]
        beam = np.array([[z.arc[0], z.arc[-1]] for z in items])
        drop = fit.categories(mesh, beam, g)
        labels = []
        for z in items:
            a = z.patch
            on = full.intersection(a).area / a.area
            low = on - top.intersection(a).area / a.area
            labels.append([idx, on, low])
        levels = np.column_stack([labels, drop, layer.sections(rgb, g, items)]).astype("f4")
    boxes0 = list(boxes(p, g, idx))
    ret = None
    if boxes0:
        labels = []
        for b in boxes0:
            patch = Polygon(b)
            on = patch.intersection(full).area / patch.area
            low = on - patch.intersection(top).area / patch.area
            labels.append([idx, on, low])
        ret = np.column_stack([labels, layer.corners(rgb, g, boxes0)]).astype("f4")
    return levels, ret


def collect(part):
    if part not in ("train", "calibration"):
        raise ValueError("Not development data")
    rows = archive.data(part)
    for f, h in read(archive.OUT / (part + ".json"))["files"].items():
        if digest(Path(f)) != h:
            raise ValueError("Changed supervision")
    dest = WORK / (part + ".npz")
    if not dest.exists():
        results = [[], []]
        with ProcessPoolExecutor(4, initializer=fit.init) as pool:
            for i, ex in enumerate(pool.map(example, enumerate(rows), chunksize=18)):
                for store, v in zip(results, ex, strict=True):
                    if v is not None:
                        store.append(v)
                if i % 1500 == 0:
                    print(part, i, flush=True)
        np.savez(dest, level=np.vstack(results[0]), corner=np.vstack(results[1]))
    data = dict(np.load(dest))
    counts = {k: dict(n=len(a), buildings=len(set(a[:, 0]))) for k, a in data.items()}
    stamp = OUT / (part + ".json")
    save(stamp, dict(sha=digest(dest), source=source(), counts=counts))
    print(part, counts)


if __name__ == "__main__":
    collect("train")
    collect("calibration")
