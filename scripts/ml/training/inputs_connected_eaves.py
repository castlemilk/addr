"""Paired locator defects. Each physical group and its variants remain together."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from shapely import Polygon
from shapely.affinity import translate
from shapely.geometry import shape

from .. import roof_connected_choices as model
from . import train_connected_eaves as trainer
from .freeze_visible_eaves import neighbours
from .reserve_connected_eaves import (
    OUT,
    SEED,
    WORK,
    archive,
    check,
    data,
    digest,
    parent,
    previous,
    read,
    save,
)

source = previous.source
META = OUT / "inputs.json"


def twist(p, g, rng):
    # Displace a shared junction, moving both incident edges. Mix with real filled-in steps.
    hull = p.convex_hull
    for _ in range(12):
        if rng.random() < 0.23 and 0.015 < 1 - p.area / hull.area < 0.25:
            q = hull
        else:
            a = np.array(p.exterior.coords[:-1])
            i = int(rng.integers(len(a)))
            j = (i + 1) % len(a)
            a[i] += rng.uniform(-2.4, 2.4, 2) / g
            if rng.random() < 0.6:
                a[j] += rng.uniform(-1.35, 1.35, 2) / g
            q = Polygon(a, p.interiors)
        if (
            q.is_valid
            and 0.73 < q.area / p.area < 1.31
            and q.hausdorff_distance(p) * g > 0.5
            and (q ^ p).area * g * g > 1
        ):
            return q
    return None


def indices(group):
    total = len(data(group))
    if group in ("unseen", "confirmation"):
        return list(range(total))
    if group not in ("train", "calibration"):
        raise ValueError(group)
    rng = np.random.default_rng(SEED)
    used = set(read(trainer.base.SEAL)["groups"][group]["indices"])
    return rng.permutation(sorted(set(range(total)) - used))[
        : 1050 if group == "train" else 425
    ].tolist()


def experiments(r, i, group):
    x = r["input"]
    p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
    if not p.is_valid or p.is_empty:
        return
    g = x["metresPerPixel"]
    rng = np.random.default_rng(
        SEED + 30000 * ["train", "calibration", "unseen", "confirmation"].index(group) + i
    )
    yield "intact", p, p
    d = twist(p, g, rng)
    if d is not None:
        yield "connected", d, p
    u = rng.uniform(-np.pi, np.pi)
    yield (
        "shift",
        translate(p, *(np.array([np.cos(u), np.sin(u)]) * rng.uniform(0.55, 1.8) / g)),
        p,
    )
    if r["reference"]["levelCount"] > 1:
        top = shape(r["reference"]["levels"][0]["outline"])
        if (
            top.geom_type == "Polygon"
            and top.is_valid
            and 0.36 < top.area / p.area < 0.98
            and (top - p).area * g * g < 0.1
        ):
            yield "upper", p, top


def local():
    native = list(source.local_inputs())
    for item, old in zip(native, read(parent.PRED)["local"], strict=True):
        if (
            item["code"] != old["code"]
            or digest(Path(item["photo"]["path"])) != item["photo"]["sha256"]
        ):
            raise ValueError("Wrong source")
        yield dict(
            item, p=source.poly(old["shapes"]["after"]), neighbours=list(neighbours(item, native))
        )


def records(group, subset):
    if group == "local":
        yield from local()
        return
    rows = data(group)
    for i in subset:
        x = rows[i]["input"]
        rgb = np.array(archive.bank.image(x))
        for name, p, _ in experiments(rows[i], i, group):
            if name == "upper":
                continue
            yield dict(
                code=x["id"], g=x["metresPerPixel"], photo=x["image"], p=p, kind=name, rgb=rgb
            )


def proposals(net, records, pool):
    from itertools import islice

    it = iter(records)
    pending = []
    while block := list(islice(it, 32)):
        prepared = [model.fit.network_inputs(r["p"], r.pop("rgb"), r["g"]) for r in block]
        inputs, meta = zip(*prepared, strict=True)
        fields = model.m.fields(net, inputs)
        jobs = list(zip(block, inputs, meta, fields, strict=True))
        if pool is None:
            yield from map(model.candidates, jobs)
        else:
            pending.append(list(pool.submit(model.candidates, job) for job in jobs))
            if len(pending) > 2:
                for task in pending.pop(0):
                    yield task.result()
    for batch in pending:
        for task in batch:
            yield task.result()


def signature():
    return {
        str(p): digest(p)
        for p in [
            trainer.FIT,
            Path(__file__),
            Path(model.__file__),
            Path(model.fit.__file__),
            parent.LOCK,
        ]
    }


def initialize():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def main():
    check()
    initialize()
    torch.set_num_threads(3)
    net = trainer.load()
    if META.exists():
        raise FileExistsError(META)
    summary = {}
    with ProcessPoolExecutor(5, initializer=initialize) as pool:
        for group in ("local", "train", "calibration", "unseen", "confirmation"):
            file = WORK / (group + ".joblib")
            stamp = file.with_suffix(".json")
            if stamp.exists():
                info = read(stamp)
                if signature() != info["source"] or digest(file) != info["sha"]:
                    raise ValueError("Partial cache changed")
                summary[group] = info
                continue
            subset = [] if group == "local" else indices(group)
            items = []
            for j, r in enumerate(proposals(net, records(group, subset), pool)):
                if j % 700 == 0:
                    print(group, j)
                items.append(r)
            joblib.dump(items, file, compress=1)
            summary[group] = dict(
                count=len(items), indices=subset, sha=digest(file), source=signature()
            )
            save(stamp, summary[group])
            print(group, len(items))
    save(META, summary)


if __name__ == "__main__":
    main()
