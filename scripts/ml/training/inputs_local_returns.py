"""New Vicmap setback challenges, plus the frozen actual earlier footprint in its original frame."""

from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch
from shapely.geometry import shape

from .. import roof_connected_fit as fit
from . import endpoint_connected_eaves as parent
from . import inputs_connected_eaves as old
from . import train_local_returns as trainer
from .reserve_local_returns import OUT, SEED, WORK, check, digest, read, save

source = old.source
INPUT = OUT / "observations.json"
CACHE = WORK / "fields"
GROUPS = ("train", "calibration", "check", "local")


def cases(group):
    if group == "local":
        baseline = parent.merge()["local"]
        for x, r in zip(old.local(), baseline, strict=True):
            if x["code"] != r["code"] or x["g"] != r["g"] or x["photo"] != r["photo"]:
                raise ValueError("Previous run")
            yield dict(x, p=source.poly(r["shapes"]["after"]))
        return
    if group not in GROUPS:
        raise ValueError(group)
    rng = np.random.default_rng(SEED + GROUPS.index(group))
    for k, r, rgb, g in trainer.examples(group):
        p = shape(r["full"])
        moved = old.twist(p, g, rng)
        # Underlying photo is constant across these pairs. Never score these as fresh human marks.
        for tag, q in [("intact", p), ("filled", p.convex_hull), ("corner", moved)]:
            if q is not None and (tag == "intact" or not p.equals(q)):
                yield dict(code=k, kind=tag, p=q, rgb=rgb, g=g, photo=dict(sha256=r["sha"]))


def batch(net, rows):
    it = iter(rows)
    while items := list(islice(it, 24)):
        prepared = [fit.network_inputs(r["p"], r["rgb"], r["g"]) for r in items]
        fields = fit.m.fields(net, [z[0] for z in prepared])
        for r, ((image, prior), (_rot, mat, axes)), field in zip(
            items, prepared, fields, strict=True
        ):
            key = {k: r[k] for k in ("code", "g", "kind", "photo")}
            yield (
                dict(**key, p=source.dump(r["p"])),
                dict(image=image, prior=prior, matrix=mat, axes=axes, field=field),
            )


def init():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)


def build():
    init()
    check()
    net = trainer.load()
    CACHE.mkdir(exist_ok=True)
    groups = {}
    for name in GROUPS:
        groups[name] = []
        for idx, (info, fields) in enumerate(batch(net, cases(name))):
            f = CACHE / f"{name}-{idx}.npz"
            with f.open("xb") as stream:
                np.savez(stream, **fields)
            groups[name].append(dict(info, path=str(f), sha=digest(f)))
        print(name, len(groups[name]))
    save(
        INPUT,
        dict(
            groups=groups,
            files={
                str(f): digest(f)
                for f in [Path(__file__), trainer.FIT, Path(fit.__file__), parent.LOCK]
            },
        ),
    )


def load_case(row):
    f = Path(row["path"])
    if digest(f) != row["sha"]:
        raise ValueError(f)
    with np.load(f) as npz:
        return (source.poly(row["p"]), row["g"], dict(npz))


def observations():
    obs = read(INPUT)
    for f, h in obs["files"].items():
        if digest(Path(f)) != h:
            raise ValueError(f)
    return obs["groups"]


if __name__ == "__main__":
    build()
