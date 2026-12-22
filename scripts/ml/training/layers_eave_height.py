"""Independent level forecast on identical supplied footprints, old and new side by side."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely import Polygon

from . import rank_eave_height as model
from .reserve_eave_height import (
    CACHE,
    GROUPS,
    OUT,
    SPLIT,
    WORK,
    bank,
    digest,
    prior,
    read,
    save,
    verify,
)

FORECAST = WORK / "levels.json"
LOCK = OUT / "levels-lock.json"
BATCHES = (*prior.SETS, *prior.REPLAY, *GROUPS)


def sources(name):
    if name in GROUPS:
        source = GROUPS[name]
        rows, roster = source.rows() if name == "holdout" else source.inputs()
        if roster != read(source.MANIFEST)["cases"]:
            raise ValueError("Archive was reordered")
        return rows
    return [r["input"] for r in prior.inputs(name)]


def task(job):
    x, old = job

    if old is None:
        _, old = prior.one((x, None))
    if x["id"] != old["code"] or old["sha"] != x["image"]["sha256"]:
        raise ValueError("Photo or building mismatch")
    p = Polygon(old["before"], old["holes"])
    if "full" in old:
        raise ValueError("Expected intact projection")
    frame = old["frame"]["state"]
    rgb = np.asarray(bank.image(x))
    if p.is_valid and p.interiors and frame == "unavailable":
        shell = prior.visible_shell(p)
        if shell is not None:
            frame = prior.engine.check_frame(shell, rgb, old["g"])["state"]
    active = frame == "local" and not p.is_empty and p.is_valid
    a = old.get("layers", {})
    b = model.choose(p, rgb, old["g"], a, active)
    return dict(
        code=old["code"],
        sha=old["sha"],
        g=old["g"],
        frame=frame,
        before=a if a.get("status") == "split" else {},
        after=b,
    )


def signature():
    if read(SPLIT) != verify():
        raise ValueError("Wrong input group")
    stages = [
        Path(__file__),
        Path(__file__).with_name("assess_eave_height.py"),
        Path(model.__file__),
        Path(model.train.__file__),
        Path(model.model.__file__),
        Path(prior.__file__),
        Path(prior.engine.__file__),
        CACHE / "stable.json",
        OUT / "weights.json",
        OUT / "calibration-check.json",
        FORECAST,
        SPLIT,
    ]
    return {str(f.resolve().relative_to(Path.cwd())): digest(f) for f in stages}


def main():
    model.init()
    base = read(CACHE / "stable.json")
    store = {}
    with ProcessPoolExecutor(4, initializer=model.init) as pool:
        for name in BATCHES:
            rows = sources(name)
            orig = [v for _, v in base[name]] if name in base else [None] * len(rows)
            store[name] = list(pool.map(task, zip(rows, orig, strict=True), chunksize=12))
            print(name, len(rows), flush=True)
    save(FORECAST, store)
    save(LOCK, signature())
    print(digest(LOCK))


if __name__ == "__main__":
    main()
