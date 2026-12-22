"""Freeze local and paired obstruction predictions before any score join."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely import Polygon
from shapely.affinity import translate

from .. import roof_visible_recovery as engine
from . import bridge_visible_eaves as bridge
from . import learn_visible_eaves as pixels
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_visible_eaves import OUT, SEED, SPLIT, WORK, check, noisy, parent

PRED = WORK / "frozen.json"
LOCK = OUT / "freeze.json"
dump = parent.dump
poly = parent.poly


def neighbours(row, rows):
    for other in rows:
        if row is other:
            continue
        delta = np.array(other["origin"]) - row["origin"]
        if abs(delta).max() <= max(
            row["rgb"].shape + other["rgb"].shape
        ) and parent.repair.same_grid(row, other):
            yield translate(other["p"], *delta)


def predict(r, u, models, others=(), test="local"):
    p, g = r["p"], r["g"]
    z = engine.recover(p, u, r["rgb"], g, *models, frame=r.get("frame"), neighbours=others)
    return dict(
        code=r["code"],
        g=g,
        photo=r["photo"],
        kind=test,
        review=z.review,
        frame=dump(r["frame"]) if "frame" in r else None,
        shapes={k: dump(a) for k, a in dict(before=p, trial=z.trial, inside=z.inside).items()},
        full={
            k: dump(a)
            for k, a in dict(before=u, geometry=z.geometry, fitted=z.fitted, wide=z.wide).items()
        },
    )


def local(models):
    inputs = list(parent.local_inputs())
    for r, prev in zip(inputs, read(noisy.DATA)["local"], strict=True):
        if (
            r["code"] != prev["code"]
            or not r["p"].equals(poly(prev["shapes"]["before"]))
            or digest(Path(r["photo"]["path"])) != r["photo"]["sha256"]
        ):
            raise ValueError("Different local input")
        yield predict(r, poly(prev["shapes"]["protected"]), models, neighbours(r, inputs))


def confirmation(models):
    for j, item in enumerate(archive.data("confirmation")):
        x = item["input"]
        g = x["metresPerPixel"]
        y = Polygon(x["eave"]["ring"], x["eave"]["holes"])
        if y.is_empty or not y.is_valid:
            yield {"skip": x["id"], "reason": "invalid source"}
            continue
        rgb = np.asarray(archive.bank.image(x))
        p = bridge.notch(y, g, SEED + 31000 + j)
        if j % 100 == 0:
            print("paired confirmation", j)
        r = dict(code=x["id"], photo=x["image"], g=g, rgb=rgb)
        for subject, tag in [(p, "damage" if not y.equals(p) else "unmodified"), (y, "intact")]:
            yield predict(dict(r, p=subject), subject, models, test=tag)


def repeat(models):
    src = {r["code"]: r for r in read(noisy.trial.DATA)["survey"][::2]}
    for j, x in enumerate(read(noisy.DATA)["noisy"]):
        if j % 100 == 0:
            print("noisy frame", j)
        r = src[x["code"]]
        if digest(Path(r["photo"]["path"])) != r["photo"]["sha256"]:
            raise ValueError("Photo changed")
        with Image.open(r["photo"]["path"]) as f:
            rgb = np.asarray(f.convert("RGB"))
        yield predict(
            dict(r, rgb=rgb, p=poly(x["shapes"]["before"]), frame=poly(r["frame"])),
            poly(x["shapes"]["protected"]),
            models,
            test="replay",
        )


def signature():
    return {
        str(p): digest(p)
        for p in (
            PRED,
            Path(__file__),
            Path(engine.__file__),
            Path(engine.lines.__file__),
            Path(engine.gaps.__file__),
            Path(parent.__file__),
            noisy.trial.DATA,
            SPLIT,
            pixels.FIT,
            bridge.FIT,
        )
    }


def main():
    check()
    if LOCK.exists() or PRED.exists():
        raise ValueError("Already frozen")
    cv2.setNumThreads(1)
    models = pixels.load(), bridge.load()
    rows = list(local(models))
    print("local", len(rows))
    pairs = list(confirmation(models))
    replay = list(repeat(models))
    save(PRED, dict(local=rows, pairs=pairs, replay=replay))
    save(LOCK, dict(files=signature()))
    print("sealed", digest(PRED))


if __name__ == "__main__":
    main()
