"""Seal the new two-sided corner check on untouched, corner-damaged and side-damaged pairs."""

from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon

from .. import roof_visible_outline as predictor
from . import corner_visible_eaves as fit
from . import freeze_visible_eaves as first
from .collect_eave_shadow_join import archive, digest, read, save
from .reserve_visible_eaves import OUT, SEED, WORK

PRED = WORK / "corners.json"
LOCK = OUT / "corners-freeze.json"


def load():
    return predictor.Model(first.pixels.load(), first.bridge.load(), fit.load())


def run(x, rgb, model, y, j):
    g = x["metresPerPixel"]
    tested = []
    for k, p in [
        ("intact", y),
        ("corner", fit.erase(y, g, SEED + 62000 + j)),
        ("side", first.bridge.notch(y, g, SEED + 77000 + j)),
    ]:
        if k != "intact" and y.equals(p):
            continue
        q, why = model.predict(p, rgb, g)
        tested.append(
            dict(
                code=x["id"],
                tile=x["tile"],
                photo=x["image"],
                g=g,
                kind=k,
                reason=why,
                shapes=dict(before=first.dump(p), after=first.dump(q)),
            )
        )
    return tested


def local(model):
    rows = list(first.parent.local_inputs())
    for r in rows:
        q, why = model.predict(
            r["p"], r["rgb"], r["g"], frame=r["frame"], neighbours=first.neighbours(r, rows)
        )
        yield dict(
            code=r["code"],
            g=r["g"],
            kind="local",
            reason=why,
            shapes=dict(before=first.dump(r["p"]), after=first.dump(q)),
        )


def files():
    return {
        str(p): digest(p)
        for p in (
            PRED,
            Path(__file__),
            Path(predictor.__file__),
            fit.FIT,
            first.bridge.FIT,
            first.LOCK,
            fit.seal.LOCK,
        )
    }


def main():
    if (
        PRED.exists()
        or LOCK.exists()
        or fit.seal.roster() != read(fit.seal.LOCK)
        or read(first.LOCK)["files"] != first.signature()
    ):
        raise ValueError("Unverified or already frozen")
    model = load()
    cv2.setNumThreads(1)
    localrows = list(local(model))
    print("local", len(localrows))
    cases = []
    skip = []
    for j, row in enumerate(archive.data("audit")):
        x = row["input"]
        if j % 250 == 0:
            print("out-of-sample", j)
        y = Polygon(x["eave"]["ring"], x["eave"]["holes"])
        if not y.is_valid or y.is_empty:
            skip.append(x["id"])
            continue
        cases.extend(run(x, np.asarray(archive.bank.image(x)), model, y, j))
    save(PRED, dict(local=localrows, paired=cases, invalid=skip))
    save(LOCK, files())
    print("locked", digest(PRED))


if __name__ == "__main__":
    main()
