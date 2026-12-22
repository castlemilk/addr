"""Calibrate the full-perimeter check, then seal all polygon outputs before scoring."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from shapely.geometry import mapping

from .. import roof_surface_repair as repair
from . import freeze_eave_realign as start
from . import judge_whole_eaves as grade
from . import level_eave_realign as fit
from .reserve_eave_realign import OUT, SEED, WORK, check, data, digest, read, save, source
from .sample_eave_realign import variants

CUT = OUT / "safety.json"
LOCK = OUT / "surfaces-lock.json"
PRED = WORK / "surfaces.json"


def image(x):
    path = Path(x["image"]["path"])
    if digest(path) != x["image"]["sha256"]:
        raise ValueError(path)
    with Image.open(path) as photo:
        return np.asarray(photo.convert("RGB"))


def process(job):
    r, (field, mat) = job
    p = source.poly(r["shapes"]["before"])
    g = r["g"]
    raw, q, z, stats = repair.propose(p, g, field, mat)
    top, lower = repair.split(p, g, field, mat)
    if not top.union(lower).symmetric_difference(p).area * g * g < 1.0e-5:
        raise ValueError("Lost surface pixels")
    return dict(
        code=r["code"],
        kind=r["kind"],
        g=g,
        image=r["image"],
        merit=z,
        stats=stats,
        lower=mapping(lower),
        shapes=dict(
            before=source.dump(p),
            suggestion=source.dump(q),
            raw=source.dump(raw),
            main=source.dump(top),
        ),
    )


def process_rows(model, rows):
    with ThreadPoolExecutor(5) as pool:
        for i in range(0, len(rows), 32):
            chunk = rows[i : i + 32]
            photos = pool.map(image, chunk)
            inputs = [
                (source.poly(r["shapes"]["before"]), a)
                for r, a in zip(chunk, photos, strict=True)
            ]
            hats = repair.predict(model, inputs)
            yield from pool.map(process, zip(chunk, hats, strict=True))


def calibrate(model):
    rows = data("calibration")
    parts = read(fit.SEAL)["groups"]["calibration"]
    inputs, targets = [], []
    for i in parts["indices"]:
        a = rows[i]
        x = a["input"]
        for kind, p, y in variants(a, i, "calibration"):
            inputs.append(
                dict(
                    code=x["id"],
                    kind=kind,
                    g=x["metresPerPixel"],
                    image=x["image"],
                    shapes={"before": source.dump(p)},
                )
            )
            targets.append(y)
    scores = []
    for v, y in zip(process_rows(model, inputs), targets, strict=True):
        if v["kind"] == "upper":
            continue
        p, q = [source.poly(v["shapes"][k]) for k in ("before", "suggestion")]
        old, new = [grade.measure(p, a, y, v["g"]) for a in [p, q]]
        scores.append(
            (
                v["kind"],
                v["merit"],
                new["falseCut"] or new["falseAdd"] or new["iou"] <= old["iou"],
                new["iou"] - old["iou"],
            )
        )
    # Every cut of an intact twin and every shape change applied to a pure shift is a failure.
    # Keep the strongest useful threshold with neither on calibration, then report all failures on replay.
    grid = []
    for t in range(5, 106, 5):
        selected = [r for r in scores if r[1] >= t / 100.0]
        grid.append(
            dict(
                threshold=t / 100,
                changes=len(selected),
                bad=sum(k != "overrun" or bad for k, _, bad, _ in selected),
                gain=round(sum(r[3] for r in selected), 6),
            )
        )
    safe = max((x for x in grid if not x["bad"]), key=lambda r: r["gain"])
    print("calibration", safe, grid[4])
    return dict(
        selected=safe,
        sweep=grid,
        n=len(scores),
        model=digest(fit.REPORT),
        code=digest(Path(__file__)),
        engine=digest(Path(repair.__file__)),
    )


def final(r, cut):
    result = dict(r)
    s = r["shapes"]
    result["shapes"] = dict(s, after=s["suggestion"] if r["merit"] >= cut else s["before"])
    if r["kind"] == "upper":
        result["shapes"] = dict(before=s["before"], main=s["main"])
    return result


def signature():
    return {
        str(f): digest(f)
        for f in [
            CUT,
            LOCK.parent / "lock.json",
            fit.REPORT,
            PRED,
            Path(__file__),
            Path(repair.__file__),
            Path(grade.__file__),
            Path(grade.scoring.__file__),
            Path(source.__file__),
        ]
    }


def main():
    check()
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    if start.signature() != read(start.LOCK):
        raise ValueError("Unverified locators")
    if PRED.exists() or LOCK.exists():
        raise FileExistsError(PRED)
    model = fit.load()
    if not CUT.exists():
        save(CUT, calibrate(model))
    meta = read(CUT)
    if (
        meta["model"] != digest(fit.REPORT)
        or meta["code"] != digest(Path(__file__))
        or meta["engine"] != digest(Path(repair.__file__))
    ):
        raise ValueError("Cutoff drift")
    original = read(start.PRED)
    output = {}
    for k, vals in original.items():
        output[k] = [final(r, meta["selected"]["threshold"]) for r in process_rows(model, vals)]
        print(k, len(output[k]))
    save(PRED, output)
    save(LOCK, signature())
    print("sealed", digest(LOCK))


if __name__ == "__main__":
    main()
