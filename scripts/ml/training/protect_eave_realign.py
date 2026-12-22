"""Learn a buffer from displaced *corners*, independent of the area-based action loss."""

from pathlib import Path

import numpy as np
import shapely

from . import combined_eave_realign as earlier
from . import freeze_eave_realign as side
from .reserve_eave_realign import OUT, WORK, check, data, digest, read, save, source

LOCK = OUT / "corners-lock.json"
FIT = OUT / "corner-protection.json"
PRED = WORK / "protected.json"
LIMIT = 0.35


def loss(p, q, y, g):
    # Include every survey vertex. Newly unsupported vertices matter even on a thin strip.
    points = shapely.points(shapely.get_coordinates(y.exterior)[:-1])
    prev = g * shapely.distance(points, p)
    new = g * shapely.distance(points, q)
    supported = prev <= LIMIT
    return dict(
        lost=int(np.sum(supported & (new > LIMIT))),
        peak=float(new[supported].max(initial=0)),
        removedM2=float((p - q).intersection(y).area * g * g),
    )


def protect(p, q, g, distance):
    if not np.isfinite([g, distance]).all() or g <= 0 or distance < 0:
        raise ValueError("Invalid scale or uncertainty")
    if p.equals(q):
        return p
    # A curved mask has no two independently located end points. Keep it as a review suggestion.
    if (q - p).area * g * g > 0.001 or len(p.exterior.coords) != len(q.exterior.coords):
        return p
    adjusted = p.intersection(q.buffer(distance / g, join_style="mitre", mitre_limit=2))
    if (
        adjusted.geom_type != "Polygon"
        or not adjusted.is_valid
        or adjusted.is_empty
        or len(p.interiors) != len(adjusted.interiors)
    ):
        return p
    if (p - adjusted).area * g * g < 0.25 or adjusted.area < 0.69 * p.area:
        return p
    return adjusted


def calibrate():
    models, cutoffs = side.trainer.load()
    import joblib

    raw = joblib.load(WORK / "calibration.joblib")
    records = data("calibration")
    labels = {r["input"]["id"]: r["input"]["eave"] for r in records}
    examples = [r for pair in raw for r in pair if r["kind"] == "overrun"]
    candidates = side.trainer.options(examples)
    side.trainer.predict(candidates, models)
    changes = []
    for r, z in zip(examples, candidates, strict=True):
        s = side.main_choice(r, z, cutoffs, [])
        if s["status"] != "repair":
            continue
        y = labels[r["code"]]
        changes.append(
            (
                r["p"],
                source.poly(s["shapes"]["protected"]),
                shapely.Polygon(y["ring"], y["holes"]),
                r["g"],
            )
        )
    if not changes:
        raise ValueError("No supported span for calibration")
    # Retain one extra native pixel of safety beyond the minimum with no lost corner.
    grid = []
    for j in range(17):
        losses = [loss(p, protect(p, q, g, j * g), y, g) for p, q, y, g in changes]
        grid.append(
            dict(
                pixels=j,
                corners=sum(v["lost"] for v in losses),
                worst=max(v["peak"] for v in losses),
                lostArea=sum(v["removedM2"] for v in losses),
            )
        )
    zero = next(v["pixels"] for v in grid if v["corners"] == 0)
    return dict(
        selectedPixels=zero + 1,
        n=len(changes),
        sweep=grid,
        source=digest(side.trainer.LOCK),
        code=digest(Path(__file__)),
    )


def apply(r, pixels):
    if r["kind"] == "upper":
        return r
    s = r["shapes"]
    p = source.poly(s["before"])
    q = source.poly(s["after"])
    out = protect(p, q, r["g"], pixels * r["g"]) if r["status"] == "verified side" else p
    return dict(r, shapes=dict(before=s["before"], joint=s["after"], after=source.dump(out)))


def signature():
    return {
        str(p): digest(p)
        for p in (
            earlier.LOCK,
            FIT,
            PRED,
            Path(__file__),
            Path(earlier.masks.grade.__file__),
            Path(earlier.masks.grade.scoring.__file__),
        )
    }


def run():
    check()
    if earlier.signature() != read(earlier.LOCK):
        raise ValueError("Predictions changed")
    meta = read(FIT)
    if meta["code"] != digest(Path(__file__)) or meta["source"] != digest(side.trainer.LOCK):
        raise ValueError("Stale buffer")
    return {
        k: [apply(t, meta["selectedPixels"]) for t in rows]
        for k, rows in read(earlier.PRED).items()
    }


if __name__ == "__main__":
    if not FIT.exists():
        save(FIT, calibrate())
    print("calibration", read(FIT)["n"], read(FIT)["selectedPixels"], read(FIT)["sweep"][:3])
    save(PRED, run())
    save(LOCK, signature())
    print("locked", digest(LOCK))
