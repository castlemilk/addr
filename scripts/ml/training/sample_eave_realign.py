"""Build paired intact, displaced and overextended locators. Keep labels away from inference."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
from shapely import Polygon, affinity
from shapely.geometry import shape

from .. import roof_eave_realign as m
from . import train_eave_realign as trained
from .reserve_eave_realign import (
    OUT,
    SEED,
    WORK,
    archive,
    check,
    data,
    digest,
    previous,
    read,
    save,
    source,
)

SEAL = OUT / "sampling.json"


def setup():
    global models
    cv2.setNumThreads(1)
    models = trained.load()


def variants(row, j, group):
    x = row["input"]
    p = Polygon(x["eave"]["ring"], x["eave"]["holes"])
    if not p.is_valid or p.is_empty:
        return
    g = x["metresPerPixel"]
    # A photograph may have a small global offset from the survey. Simulate a displaced locator.
    rng = np.random.default_rng(
        SEED
        + j
        + {"train": 0, "calibration": 13000, "unseen": 26000, "confirmation": 39000}[group]
    )
    yield "intact", p, p
    tilt = affinity.translate(
        p, *((rng.uniform(0.45, 1.65) * np.array([np.cos(j), np.sin(j)])) / g)
    )
    yield "shift", tilt, p
    # Overrun a whole eave, varying the width at each end. Existing angles are retained.
    a = m.frame(p)
    for i in rng.permutation(len(a)):
        if m.norm(a[(i + 1) % len(a)] - a[i]) * g < 3.1:
            continue
        extra = rng.uniform(0.48, 2.80)
        q = m.move(p, g, i, extra, rng.uniform(-0.048, 0.048))
        if q is None or (p - q).area * g * g > 0.06 or q.area > p.area * 1.25:
            continue
        yield "overrun", q, p
        break
    ref = row["reference"]
    if len(ref.get("levels", [])) >= 2:
        top = shape(ref["levels"][0]["outline"])
        if (
            top.geom_type == "Polygon"
            and top.is_valid
            and 0.36 * p.area < top.area < 0.98 * p.area
            and (top - p).area * g * g < 0.10
        ):
            yield "upper", p, top


def collect(job):
    group, j, row = job
    x = row["input"]
    a = np.asarray(archive.bank.image(x))
    g = x["metresPerPixel"]
    results = []
    for tag, p, _y in variants(row, j, group):
        # Keep one shared scan for the full/upper comparison.
        if tag == "upper":
            edges = results[0]["edges"]
        else:
            edges = m.scan(p, a, g, models)
        results.append(
            dict(code=x["id"], tile=x["tile"], g=g, photo=x["image"], kind=tag, p=p, edges=edges)
        )
    return results


def make(group):
    rows = data(group)
    if group in ("train", "calibration"):
        # Include every available multi-level training building and a deterministic sample of the rest.
        rng = np.random.default_rng(SEED)
        quota = 960 if group == "train" else 415
        chosen = set(rng.permutation(len(rows))[:quota].tolist())
        chosen.update(j for j, row in enumerate(rows) if row["reference"]["levelCount"] > 1)
    else:
        chosen = set(range(len(rows)))
    output = WORK / (group + ".joblib")
    if output.exists():
        raise ValueError("Refuse to overwrite cache")
    results = []
    with ProcessPoolExecutor(5, initializer=setup) as pool:
        jobs = ((group, j, row) for j, row in enumerate(rows) if j in chosen)
        for k, batch in enumerate(pool.map(collect, jobs, chunksize=10)):
            if k % 200 == 0:
                print(group, k, len(chosen))
            results.append(batch)
    joblib.dump(results, output, compress=1)
    return dict(
        n=len(results),
        excluded=[
            rows[idx]["input"]["id"]
            for idx, v in zip(sorted(chosen), results, strict=True)
            if not v
        ],
        file=str(output),
        sha=digest(output),
        indices=sorted(chosen),
    )


def local():
    originals = read(previous.PRED)["local"]
    output = WORK / "local.joblib"
    setup()
    samples = []
    for row, base in zip(source.local_inputs(), originals, strict=True):
        if (
            row["code"] != base["code"]
            or digest(Path(row["photo"]["path"])) != row["photo"]["sha256"]
        ):
            raise ValueError("Stale local")
        p = source.poly(base["shapes"]["after"])
        edges = m.scan(p, row["rgb"], row["g"], models)
        samples.append(
            dict(
                code=row["code"],
                photo=row["photo"],
                p=p,
                g=row["g"],
                kind="local",
                edges=edges,
                frame=row["frame"],
                origin=row["origin"],
            )
        )
    joblib.dump(samples, output, compress=1)
    return dict(n=len(samples), file=str(output), sha=digest(output))


def main():
    check()
    if SEAL.exists():
        raise ValueError("Inputs already frozen")
    groups = {}
    for k in ["train", "calibration", "local", "unseen", "confirmation"]:
        groups[k] = local() if k == "local" else make(k)
        print(k, groups[k]["sha"], flush=True)
    save(
        SEAL,
        dict(
            groups=groups,
            files={str(p): digest(p) for p in [Path(m.__file__), Path(__file__), trained.META]},
        ),
    )


if __name__ == "__main__":
    main()
