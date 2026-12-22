"""Freeze the RGB and footprint trial before comparing with surveyed roof levels."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .. import roof_shadow_eaves as model
from . import evaluate_layered_pitches as previous
from .validate_valley_geographies import compact, digest, read, write

OUT = Path("docs/mooroolbark-residential/shadow-eaves")
WORK = Path(".run/shadow-eaves")
SEAL = OUT / "drawings.json"
SOURCE = previous.OUT / "cases.jsonl.gz"


def version():
    return dict(
        inference=digest(Path(model.__file__)),
        script=digest(Path(__file__)),
        parent=previous.version(),
        reference=digest(SOURCE),
    )


def brightness(photo, shape):
    gray = np.asarray(photo.convert("L"))
    mask = np.zeros_like(gray)
    cv2.fillPoly(mask, [np.rint(shape.exterior.coords).astype(np.int32)], 1)
    for hole in shape.interiors:
        cv2.fillPoly(mask, [np.rint(hole.coords).astype(np.int32)], 0)
    values = gray[mask > 0]
    if not len(values):
        return {}
    low, med, high = np.percentile(values, [20, 50, 80])
    return dict(dark=bool(med <= 80), contrast=bool(low <= 80 and high - low >= 45))


def predict(task):
    part, r, sha = task
    uid = r["id"]
    before_file = previous.PRED / (uid + ".json")
    if digest(before_file) != sha:
        raise ValueError("Changed prior record")
    old = read(before_file)
    b, photo, shape, g = previous.prepare(part, r)
    parent = model.parent.apply(b, photo, shape, g)
    if compact(parent) != old["after"] or old["sha"] != r["image"]["sha256"]:
        raise ValueError("Parent mismatch " + uid)
    summary = dict(
        **brightness(photo, shape), batch=part, active=model.eligible(parent, shape, g), prior=sha
    )
    h = model.apply(parent, photo, shape, g)
    if h is not parent:
        if uid in previous.study.PROTECT:
            raise ValueError("Protection failed")
        shell = Polygon(h["eaveKeypoints"]["ring"])
        faces = [Polygon(q["ring"], q["holes"]) for q in h["roofFaces"]]
        if (
            len(faces) != 4
            or any(len(v["faces"]) != 2 for v in h["lines"])
            or abs(shell.area - sum(p.area for p in faces)) > 1e-5
            or shell.symmetric_difference(unary_union(faces)).area > 1e-5
        ):
            raise ValueError("Invalid segmentation")
        path = OUT / "proposals" / (uid + ".json")
        write(path, dict(id=uid, source=old["sha"], g=g, before=parent, after=h))
        summary["proposal"] = digest(path)
    return uid, summary


def run():
    stamp = version()
    jobs = []
    for new in [True, False]:
        old = read(previous.seal(new))
        if old["version"] != stamp["parent"]:
            raise ValueError("Changed parent")
        jobs.extend(
            (part, r, old["files"][r["id"]])
            for part, rows in previous.datasets(new).items()
            for r in rows
        )
    records = {}
    with ProcessPoolExecutor(4, initializer=previous.study.initialise_runtime) as pool:
        for i, (key, value) in enumerate(pool.map(predict, jobs, chunksize=5), 1):
            records[key] = value
            if "proposal" in value:
                print(key, "proposal", flush=True)
            if i % 400 == 0:
                print(i, "drawings", flush=True)
    if len(records) != len(jobs) or version() != stamp:
        raise ValueError("Changed roster or code")
    write(SEAL, dict(version=stamp, roofs=records))
    print(len(records), "sealed", flush=True)


if __name__ == "__main__":
    run()
