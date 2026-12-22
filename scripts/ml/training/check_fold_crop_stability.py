"""Isolate candidate dependence on image framing with equal roof pixels and a fixed native margin."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from shapely.affinity import translate
from shapely.geometry import Polygon

from .. import roof_line_continuity as model
from .. import scene_roof_network as network
from ..scene_training import atomic_json
from .continuity_cases import cases
from .evaluate_roof_crests import marks, read
from .measure_line_continuity import compare, totals
from .prepare_roof_crests import jobs
from .train_line_continuity import REPORT


def crop(photo, roof, g, margin):
    low = np.maximum(0, np.floor(np.array(roof.bounds[:2]) - margin / g)).astype(int)
    high = np.minimum(photo.size, np.ceil(np.array(roof.bounds[2:]) + margin / g) + 1).astype(int)

    def local(ring):
        return np.round(np.asarray(ring.coords) - low, 6)

    outline = Polygon(local(roof.exterior), [local(r) for r in roof.interiors])
    return photo.crop((*low, *high)), outline, low


def move(drawing, offset):
    def shifted(layer):
        return {
            **layer,
            "lines": [
                {**r, "points": (np.asarray(r["points"]) + offset).tolist()} for r in layer["lines"]
            ],
            "apexes": [
                {**r, "point": (np.asarray(r["point"]) + offset).tolist()} for r in layer["apexes"]
            ],
        }

    return {**shifted(drawing), "reviewCrests": shifted(drawing["reviewCrests"])}


def collar(photo, roof, g):
    im, outline, off = crop(photo, roof, g, 2.0)
    return move(model.predict(im, outline, g), off)


def same_shapes(first, second, field, coord):
    kinds = {r.get("kind", "apex") for layer in (first, second) for r in layer[field]}
    for kind in kinds:

        def shapes(layer, kind=kind):
            return np.array(
                [r[coord] for r in layer[field] if r.get("kind", "apex") == kind]
            ).reshape(-1, 2 if coord == "points" else 1, 2)

        a, b = shapes(first), shapes(second)
        if len(a) != len(b):
            return False
        direct = np.abs(a[:, None] - b).max(axis=(2, 3))
        reversed_ends = np.abs(a[:, None] - b[:, ::-1]).max(axis=(2, 3))
        distance = np.minimum(direct, reversed_ends)
        i, j = linear_sum_assignment(distance)
        if (distance[i, j] > 0.001).any():
            return False
    return True


def equal(a, b):
    return all(
        same_shapes(x, y, field, coord)
        for x, y in ((a, b), (a["reviewCrests"], b["reviewCrests"]))
        for field, coord in (("lines", "points"), ("apexes", "point"))
    )


def area(job):
    cv2.setNumThreads(1)
    rows = []
    for uid, im, roof, g, refs, cls in cases(job):
        if (
            int.from_bytes(hashlib.sha256(uid.encode()).digest()[:4], "big") % 16
            or not roof.is_valid
        ):
            continue
        native = model.predict(im, roof, g)
        other, outline, off = crop(im, roof, g, 5.0)
        shifted = move(model.predict(other, outline, g), off)
        fixed = collar(im, roof, g)
        fixed_shifted = move(collar(other, outline, g), off)
        rows.append(
            dict(
                id=uid,
                rawRepeat=equal(native, shifted),
                collarRepeat=equal(fixed, fixed_shifted),
                **compare(refs, native, fixed, g, cls is None, cls),
            )
        )
    return rows


def run(workers):
    with ProcessPoolExecutor(workers) as p:
        rows = [r for group in p.map(area, jobs("validation")) for r in group]
    result = read(REPORT / "cambridge.json")
    folder = REPORT.parent
    case = read(folder / "cambridge-hips/detector-input.json")
    archive = read(folder / "cambridge-network/historical-marks.json")
    refs = {k: marks(archive["lines"], k) for k in model.KINDS}
    with Image.open(folder / "cambridge-hips/original.png") as source:
        im = source.convert("RGB")
    poly = Polygon(case["eave"]["ring"], case["eave"]["holes"])
    g = case["gsd"]
    tested = collar(im, poly, g)
    saved = result["savedScene"]
    directory = Path("data/scenes") / saved["scene"]
    scene = read(directory / "latest.json")
    original = network.read_source(directory, scene)
    x, y, *_ = case["sourceCrop"]
    full_poly = translate(poly, xoff=x, yoff=y)
    full = collar(original, full_poly, g)
    live = next(o for o in scene["objects"] if o["id"] == saved["object"])
    live_poly = Polygon(live["ring"], live.get("holes") or [])
    registered_refs = {
        k: (np.array(p).reshape(-1, 2, 2) + [x, y]).tolist() for k, p in refs.items()
    }
    atomic_json(
        REPORT / "crop-stability.json",
        dict(
            registrationSha256=result["registrationSha256"],
            marginM=2,
            pairedMarginM=5,
            validationRoofs=len(rows),
            validationIds=[r["id"] for r in rows],
            rawIdentical=sum(r["rawRepeat"] for r in rows),
            collarIdentical=sum(r["collarRepeat"] for r in rows),
            validation=totals(rows),
            cambridgeSameGeometry=equal(move(tested, [x, y]), full),
            cambridgeArchived=compare(refs, result["after"], tested, g, False, None),
            cambridgeLive=compare(
                registered_refs, saved["after"], collar(original, live_poly, g), g, False, None
            ),
        ),
    )
    print(len(rows), "paired validation roofs checked")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=5)
    run(ap.parse_args().workers)
