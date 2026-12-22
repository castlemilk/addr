"""Additional roof components from unused, training-only multi-surface buildings."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import area, intersection, polygons, union_all
from shapely.geometry import shape

from .collect_lower_sections import GROUPS, WORK, digest, image, read, roof, roster, segments, write


def items():
    # Building IDs, image hashes and tiles are each checked independently.
    known = set()
    photos = set()
    reserved = set()
    for g in GROUPS:
        for _, s in roster(g):
            r = s["input"]
            known.add(r["id"])
            photos.add(r["image"]["sha256"])
            if g != "train":
                reserved.add(r["tile"])
    src = read(WORK / "train-images.json")["photos"]
    folders = {
        Path(v["path"]).parent
        for v in src.values()
        if Path(v["path"]).parts[1] in ("eave-choice", "eave-junctions")
    }
    for f in sorted(folders):
        if f.parent.name != "train":
            raise ValueError("Unexpected usage")
        for r, q in zip(read(f / "inputs.json"), read(f / "labels.json"), strict=True):
            if (
                q["usage"] != "train"
                or r["id"] != q["id"]
                or q["photo"] != r["image"]["sha256"]
                or r["tile"] in reserved
            ):
                raise ValueError("Wrong source")
            if q["id"] in known or q["photo"] in photos or len(q["levels"]) < 2:
                continue
            known.add(q["id"])
            photos.add(q["photo"])
            yield r, q


def attach(job):
    cv2.setNumThreads(1)
    r, q = job
    g = r["metresPerPixel"]
    rings = [shape(v["outline"]).buffer(0) for v in q["levels"]]
    full = union_all(rings)
    if full.geom_type != "Polygon" or full.interiors or not full.is_valid:
        return
    # Start on the largest connected component by projected area. Never span a courtyard.
    p = max(rings, key=lambda z: z.area).simplify(0.12 / g)
    if p.geom_type != "Polygon" or p.interiors or p.area < full.area * 0.48 or p.area * g * g < 30:
        return
    missing = full.difference(p)
    if missing.area * g * g < 12:
        return
    rgb = np.asarray(image(r))
    ls = segments(rgb, g)
    data = []
    for i, poly in enumerate((p, full.simplify(0.12 / g))):
        offers = roof.offers(poly, rgb, g, ls)
        if not offers:
            continue
        x = roof.features(rgb, g, offers, ls)
        pieces = polygons([c[1] for c in offers])
        hit = area(intersection(pieces, missing)) if i == 0 else np.zeros(len(x))
        data.append(
            (x, np.column_stack([hit / area(pieces), hit / missing.area, np.full(len(x), i)]))
        )
    if data:
        return (
            r["id"],
            r["tile"],
            q["photo"],
            np.vstack([a for a, b in data]),
            np.vstack([b for a, b in data]),
        )


def collect():
    records = []
    xs = []
    ys = []
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(attach, list(items()), chunksize=12):
            if result is None:
                continue
            uid, tile, photo, x, y = result
            records.append(dict(uid=uid, tile=tile, photo=photo, count=len(x)))
            xs.append(x)
            ys.append(y)
    path = WORK / "additional.npz"
    np.savez(path, x=np.vstack(xs), y=np.vstack(ys))
    write(
        WORK / "additional.json",
        dict(
            sha=digest(path),
            source=digest(Path(__file__)),
            data=records,
            features=digest(Path(roof.__file__)),
        ),
    )
    p, r, _ = np.vstack(ys).T
    print(len(records), len(p), sum((p >= 0.65) & (r >= 0.65)))


if __name__ == "__main__":
    collect()
