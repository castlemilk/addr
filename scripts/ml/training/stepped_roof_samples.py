"""Prepare roof-disjoint RGB crops and sealed survey answers for the eave/step experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely import union_all
from shapely.affinity import affine_transform, translate
from shapely.geometry import Polygon

from ..small_roof_elbows import small_corners
from .heldout_valley_roofs import surveyed_valleys
from .small_eave_returns import digest, write
from .swiss_valley_labels import classify, verify
from .train_valleys import register_eaves

WORK = Path(".run/rear-returns-v2")
REPORT = Path("docs/mooroolbark-residential/stepped-eave-review")
BERN = Path(".run/roof-fold-refinement-v46")
SOURCES = Path("docs/mooroolbark-residential/roof-fold-refinement-v46")
SPLITS = {
    "train": (
        "east",
        ["2620-1197", "2620-1198", "2621-1197", "2621-1198", "2622-1198", "2622-1197", "2622-1199"],
    ),
    "validation": ("north", ["2616-1204", "2617-1204"]),
    "test": ("thun", ["2613-1177"]),
    "junctions": ("thun", ["2613-1177"]),
    "confirmation": ("thun", ["2613-1178"]),
}
G = 0.125


def seam_labels(tri):
    # Sample unique geometric edges, including both continuous intersections and
    # visible height discontinuities. Intersections are not inferred from RGB.
    edges = np.concatenate([tri[:, (i, (i + 1) % 3), :2] for i in range(3)])
    flip = (edges[:, 0, 0] > edges[:, 1, 0]) | (
        (edges[:, 0, 0] == edges[:, 1, 0]) & (edges[:, 0, 1] > edges[:, 1, 1])
    )
    edges[flip] = edges[flip, ::-1]
    edges = np.unique(edges, axis=0)
    length = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    edges = edges[(length >= 1.7) & (length < 42)]
    labels = classify(edges, tri) if len(edges) else []
    return [(p, int(y)) for p, y in zip(edges, labels, strict=True) if y >= 0]


def prepare(split):
    cv2.setNumThreads(1)
    region, tiles = SPLITS[split]
    manifest = (
        REPORT / "thun-sources.json" if region == "thun" else SOURCES / region / "source.json"
    )
    folder = WORK / "thun" if region == "thun" else BERN / region / "unseen"
    if split == "confirmation":
        manifest, folder = REPORT / "confirmation-sources.json", WORK / "confirm-source"
    spec = json.loads(manifest.read_bytes())
    dest = WORK / split
    dest.mkdir(parents=True, exist_ok=True)
    inputs, answers = [], {}
    caps = (80, 40) if split == "test" else ((44, 22) if split == "train" else (26, 14))
    if split == "confirmation":
        caps = (40, 24, 20)
    skip = set()
    if split == "junctions":
        skip = {row["id"] for row in json.loads((WORK / "test/inputs.json").read_bytes())}
        caps = (24, 24)
    for tile in tiles:
        photo = folder / (tile + ".tif")
        verify(photo, spec["tiles"][tile])
        rows = json.loads((folder / (tile + ".roofs.json")).read_bytes())
        counts = [0] * len(caps)
        with rasterio.open(photo) as src:
            assert src.width == src.height == 10000
            for uid, raw in sorted(
                rows, key=lambda item: hashlib.sha256(item[0].encode()).digest()
            ):
                if uid in skip:
                    continue
                tri = np.asarray(raw)
                if len(tri) > 240:
                    continue
                ring = union_all([Polygon(t[:, :2]) for t in tri])
                if ring.geom_type != "Polygon" or not ring.is_valid or not 45 < ring.area < 750:
                    continue
                xy = np.asarray(ring.exterior.coords)
                # Clean sub-decimetre digitising vertices before looking for eave returns.
                if not np.all((xy > 6) & (xy < 994)) or np.ptp(xy, axis=0).max() > 48:
                    continue
                bucket = int(not len(small_corners(ring, 1.0)))
                group = ["stepped", "control"][bucket]
                if split == "junctions":
                    if surveyed_valleys(tri):
                        bucket, group = 0, "surveyed valley"
                    elif any(y == 2 for _, y in seam_labels(tri)):
                        bucket, group = 1, "surveyed height step without a valley"
                    else:
                        continue
                if split == "confirmation":
                    if surveyed_valleys(tri):
                        bucket, group = 1, "surveyed valley"
                    elif any(y == 2 for _, y in seam_labels(tri)):
                        bucket, group = 2, "surveyed height step without a valley"
                    elif not bucket:
                        group = "stepped"
                    else:
                        continue
                if counts[bucket] >= caps[bucket]:
                    if all(n >= k for n, k in zip(counts, caps, strict=True)):
                        break
                    continue
                lo = np.floor((np.array([xy[:, 0].min(), 1000 - xy[:, 1].max()]) - 5) / G).astype(
                    int
                )
                hi = np.ceil((np.array([xy[:, 0].max(), 1000 - xy[:, 1].min()]) + 5) / G).astype(
                    int
                )
                size = hi - lo
                w = Window(*(lo * G * 10), *(size * G * 10))
                im = Image.fromarray(
                    np.moveaxis(
                        src.read(
                            (1, 2, 3),
                            window=w,
                            out_shape=(3, size[1], size[0]),
                            resampling=Resampling.average,
                        ),
                        0,
                        2,
                    )
                )
                poly = affine_transform(
                    ring, [1 / G, 0, 0, -1 / G, -lo[0] - 0.5, 1000 / G - lo[1] - 0.5]
                )
                dx, dy = register_eaves(im, poly, G)
                ref = translate(poly, dx, dy)

                def pixels(xys, origin=(dx - lo[0] - 0.5, dy + 1000 / G - lo[1] - 0.5)):
                    a = np.asarray(xys, float).reshape(-1, 2)
                    return (a * [1 / G, -1 / G] + origin).tolist()

                seed = ref.simplify(1.10 / G, preserve_topology=True)
                im.save(dest / (uid + ".png"))
                inputs.append(
                    dict(
                        id=uid,
                        tile=tile,
                        g=G,
                        ring=list(seed.exterior.coords),
                        holes=[list(h.coords) for h in seed.interiors],
                        photo=digest(dest / (uid + ".png")),
                    )
                )
                answers[uid] = dict(
                    ring=list(ref.exterior.coords),
                    holes=[list(h.coords) for h in ref.interiors],
                    valleys=[pixels(x) for x in surveyed_valleys(tri)],
                    seams=[(pixels(p), y) for p, y in seam_labels(tri)],
                    registrationM=[round(dx * G, 3), round(dy * G, 3)],
                    group=group,
                )
                counts[bucket] += 1
        print(split, tile, counts, flush=True)
    write(dest / "inputs.json", inputs)
    write(dest / "answers.json", answers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    prepare(parser.parse_args().split)
