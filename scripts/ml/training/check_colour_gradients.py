"""Check photographic suggestions with a different signal at the original resolution."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window
from scipy.ndimage import gaussian_filter, map_coordinates
from shapely import Polygon

from .lower_section_neighbours import locations
from .predict_shadow_eaves import write
from .section_rank_data import OUT, TESTS, bank, digest, read


def native(src, photo, meta):
    xy = np.asarray(meta["mesh"])[:, :, :2] * [1, -1] + [0, 1000]
    lo = np.floor((xy.min((0, 1)) - 5) / 0.125)
    hi = np.ceil((xy.max((0, 1)) + 5) / 0.125)
    w, h = map(int, hi - lo)
    crop = Window(*(lo * 1.25), w * 1.25, h * 1.25)
    aligned = np.moveaxis(
        src.read((1, 2, 3), window=crop, out_shape=(3, h, w), resampling=Resampling.average), 0, 2
    )
    with Image.open(photo) as f:
        if not np.array_equal(aligned, np.asarray(f)):
            raise ValueError("Different aerial")
    offset = np.maximum(0, np.floor(lo * 1.25) - 5)
    win = Window(*offset, int(w * 1.25 + 12), int(h * 1.25 + 12))
    rgb = src.read((1, 2, 3), window=win)
    return rgb.mean(0), (lo + 0.5) * 1.25 - offset - 0.5


def support(lum, ends, shift):
    a, b = ends
    u = (b - a) / np.linalg.norm(b - a)
    normal = u[::-1] * [1, -1]
    d = np.arange(-15, 16) * 0.10
    coords = np.linspace(a, b, 101)[5:-5, None] + normal * d[:, None] * 10
    grad = sum(
        gaussian_filter(lum, 0.75, order=k) * m
        for k, m in zip(((0, 1), (1, 0)), normal, strict=True)
    )
    strength = map_coordinates(abs(grad), coords.transpose(2, 0, 1)[::-1], order=1)
    distance = d[strength.argmax(1)]

    def stats(pos):
        delta = abs(distance - pos)
        return dict(medianM=float(np.median(delta)), within20cm=int(np.sum(delta <= 0.2000001)))

    return dict(samples=len(distance), before=stats(0), after=stats(shift))


def run():
    maps = locations()
    groups = read(OUT / "photo.json")["groups"]
    checks = []
    skipped = []
    for g in TESTS:
        photos = read(bank.WORK / (g + "-images.json"))["photos"]
        tiles = defaultdict(list)
        for row in groups[g]:
            if any(r["shiftM"] for r in row["edges"]):
                tiles[photos[row["uid"]]["tile"]].append(row)
        for tile, rows in tiles.items():
            srcpath = maps[tile][0].with_name(tile + ".tif")
            if not srcpath.exists():
                skipped.extend(r["uid"] for r in rows)
                continue
            with rasterio.open(srcpath) as src:
                if src.res != (0.1, 0.1):
                    skipped.extend(r["uid"] for r in rows)
                    continue
                answers = {}
                for r in rows:
                    uid = r["uid"]
                    photo = Path(photos[uid]["path"])
                    path = photo.parent / "answers.json"
                    if path not in answers:
                        answers[path] = read(path)
                    light, offset = native(src, photo, answers[path][uid])
                    for v in r["edges"]:
                        if not v["shiftM"]:
                            continue
                        # The tracer works in counter-clockwise vertex order.
                        orig = Polygon(r["original"])
                        ring = np.array(orig.exterior.coords[:-1])
                        if not orig.exterior.is_ccw:
                            ring = ring[::-1]
                        points = ring[[v["index"], (v["index"] + 1) % len(ring)]]
                        assert (
                            abs(np.linalg.norm(points[1] - points[0]) * 0.125 - v["lengthM"]) < 1e-5
                        )
                        points = points * 1.25 + offset
                        stats = support(light, points, v["shiftM"])
                        checks.append(
                            dict(
                                uid=uid,
                                group=g,
                                key=r["key"],
                                edge=v["index"],
                                shiftM=v["shiftM"],
                                **stats,
                            )
                        )
    total = sum(r["samples"] for r in checks)
    summary = {k: sum(r[k]["within20cm"] for r in checks) for k in ("before", "after")}
    print(len(checks), total, summary, "skipped", len(skipped))
    write(
        OUT / "gradients.json",
        dict(
            photo=digest(OUT / "photo.json"),
            code=digest(Path(__file__)),
            rows=checks,
            samples=total,
            within20cm=summary,
            skipped=skipped,
        ),
    )


if __name__ == "__main__":
    run()
