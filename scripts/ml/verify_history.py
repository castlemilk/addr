"""Rebuild photo comparisons from the local PNGs, the register and public feature geometry.

The standard build has no dated evidence. For local checks the two stacks are
pinned intentionally. With --all, check every covered lot in both stacks.
Recompute overlaps, context labels, lighting exclusions and review points
with NumPy, Shapely and OpenCV.
"""

import argparse
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from io import BytesIO
from math import asinh, ceil, cos, pi, radians, tan
from pathlib import Path

import cv2
import numpy as np
import shapely
from PIL import Image
from shapely.geometry import shape

from .verify_property_api import get

STACKS = ("ae850f977bb18b12", "56f299a6cbcb3cc5")
SAMPLES = ("29785", "29790", "29545", "vicmap-addr-204422980")
DATES = ["2023-12-20", "2025-11-06"]
ZONES = ("lot", "roof", "canopy", "paving", "other")


def verified(path, checksum):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == checksum, path
    return data


class Pair:
    def __init__(self, name):
        folder = Path("data/roof-review-loop/multidate/stacks") / name
        report = json.loads((folder / "report.json").read_bytes())
        scene = Path("data/scenes") / report["scene_id"]
        self.photo = photo = json.loads((scene / "latest.json").read_bytes())
        assert report["source_image_sha256"] == photo["image_sha256"]
        verified(scene / (photo["image_sha256"] + ".png"), photo["image_sha256"])
        self.step = photo["pixel_to_meters"][0][0]
        self.origin = photo["centroid"]
        self.metres = 40075016.686 * cos(radians(self.origin["lat"]))

        def pixels(filename, mode):
            data = verified(folder / filename, report["assets"][filename]["sha256"])
            with Image.open(BytesIO(data)) as image:
                assert image.size == (photo["image_width"], photo["image_height"])
                return np.asarray(image.convert(mode), dtype=np.int32)

        entries = sorted((e for e in report["captures"] if e["status"] == "accepted"), key=lambda e: e["date"])
        assert [e["date"] for e in entries] == DATES
        self.radius = ceil(sum(e["registration"]["holdout_residual_px"] for e in entries))
        self.rgb = [pixels(f"aligned-{e['index']}.png", "RGB") for e in entries]
        self.shared = np.logical_and.reduce([pixels(f"valid-{e['index']}.png", "L") > 0 for e in entries])
        self.lit = self.shared.copy()
        for image in self.rgb:
            y = image @ np.array([299, 587, 114], dtype=np.int32)
            self.lit &= (50000 <= y) & (y <= 240000)
        a, b = self.rgb
        diff = (a - b)[self.lit]
        n = len(diff) // 2
        self.offset = np.partition(diff, n, axis=0)[n]

    def project(self, xy):
        dx = (xy[:, 0] - self.origin["lon"]) * self.metres / 360
        north = asinh(tan(radians(self.origin["lat"])))
        dy = (np.arcsinh(np.tan(np.deg2rad(xy[:, 1]))) - north) * self.metres / (2 * pi)
        return np.column_stack((dx, dy, np.ones(len(xy)))) @ self.photo["meters_to_pixel"]

    def sample(self, lot):
        polygon = shapely.transform(shape(lot), self.project)
        a, b, c, d = polygon.bounds
        h, w = self.lit.shape
        if c <= 0 or d <= 0 or a >= w or b >= h:
            return
        assert (c - a) * (d - b) < 4_000_000
        y, x = np.mgrid[int(np.floor(b)):ceil(d), int(np.floor(a)):ceil(c)]
        shapely.prepare(polygon)
        inside = shapely.contains_xy(polygon, x + .5, y + .5)
        visible = inside & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        shared = np.zeros_like(visible)
        lit = shared.copy()
        shared[visible] = self.shared[y[visible], x[visible]]
        if shared.any():
            lit[visible] = self.lit[y[visible], x[visible]]
            return inside, shared, lit, x, y

    def changes(self, x, y, lit):
        a, b = self.rgb
        h, w = self.lit.shape
        out = lit.copy()
        for dy in range(-self.radius, self.radius + 1):
            for dx in range(-self.radius, self.radius + 1):
                i, j = y[out], x[out]
                ny, nx = (i + dy).clip(0, h - 1), (j + dx).clip(0, w - 1)
                valid = self.lit[ny, nx]
                left = ((a[i, j] - b[ny, nx] - self.offset) ** 2).sum(axis=1)
                right = ((a[ny, nx] - b[i, j] - self.offset) ** 2).sum(axis=1)
                out[out] = ~valid | (np.minimum(left, right) >= 3 * 35 ** 2)
        return out


def contexts(key):
    for layer in ("roofs", "trees", "ground", "street"):
        offset = 0
        while offset is not None:
            page = get(f"/properties/{key}/layers/{layer}?limit=100&offset={offset}")
            for feature in page["features"]:
                geom = shape(feature["geometry"])
                if geom.geom_type != "Polygon":
                    continue
                kind = feature["properties"]["kind"]
                if layer == "roofs":
                    yield 1, geom
                elif kind == "tree":
                    yield 2, geom
                elif kind in ("path", "driveway", "crossing", "footpath", "paving"):
                    yield 3, geom
            offset = page["page"].get("nextOffset")


def check_areas(key, pair, sample, history):
    inside, shared, lit, x, y = sample
    m2 = pair.step ** 2
    assert [c["acquired"] for c in history["captures"]] == DATES
    assert abs(history["stepM"] - pair.step) < 1e-9
    assert abs(history["coveragePercent"] - 100 * shared.sum() / inside.sum()) < 1e-10
    assert [a["kind"] for a in history["areas"]] == list(ZONES)
    assert ("Partial" in str(history["warnings"])) == (inside.sum() > shared.sum())
    labels = np.full(lit.shape, 4, dtype=np.uint8)
    for code, geom in contexts(key):
        # A mapped edge can pass exactly through pixel centres. Include
        # these centres even after round-tripping through WGS84 doubles.
        polygon = shapely.transform(geom, pair.project)
        mask = shapely.contains_xy(polygon.buffer(1e-7), x + .5, y + .5)
        labels[mask] = np.minimum(labels[mask], code)
    changed = pair.changes(x, y, lit)
    components = []
    for n, row in enumerate(history["areas"]):
        if n == 0:
            mask = inside
        else:
            mask = inside & (labels == n)
            _, regions, stats, _ = cv2.connectedComponentsWithStats((changed & mask).astype("uint8"), connectivity=4)
            for i, size in enumerate(stats[1:, cv2.CC_STAT_AREA], 1):
                if size * m2 >= 4:
                    components.append((ZONES[n], size * m2, regions == i))
        for field, visible in (("sampledM2", inside), ("sharedM2", shared), ("litM2", lit)):
            expected = (mask & visible).sum() * m2
            assert abs(row[field] - expected) < .00501, (key, row, field, expected)
        assert ("flaggedM2" in row) == (row["litM2"] > 0), (key, row)
    for row in history["areas"]:
        expected = sum(size for kind, size, _ in components if row["kind"] in (kind, "lot"))
        assert abs(row.get("flaggedM2", 0) - expected) < .00501, (key, row, expected)
    assert len(history["spots"]) == len(components)
    for spot in history["spots"]:
        px, py = pair.project(np.array([[spot["lon"], spot["lat"]]]))[0]
        i, j = int(py) - y[0, 0], int(px) - x[0, 0]
        assert 0 <= i < x.shape[0] and 0 <= j < x.shape[1]
        assert abs(px % 1 - .5) + abs(py % 1 - .5) < 1e-5
        idx = next(k for k, (_, _, region) in enumerate(components) if region[i, j])
        kind, size, region = components.pop(idx)
        assert kind == spot["kind"] and abs(size - spot["areaM2"]) < .00501
        rows, cols = np.where(region)
        d = (rows - rows.mean()) ** 2 + (cols - cols.mean()) ** 2
        assert (i - rows.mean()) ** 2 + (j - cols.mean()) ** 2 <= d.min() + 1e-7
    print("Photo history", key, int(inside.sum()), int(shared.sum()), int(lit.sum()),
          [(p["kind"], p["areaM2"]) for p in history["spots"]], flush=True)


def read(key):
    return get(f"/properties/{key}?includeHistory=true")["history"]


def run(all_lots):
    assert read("30288")["unavailable"]
    if os.getenv("ADDR_EXPECT_STANDARD") == "1" or not read(SAMPLES[0])["captures"]:
        assert os.getenv("ADDR_EXPECT_HISTORY") != "1"
        for key in SAMPLES:
            assert read(key)["unavailable"]
        print("No dated comparison installed for photo fixtures")
        return

    cv2.setNumThreads(1)
    pairs = [Pair(stack) for stack in STACKS]
    response = get("/sites?minPhotoPercent=0&limit=150&overview=ids")
    info = response["photoArchive"]
    assert (info["coveredSites"], info["fullSites"], info["litSites"]) == (104, 55, 103)
    by_site = {r["key"]: r["photoCoverage"] for r in response["results"]}
    assert len(by_site) == len(response["matchedIds"]) == 104
    assert response["photoReviews"] == {}
    assert all(r["photoCoverage"]["coveragePercent"] ==
               response["photoPercent"][str(r["addresses"][0]["id"])] for r in response["results"])
    flagged = get("/sites?photoReview=flagged&limit=150&overview=ids")
    reviews = {s["key"]: s["photoCoverage"]["review"] for s in flagged["results"]}
    assert len(reviews) == len(flagged["matchedIds"]) == 7
    assert flagged["photoReviews"] == {
        str(row["addresses"][0]["id"]): reviews[row["key"]] for row in flagged["results"]
    }
    assert sum(len(r["spots"]) for r in reviews.values()) == 26
    assert all("review" not in c or c["review"] is None for c in by_site.values())
    for kind in ZONES[1:]:
        subset = get(f"/sites?photoReview={kind}&photoVersion={flagged['photoArchive']['version']}")
        assert {s["key"] for s in subset["results"]} == {
            k for k, r in reviews.items() if any(p["kind"] == kind for p in r["spots"])
        }
    counts = dict(lots=0, full=0, multiple=0, sampled=0, shared=0, lit=0, patches=0)
    checked = set()
    with closing(sqlite3.connect("file:data/property-register/analysis.sqlite?mode=ro", uri=True)) as db:
        for info, raw in db.execute("select info,lot from site"):
            site = json.loads(info)
            keys = [k for a in site["addresses"] for k in (str(a.get("local", {}).get("id")), a["uuid"])]
            fixture = next((k for k in SAMPLES if k in keys), None)
            if not fixture and not all_lots:
                continue
            lot = json.loads(raw)
            if lot["type"] != "Polygon":
                continue
            valid = [(p, s) for p in pairs if (s := p.sample(lot)) is not None]
            if not valid:
                continue
            pair, sample = max(valid, key=lambda item: item[1][1].sum() * item[0].step ** 2)
            key = fixture or site["addresses"][0]["uuid"]
            history = read(key)
            assert history["captures"], (key, history)
            check_areas(key, pair, sample, history)
            coverage = by_site.pop(site["key"])
            area = history["areas"][0]
            assert coverage["coveragePercent"] == history["coveragePercent"]
            assert coverage["captures"] == history["captures"]
            assert all(coverage[k] == area[k] for k in ("sampledM2", "litM2", "sharedM2")), (key, coverage, area)
            review = reviews.pop(site["key"], None)
            assert bool(history["spots"]) == bool(review), (key, history["spots"], review)
            if review:
                representative = site["addresses"][0]["uuid"]
                direct = history if representative == key else read(representative)
                assert review["addressUuid"] == representative and review["version"] == direct["version"]
                assert review["spots"] == direct["spots"]
                assert review["flaggedM2"] == direct["areas"][0]["flaggedM2"] == area["flaggedM2"]
            checked.add(key)
            counts["multiple"] += int(len(valid) > 1)
            counts["lots"] += 1
            counts["full"] += int(sample[0].sum() == sample[1].sum())
            counts["patches"] += len(history["spots"])
            for name, mask in zip(("sampled", "shared", "lit"), sample[:3], strict=True):
                counts[name] += int(mask.sum())
            if counts["lots"] % 20 == 0:
                print(counts, flush=True)
    assert checked.issuperset(SAMPLES)
    if all_lots:
        assert not by_site, list(by_site)[:2]
        assert not reviews and counts["patches"] == 26
    print("Verified photo history", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Check every supported registered site")
    run(parser.parse_args().all)
