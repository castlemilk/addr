"""Unlabelled profiles for natural proposals. Survey-anchored augmentation is fit only."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely import Polygon, from_wkt, get_parts

from .. import roof_contact_profiles as profiles
from .. import roof_surface_components as detector
from ..roof_return_fit import rectangle
from .baseline_cover_contact import photo
from .reserve_cover_contact import CACHE, NAME, OUT, bank, data, jobs, parent, read, write

G = data.G


def augment(j, p, ref, rgb, z, uid, near):
    if j[0] != "fit":
        raise ValueError("Only augment training roofs")
    # Project a real withheld component onto the main wall. Perturb the two
    # returns and eave so the classifier cannot rely on perfect survey corners.
    points = detector.runs.wall.axes(p)
    miss = ref.difference(p)
    if miss.area * G * G < 15:
        return []
    rng = np.random.default_rng(int(uid[3:11], 16))
    rows = []
    for piece in get_parts(miss):
        if piece.geom_type != "Polygon" or piece.area * G * G < 12:
            continue
        for edge, (a, b) in enumerate(zip(points, np.roll(points, -1, axis=0), strict=True)):
            span = np.linalg.norm(b - a) * G
            if span < 2.5:
                continue
            u = (b - a) * G / span
            v = u[::-1] * [1, -1]
            along, outward = (np.array(piece.exterior.coords) - a).dot(np.stack([u, v]).T).T * G
            lo, hi, d = along.min(), along.max(), outward.max()
            if abs(outward.min()) > 0.25 or min(hi - lo, d) < 2 or min(hi, span) - max(0, lo) < 2:
                continue
            for offsets in rng.uniform(-0.46, 0.46, (2, 3)):
                box = rectangle(a, u, v, np.asarray([lo, hi, d]) + offsets, G)
                if np.min(np.minimum(box, np.array(z.shape[::-1]) - 1 - box)) * G < 2:
                    continue
                area = Polygon(box)
                common = area.intersection(miss).area
                if (
                    common < 0.7 * max(area.area, miss.area)
                    or area.intersection(p).area > 0.02 * area.area
                ):
                    continue
                if any(area.intersects(o) for o in near):
                    continue
                q = dict(part=box.tolist(), edge=edge)
                _, height = profiles.edge.strips(p, rgb, z, G, q)
                step = float(np.median(height[3, :, :6].mean(1) - height[3, :, -6:].mean(1)))
                if step < 0.6:
                    continue
                rows.append(
                    dict(
                        x=profiles.features(p, rgb, z, G, q),
                        part=q["part"],
                        step=step,
                        precision=common / area.area,
                        recall=common / miss.area,
                    )
                )
    return rows


def path(j):
    return CACHE / ("contact-" + j[1] + ".json")


def stamp(j):
    return [bank.digest(Path(m)) for m in (profiles.__file__, __file__, bank.path(j))] + [
        j[2][1],
        j[2][2] if j[0] == "fit" else None,
        j[-1].get("sha256"),
    ]


def load(j):
    raw = read(path(j))
    if raw["stamp"] != stamp(j):
        raise ValueError("Stale profiles")
    return raw["rows"]


def collect(j):
    cv2.setNumThreads(1)
    if path(j).exists():
        return len(load(j))
    src, near, folder = data.inputs(j)
    labels = data.prev.labels(j[1], j[2]) if j[0] == "fit" else None
    surface = data.raster(j[-1]) if "path" in j[-1] else None
    rows = []
    for i, (a, b, s) in enumerate(zip(src, bank.load(j), data.collected(j), strict=True)):
        uid = a["uid"]
        if uid != b["uid"] or uid != s["uid"] or a["sha"] != b["sha"]:
            raise ValueError("Wrong crop")
        row = dict(uid=uid, x=[], extra=[])
        rows.append(row)
        extra = (
            labels is not None
            and labels[i]["kind"] == "level"
            and surface is not None
            and "origin" in s
        )
        if not b["parts"] and not extra:
            continue
        p = from_wkt(a["p"])
        rgb = photo(a, folder)
        z = detector.runs.wall.grid(rgb, G, surface, s["origin"], 0.5)
        if z is None and not b["parts"]:
            continue
        grid, shift = detector.register(p, z, G)
        for q in b["parts"]:
            if shift.tolist() != q["shift"]:
                raise ValueError("Misregistered height")
            row["x"].append(profiles.features(p, rgb, grid, G, q))
        if extra:
            if labels[i]["uid"] != uid:
                raise ValueError("Wrong training reference")
            row["extra"] = augment(
                j, p, from_wkt(labels[i]["reference"]), rgb, grid, uid, near[uid]
            )
    write(path(j), dict(stamp=stamp(j), rows=rows))
    return len(rows)


if __name__ == "__main__":
    if (OUT / "locked.json").exists():
        raise ValueError("Already frozen")
    with ProcessPoolExecutor(4) as pool:
        for g in sys.argv[1:] or (*data.DEV, NAME, *parent.GROUPS):
            print(g, sum(pool.map(collect, jobs(g))), flush=True)
