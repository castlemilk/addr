"""Prepare irregular corner examples with variable lengths, vertex counts and obstruction patterns."""

import cv2
import numpy as np
from shapely import Polygon

from .. import level_contours as geom
from . import data_level_contours as d
from .reserve_level_contours import WORK, digest, seal


def jagged(p, g, rng):
    a, t, _, length = geom.spans(p)
    order = rng.permutation(len(a))
    for i in order:
        if geom.cross(t[i - 1], t[i]) < 0.96 or min(length[i - 1], length[i]) * g < 3.6:
            continue
        for _ in range(2):
            k = rng.integers(2, 6)
            x = -t[i - 1] * min(rng.uniform(1.1, 6.6) / g, rng.uniform(0.25, 0.62) * length[i - 1])
            y = t[i] * min(rng.uniform(1.1, 6.6) / g, rng.uniform(0.25, 0.62) * length[i])
            offsets = np.sort(rng.random(k) * 0.8 + 0.1)
            points = np.stack(
                [
                    a[i] + (1 - u) * rng.uniform(0.55, 1.5) * x + u * rng.uniform(0.55, 1.5) * y
                    for u in offsets
                ]
            )
            q = Polygon(np.vstack((a[:i], a[i] + x, points, a[i] + y, a[i + 1 :])))
            if q.is_valid and (q - p).area < 0.01 and 0.72 < q.area / p.area < 0.999:
                yield q


def material(scene, p, opt, g):
    # Compare nearby roof colours without forcing a tree or grass into the same colour model.
    a, b, c, d = opt.delta.bounds
    pad = round(1.65 / g)
    x, y = max(int(a) - pad, 0), max(int(b) - pad, 0)
    cut = np.s_[y : int(d) + pad, x : int(c) + pad]
    rgb = scene.im[cut]
    veg = scene.veg[cut]
    h, w = rgb.shape[:2]
    src = geom.raster(p, x, y, w, h).astype(bool)
    target = geom.raster(opt.delta, x, y, w, h).astype(bool) & ~src
    rim = cv2.dilate(target.astype("uint8"), np.ones((pad, pad), "uint8")).astype(bool)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("f")
    clear = ~veg & (lab[:, :, 0] > 52)
    dest = lab[target & clear]
    near = lab[rim & src & clear]
    if not len(dest) or not len(near):
        return [0.0, 0.0, 0.0]
    # Fraction of patch explained by colours present inside both supporting eaves.
    diff = np.linalg.norm((dest - np.median(near, 0)) * [0.44, 1.0, 1.0], axis=1)
    return [
        float(len(dest) / max(1, target.sum())),
        float(np.mean(diff < 25)),
        float(np.mean(diff < 13)),
    ]


def features(scene, p, opt, g):
    f = opt.extra
    s = opt.delta
    return [
        *f,
        s.area / p.area,
        s.area / s.convex_hull.area,
        s.area / s.length**2,
        (p.length - opt.shape.length) / s.length,
        *material(scene, p, opt, g),
    ]


def candidates(scene, p, g):
    for opt in geom.offers(p, g, {"p0": [], "s0": [], "p1": [], "s1": []}, scene.im.shape[1::-1]):
        if opt.kind != "corner" or opt.extra[0] < 3:
            continue
        yield opt, features(scene, p, opt, g)


def main():
    cv2.setNumThreads(1)
    samples = {}
    for j, role in enumerate(["train", "calibration"]):
        rng = np.random.default_rng(98170 + j)
        rows = []
        prev = None
        for r in d.development(role):
            if prev != r["sha"]:
                prev = r["sha"]
                sc = d.scene(r["photo"], prev, r["id"].startswith("prior-"))
            g = r["g"]
            y = Polygon(*r["full"])
            for k, p in enumerate([y, *jagged(y, g, rng)]):
                options = []
                for opt, x in candidates(sc, p, g):
                    a = opt.delta
                    hit = a.intersection(y).area / a.area
                    cov = a.intersection(y).area / max(0.01, (y - p).area)
                    options.append(dict(x=x, hit=hit, cov=cov))
                rows.append(dict(src=r["id"], intact=k == 0, options=options))
        samples[role] = rows
        print(role, len(rows), sum(len(r["options"]) for r in rows))
    seal(WORK / "chips.json", dict(source=digest(__file__), **samples))


if __name__ == "__main__":
    main()
