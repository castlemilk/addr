"""Native photos, real setbacks, and simulated outline losses. No artificial pixels."""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely import Polygon

from .. import eave_intersections as geom
from ..level_contours import Scene
from .data_level_contours import development, dump
from .reserve_eave_intersections import PLAN, SPLIT, WORK, digest, fresh, prev, read, seal, windows

DEV = WORK / "dev-complete.json"
HOLD = WORK / "challenge.json"
TEST = WORK / "test-complete.json"


def frame(w):
    path = Path(w["photo"])
    if digest(path) != w["sha"]:
        raise ValueError("Image hash")
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    with np.load(w["mask"]) as m:
        if str(m["checkpoint"]) != prev.sam.WEIGHT or tuple(m["prompts"]) != tuple(
            prev.sam.PROMPTS
        ):
            raise ValueError("mask mismatch")
        fields = {k: m[k] for k in ("p0", "p1", "p2", "s0", "s1", "s2")}
        if any(len(fields[k]) and fields[k].shape[1:] != rgb.shape[:2] for k in ("p0", "p1", "p2")):
            raise ValueError("frame mismatch")
    return Scene(rgb, fields)


def losses(y, g, rng, limit):
    a, t, n, d = geom.spans(y)
    emitted = 0
    for i in rng.permutation(len(a)):
        if geom.cross(t[i - 1], t[i]) < 0.965 or min(d[i - 1], d[i]) * g < 2.55:
            continue
        for mode in ("scallop", "jagged"):
            # Partially visible stubs have larger direction error than long eaves.
            u, v = -t[i - 1], t[i]
            s, r = d[i - 1], d[i]
            dx = min(s * rng.uniform(0.18, 0.66), rng.uniform(1.9, 7.8) / g)
            dy = min(r * rng.uniform(0.18, 0.66), rng.uniform(1.9, 7.8) / g)
            zx, zy = rng.uniform(0.01, 0.48, size=2) / g
            if s - dx > r - dy:
                zx *= 0.13
            else:
                zy *= 0.13
            p = dx * u + min(dy * 0.22, zx) * v
            q = dy * v + min(dx * 0.22, zy) * u
            length = rng.integers(1, 6)
            ticks = np.arange(1, length + 1) / (length + 1)
            if mode == "scallop":
                curve = np.outer(1 - np.sin(ticks * np.pi * 0.5), p) + np.outer(
                    1 - np.cos(ticks * np.pi * 0.5), q
                )
            else:
                curve = np.outer((1 - ticks) * rng.uniform(0.61, 1.23, length), p) + np.outer(
                    ticks * rng.uniform(0.61, 1.23, length), q
                )
            inner = np.vstack([p, curve, q]) + a[i]
            x = Polygon(np.vstack([a[:i], inner, a[i + 1 :]]), y.interiors)
            if not x.is_valid or (x - y).area * g * g > 0.02 or not 0.78 < x.area / y.area < 0.998:
                continue
            yield mode, x
            emitted += 1
            if emitted >= limit:
                break
        if emitted >= limit:
            break
    # An interrupted straight eave is a different hypothesis from a clipped hip end.
    for i in rng.permutation(len(a)):
        if d[i] * g < 6.5:
            continue
        at = a[i] + 0.5 * t[i] * d[i]
        span = min(2.3 / g, d[i] * 0.24)
        notch = np.outer(np.linspace(-span, span, 6), t[i]) - np.outer(
            np.r_[0, rng.uniform(0.4, 1.65, 4), 0] / g, n[i]
        )
        x = Polygon(np.vstack([a[: i + 1], at + notch, a[i + 1 :]]), y.interiors)
        if x.is_valid and (x - y).area * g * g < 0.01 and 0.83 < x.area / y.area < 0.998:
            yield "bite", x
            break


def cases(r, seed, limit):
    rng = np.random.default_rng(seed)
    for kind in ["full", "primary"]:
        y = Polygon(*r[kind])
        if (
            kind == "primary"
            and y.symmetric_difference(Polygon(*r["full"])).area * r["g"] ** 2 < 0.35
        ):
            continue
        yield kind, "intact", y, y
        for mode, poly in losses(y, r["g"], rng, limit):
            yield kind, mode, poly, y


def encode(o):
    return dict(f=o.f, shape=dump(o.q), kind=o.kind, run=list(o.run))


def grade(p, q, y, g):
    extra = q - p
    cut = p - q
    baseline = p.hausdorff_distance(y) * g
    gap = q.hausdorff_distance(y) * g
    recall = extra.intersection(y).area / max(0.01, (y - p).area)
    ppv = extra.intersection(y).area / max(0.01, extra.area)
    return dict(
        gap=gap,
        precision=ppv,
        recall=recall,
        delta=baseline - gap,
        cut=(
            cut.intersection(y).area * g * g > 0.01 and cut.intersection(y).area > 0.35 * cut.area
        ),
    )


def run(test=False):
    cv2.setNumThreads(1)
    output = TEST if test else DEV
    split = read(SPLIT)
    if split["plan"] != digest(PLAN):
        raise ValueError("plan drift")
    lookup = {s["id"]: s for s in read(windows.WINDOWS) + read(fresh.EXT)}
    rows = []
    pool = (
        read(prev.BASE / "check-levels.json")["rows"]
        if test
        else development("train") + development("calibration")
    )
    old = None
    for i, row in enumerate(pool):
        k = row["id"]
        w = lookup[k]
        expected = "previous" if test else row["role"]
        if w["role"] != expected or w["sha"] != row["sha"] or split["rows"][k]["role"] != expected:
            raise ValueError(k)
        if old != w["sha"]:
            old = w["sha"]
            sc = frame(w)
        for j, (scope, mode, p, y) in enumerate(
            cases(row, 92174 + int(w["sha"][:7], 16) + i, 5 if test else 6)
        ):
            entries = []
            g = row["g"]
            for a in geom.generate(p, sc, g):
                d = encode(a)
                if not test:
                    d.update(grade(p, a.q, y, g))
                entries.append(d)
            example = dict(
                key=k + "-" + str(j),
                id=k,
                scope=scope,
                mode=mode,
                role=expected,
                sha=w["sha"],
                g=g,
                start=dump(p),
                opts=entries,
            )
            if not test:
                example["gap"] = p.hausdorff_distance(y) * g
            rows.append(example)
        if i % 15 == 0:
            print(i, len(rows))
    print(len(rows), sum(len(r["opts"]) for r in rows))
    seal(
        output,
        dict(
            files={str(f): digest(f) for f in [SPLIT, windows.WINDOWS, __file__, geom.__file__]},
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run("check" in sys.argv)
