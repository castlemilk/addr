"""Produce features from archive masks and one native-pixel region. No labels."""

import sys

import cv2
import numpy as np
from PIL import Image
from shapely import Polygon

from .. import roof_context as model
from .data_level_contours import dump
from .focus_roof_context import CACHE
from .reserve_roof_context import WORK, digest, read, sam, seal
from .windows_roof_context import WINDOWS


def observe(r):
    f = CACHE / (r["id"] + ".npz")
    if digest(r["photo"]) != r["sha"]:
        raise ValueError("Photo mismatch")
    parts = []
    for name, path in [("wide", r["mask"]), ("detail", f)]:
        with np.load(path) as z:
            if str(z["checkpoint"]) != sam.WEIGHT or list(z["prompts"])[:2] != list(
                sam.PROMPTS[:2]
            ):
                raise ValueError("Mask order")
            if name == "detail":
                if list(z["crop"]) != r["crop"] or str(z["sha"]) != r["sha"]:
                    raise ValueError("Mismatched crop")
                off = np.array(r["crop"][:2])
                size = np.array(r["crop"][2:]) - off
            else:
                off = np.zeros(2)
                size = np.array(r["size"])
            for i in [0, 1]:
                heat = z[f"p{i}"]
                if len(heat) and tuple(heat.shape[1:]) != tuple(size[::-1]):
                    raise ValueError("Bad mask geometry")
                parts.extend(
                    model.instances(heat, z[f"s{i}"], off, r["g"], name if i == 0 else "cover")
                )
    return parts


def one(r):
    parts = observe(r)
    native = model.primary(parts, r["point"], r["g"])
    p = Polygon(*r["initial"]) if r["initial"] else native
    if p is None:
        from shapely import Point

        probe = Point(r["point"])
        p = next(
            (
                item.poly
                for item in parts
                if item.source == "detail"
                and not item.clipped
                and item.confidence > 0.38
                and item.poly.distance(probe) * r["g"] < 1.5
            ),
            None,
        )
    base = dict(
        id=r["id"], role=r["role"], sha=r["sha"], g=r["g"], native=dump(native) if native else None
    )
    if p is None:
        return dict(base, options=[])
    with Image.open(r["photo"]) as im:
        rgb = np.array(im.convert("RGB"))
    opts, x = model.features(p, parts, rgb, r["g"])
    return dict(
        base,
        options=[
            dict(src=o.source, score=o.confidence, shape=dump(o.poly), x=v)
            for o, v in zip(opts, x, strict=True)
        ],
    )


def main(group):
    cv2.setNumThreads(1)
    records = read(WINDOWS)
    keys = ["train", "calibration"] if group == "fit" else ["challenge", "local", "previous"]
    rows = []
    for r in records:
        if r["role"] not in keys:
            continue
        rows.append(one(r))
        if len(rows) % 30 == 0:
            print(r["role"], len(rows))
    print(
        "Cases",
        len(rows),
        "missing",
        sum(not r["options"] for r in rows),
        "shapes",
        sum(len(r["options"]) for r in rows),
    )
    seal(
        WORK / (group + "-assembly.json"),
        dict(
            features=digest(__file__),
            model=digest(model.__file__),
            queries=digest(WINDOWS),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1])
