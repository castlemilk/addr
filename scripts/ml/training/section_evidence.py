"""Measure continuity across the full proposed surface, including the contact."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ..roof_level_support import mag, sample
from ..roof_missing_wings import unit
from .predict_shadow_eaves import image, read
from .train_attached_sections import GROUPS, WORK, digest, roster, write


def profiles(rgb, g, rings):
    """Use local metric strips and a regular lattice through the entire roof.

    One consistent surface through the whole added area is stronger evidence
    than a single line beside a driveway. Look for open space across the join.
    """
    ends = np.asarray([[r[0], r[-1]] for r in rings])
    paths = [np.asarray(r) for r in rings]
    # Find the two far corners opposite each base, ignoring any collinear
    # widening at the join. No image, trial or survey positions are features.
    a = ends[:, 0]
    u = unit(ends[:, 1] - a)
    v = u[:, ::-1] * [1, -1]
    out = []
    for q, p, d in zip(paths, a, v, strict=True):
        away = (q - p) @ d
        out.append(q[away > away.max() / 2])
    far = np.stack(out)
    t = np.linspace(0.05, 0.95, 19)
    w = far[:, 1] - far[:, 0]
    d = ((far[:, 0] - a) * v).sum(1)
    z = far[:, None, 0] + w[:, None] * t[None, :, None]
    core = sample(
        rgb, z[:, :, None] - v[:, None, None, :] * t[None, None, :, None] * d[:, None, None, None]
    )
    seam = ends[:, None, 0] + (ends[:, 1] - a)[:, None] * t[None, :, None]
    steps = np.arange(-15, 21) * 0.14 / g
    cross = sample(rgb, seam[:, :, None] + v[:, None, None, :] * steps[None, None, :, None])
    fields = []
    for x in (core, cross):
        lum = x.mean(-1)
        tint = x - x.mean(-1, keepdims=True)
        dx = mag(np.diff(x, axis=1))
        dy = mag(np.diff(x, axis=2))
        fields.extend((x.std((1, 2)), tint.std((1, 2)), lum.std((1, 2)), x.mean((1, 2))))
        for plane in (dx, dy, lum, tint[:, :, :, 1], mag(tint)):
            fields.extend((plane.mean((1, 2)), plane.std((1, 2))))
            for stat in (plane.mean(1), plane.std(1), plane.mean(2), plane.std(2)):
                fields.extend((stat.min(1), stat.max(1), stat.std(1)))
        fields.extend(((lum < 0.17).mean((1, 2)), (tint[:, :, :, 1] > 0.045).mean((1, 2))))
    left, right = cross[:, :, :10].mean((1, 2)), cross[:, :, -10:].mean((1, 2))
    for ref in (left, right, core.mean((1, 2))):
        diff = mag(cross - ref[:, None, None])
        fields.extend(
            (
                mag(core.mean((1, 2)) - ref),
                diff.mean(1).max(1),
                diff.min(1).max(1),
                mag(right - ref),
                mag(left - ref),
            )
        )
    return np.column_stack(fields).astype("f4")


def collect():
    cv2.setNumThreads(1)
    for group in GROUPS:
        photos = {r["input"]["id"]: r["input"] for _, r in roster(group)}
        cache = read(WORK / (group + ".json"))
        parts = defaultdict(list)
        for r in cache["items"]:
            parts[r["uid"]].extend(r["candidates"])
        rows = []
        for uid, rings in parts.items():
            if rings:
                rec = photos[uid]
                rows.append(profiles(np.asarray(image(rec)), rec["metresPerPixel"], rings))
        x = np.vstack(rows)
        if len(x) != sum(s["count"] for s in cache["items"]) or not np.isfinite(x).all():
            raise ValueError("Invalid extension profiles")
        path = WORK / (group + "-profiles.npy")
        np.save(path, x)
        write(
            WORK / (group + "-profiles.json"),
            dict(
                data=digest(path),
                ids=cache["ids"],
                choices=digest(WORK / (group + ".json")),
                source=digest(Path(__file__)),
            ),
        )
        print(group, x.shape)


def load(group):
    path = WORK / (group + "-profiles.npy")
    mark = read(WORK / (group + "-profiles.json"))
    if (
        mark["choices"] != digest(WORK / (group + ".json"))
        or mark["data"] != digest(path)
        or mark["source"] != digest(Path(__file__))
    ):
        raise ValueError("Stale surface profiles")
    return np.load(path)


if __name__ == "__main__":
    collect()
