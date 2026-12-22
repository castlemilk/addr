"""Estimate visible, finite crest support across adjoining roofs from one original colour photograph."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from . import vicmap_fold_field as field

OUT = Path("docs/mooroolbark-residential/vicmap-ridge-selection")


def network():
    net = field.FoldField()
    net.fine[0] = nn.Conv2d(7, 12, 3, padding=1, bias=False)
    return net


def view(image, first, second, g):
    f = field.view(image, first.union(second).convex_hull, g)
    shape = f["mask"].shape
    areas = []
    for roof in (first, second):
        mask = np.zeros(shape, "uint8")
        for ring, val in ((roof.exterior, 1), *((h, 0) for h in roof.interiors)):
            points = np.rint((np.asarray(ring.coords) - f["origin"]) * f["scale"]).astype("int32")
            cv2.fillPoly(mask, [points], val)
        areas.append(mask)
    inside = np.maximum(*areas)
    step = g / f["scale"]

    def distance(m):
        return cv2.distanceTransform(m, cv2.DIST_L2, 5) * step

    edges = [cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8")) for m in areas]
    seam = (distance(1 - edges[0]) <= 0.28) & (distance(1 - edges[1]) <= 0.28)
    band = np.exp(-0.5 * (distance((~seam).astype("uint8")) / 0.60) ** 2)
    f["mask"] = inside
    f["x"][5] = np.clip((distance(inside) - distance(1 - inside)) / 3, -1, 1)
    f["x"] = np.concatenate([f["x"], band[None]]).astype("float32")
    return f


@lru_cache(maxsize=1)
def trained():
    card = json.loads((OUT / "field.json").read_text())
    file = OUT / "joined-field.npz"
    if hashlib.sha256(file.read_bytes()).hexdigest() != card["weights"]:
        raise ValueError("Joined crest field differs from frozen weights")
    net = network()
    with np.load(file, allow_pickle=False) as a:
        net.load_state_dict({k: torch.from_numpy(a[k]) for k in a.files})
    return net.eval()


def predict(frames):
    with torch.inference_mode():
        x = torch.from_numpy(np.stack([f["x"] for f in frames]))
        return trained()(x)[:, :4].sigmoid().numpy()


def scan(f, heat, paths, g):
    """Read both sides of the proposed line, its remote stop and the roof just beyond it."""
    start, end = paths[:, 0], paths[:, 1]
    vector = end - start
    length = np.maximum(0.05, np.linalg.norm(vector, axis=1))
    u = vector / length[:, None]
    n = np.stack([-u[:, 1], u[:, 0]], axis=1)
    stations = start[:, None] + np.linspace(0.025, 0.975, 21)[None, :, None] * vector[:, None]
    offsets = np.array([-0.84, -0.42, -0.20, 0, 0.20, 0.42, 0.84])
    xy = stations[:, :, None] + offsets[None, None, :, None] * n[:, None, None]

    def read(k, positions):
        xy = (positions / g - f["origin"]) * f["scale"]
        shp = xy.shape[:-1]
        flat = xy.reshape(-1, 2).astype("float32")
        # cv2.remap uses signed short image dimensions.
        vals = [
            cv2.remap(
                heat[k],
                part[:, 0, None],
                part[:, 1, None],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            ).ravel()
            for part in np.array_split(flat, max(1, (len(flat) + 7999) // 8000))
        ]
        return np.concatenate(vals).reshape(shp)

    out = []
    for k in (0, 1):
        stripe = read(k, xy)
        center = stripe[:, :, 2:5].max(2)
        middle = stripe[:, :, 3]
        lateral = np.maximum(stripe[:, :, 0], stripe[:, :, -1])
        for chunk in (slice(None), slice(0, 7), slice(7, 14), slice(14, None)):
            s = center[:, chunk]
            out.extend(
                [
                    s.mean(1),
                    np.quantile(s, 0.20, axis=1),
                    (s > 0.30).mean(1),
                    np.mean(middle[:, chunk] - lateral[:, chunk], axis=1),
                    np.argmax(stripe[:, chunk].mean(1), axis=1) * 0.20,
                ]
            )
    loc = end[:, None] + np.array([-1.5, -0.8, -0.3, 0, 0.3, 0.8, 1.5])[None, :, None] * u[:, None]
    for k in (0, 1, 2, 3):
        out.extend(read(k, loc).T)
    return np.column_stack(out).astype("float32")
