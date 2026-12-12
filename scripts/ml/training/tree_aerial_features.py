"""Read only the licensed, already archived Mooroolbark aerial tiles.

No requests and no exported image chips. Features use the same metre grid at a
survey point during fitting and at an independently detected crown during use.
"""

from __future__ import annotations

import hashlib
import io
import math
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..tiles import WORLD_SPAN_M, lonlat_to_tile_xy

ZOOM = 19
LAYER = "AERIAL_WM_256"
OFFSETS = np.linspace(-16, 16, 65, dtype=np.float32)
Y, X = np.meshgrid(OFFSETS, OFFSETS, indexing="ij")
DISTANCE = np.hypot(X, Y)
OCTANT = np.floor((np.arctan2(Y, X) / (2 * math.pi) + 1) * 8 + 0.5).astype(int) % 8
BANDS = ("core", "edge", "surround", "outer")
STATS = (
    "brightness",
    "contrast",
    "excess_green",
    "green_spread",
    "blue_red",
    "texture",
    "dark",
    "highlight",
)
FEATURES = [f"{zone}_{key}" for zone in BANDS for key in STATS] + [
    f"{zone}_dark_{octant}" for zone in ("near", "far") for octant in range(8)
]


def describe(image, radius):
    """Texture and darkness are cues only. No known sun direction or flight time."""
    if image.shape != (*DISTANCE.shape, 3) or not 1 <= radius <= 12:
        raise ValueError("Unsupported RGB window or radius")
    r, g, b = image.astype(np.float32).transpose(2, 0, 1)
    lum = 0.30 * r + 0.59 * g + 0.11 * b
    green = (2 * g - r - b) / (r + g + b + 20)
    blue = (b - r) / (r + g + b + 20)
    texture = np.abs(lum - cv2.GaussianBlur(lum, (5, 5), 1.0))
    dark = lum < 55
    output = []
    inner = 0.7 * radius
    rim = min(1.25 * radius, 11.5)
    outer = rim + 2.5
    for mask in (
        DISTANCE <= inner,
        (DISTANCE > inner) & (DISTANCE <= rim),
        (DISTANCE > rim) & (DISTANCE <= outer),
        (DISTANCE > outer) & (DISTANCE <= 16),
    ):
        intensity, colour = lum[mask], green[mask]
        output.extend(
            [
                intensity.mean(),
                intensity.std(),
                colour.mean(),
                colour.std(),
                blue[mask].mean(),
                texture[mask].mean(),
                dark[mask].mean(),
                (intensity > 160).mean(),
            ]
        )
    # Retain directional contrast. A road, water or a roof can also be dark.
    for mask in (
        (DISTANCE > 0.75 * radius) & (DISTANCE <= radius + 2),
        (DISTANCE > radius + 2) & (DISTANCE <= 16),
    ):
        count = np.bincount(OCTANT[mask], minlength=8)
        output.extend(np.bincount(OCTANT[dark & mask], minlength=8) / np.maximum(count, 1))
    return np.array(output, dtype=np.float32)


class Archive:
    def __init__(self, root: Path):
        self.root = root
        url = (root / "tiles.db").resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(url, uri=True)) as db:
            (record,) = db.execute("SELECT provider,layer,licence FROM archive_meta").fetchall()
            provider, layer, licence = record
            if (provider, layer) != ("vicmap", LAYER) or not licence.startswith(
                "Vicmap Basemaps licence (confirmed "
            ):
                raise ValueError("Expected the licensed Vicmap Basemaps archive")
            self.source = {
                "layer": layer,
                "zoom": ZOOM,
                "licence": licence,
                "attribution": "© State of Victoria (Department of Transport and Planning), Vicmap Basemaps",
                "captureDate": None,
                "use": "local research only",
            }
            self.index = {
                (x, y): (name, sha)
                for x, y, name, sha in db.execute(
                    "SELECT x,y,path,sha256 FROM tiles WHERE z=? ORDER BY x,y", (ZOOM,)
                )
            }
        if not self.index:
            raise ValueError("No aerial coverage")
        self.used = {}
        self.tile = lru_cache(maxsize=64)(self._load)

    def _load(self, x, y):
        name, sha = self.index[x, y]
        if name != f"{LAYER}/{ZOOM}/{x}/{y}.png":
            raise ValueError("Unexpected Vicmap tile path")
        raw = (self.root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Vicmap checksum mismatch at {x}/{y}")
        with Image.open(io.BytesIO(raw)) as tile:
            if tile.format != "PNG" or tile.size != (256, 256):
                raise ValueError("Unexpected aerial image")
            rgba = np.asarray(tile.convert("RGBA"))
        self.used[name] = sha
        return rgba

    def window(self, lon, lat):
        """Sample pixel centres in a 32 m square. No padding or network fallback."""
        x, y = lonlat_to_tile_xy(lon, lat, ZOOM)
        mpp = WORLD_SPAN_M * math.cos(math.radians(lat)) / (256 * 2**ZOOM)
        col, row = math.floor(x), math.floor(y)
        # Subtract the tile origin before converting world coordinates to float32.
        u = (x - col) * 256 - 0.5 + OFFSETS / mpp
        v = (y - row) * 256 - 0.5 + OFFSETS / mpp
        left, right = math.floor(u[0] / 256), math.floor((u[-1] + 1) / 256)
        top, bottom = math.floor(v[0] / 256), math.floor((v[-1] + 1) / 256)
        if any(
            (col + i, row + j) not in self.index
            for i in range(left, right + 1)
            for j in range(top, bottom + 1)
        ):
            return None
        if left == right == top == bottom == 0:
            image = self.tile(col, row)
        else:
            image = np.vstack(
                [
                    np.hstack([self.tile(col + i, row + j) for i in range(left, right + 1)])
                    for j in range(top, bottom + 1)
                ]
            )
        a, b = np.meshgrid(u - left * 256, v - top * 256)
        sample = cv2.remap(image, a.astype(np.float32), b.astype(np.float32), cv2.INTER_LINEAR)
        if np.any(sample[:, :, 3] != 255) or np.ptp(sample[:, :, :3]) < 2:
            return None
        return sample[:, :, :3]
