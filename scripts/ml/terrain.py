"""A local ground surface in the same pixel grid as a 256 px Web Mercator DEM.

Check a contours-only fit against the spot heights before including them. Do not
use roof, tree or monocular image depth as terrain observations.
"""

from __future__ import annotations

import math

import numpy as np
import shapely as shp
from scipy.spatial import Delaunay
from shapely.geometry import LineString

from .vicmap_elevation import BOUNDS, CONTOURS, SPOTS

ZOOM = 16
TILE = 256
WORLD = TILE * 2**ZOOM
CIRCUMFERENCE = 40075016.686
# Reject triangles spanning holes in the old Melbourne Water mapping. This
# is a limit on interpolation support, not a statement of survey accuracy.
MAX_SPAN_M = 80.0


def pixel(x, y):
    return (x + 180) * WORLD / 360, (1 - np.arcsinh(np.tan(np.radians(y))) / np.pi) * WORLD / 2


def geographic(x, y):
    return x * 360 / WORLD - 180, np.degrees(np.arctan(np.sinh((1 - y * 2 / WORLD) * np.pi)))


def mpp(y):
    return CIRCUMFERENCE / WORLD / math.cosh((1 - y * 2 / WORLD) * math.pi)


def project(geom):
    return shp.transform(geom, pixel, interleaved=False)


def to_lonlat(xy):
    return np.column_stack(geographic(*np.asarray(xy).T)).round(9).tolist()


class Contours:
    def __init__(self, rows):
        self.lines = project(np.array([LineString(f["geometry"]["coordinates"]) for f in rows]))
        self.z = np.asarray([f["properties"]["altitude"] for f in rows], dtype=float)
        # Some digitised segments collapse to a single coordinate at WFS precision.
        valid = shp.is_valid(self.lines) & (shp.length(self.lines) > 0)
        self.discarded = int(np.sum(~valid))
        self.lines, self.z = self.lines[valid], self.z[valid]
        self.tree = shp.STRtree(self.lines)

    def clipped(self, lot):
        """Keep actual source contours separate from interpolated samples."""
        indices = self.tree.query(lot)
        paths = {}
        for idx, clip in zip(indices, shp.intersection(self.lines[indices], lot), strict=True):
            for line in shp.get_parts(clip):
                if isinstance(line, LineString) and line.length > 0.05:
                    paths.setdefault(float(self.z[idx]), []).append(line)
        contours = []
        for z, pieces in sorted(paths.items()):
            lines = shp.get_parts(shp.line_merge(shp.multilinestrings(pieces)))
            contours.append({"z": z, "lines": [to_lonlat(line.coords) for line in lines]})
        return contours


class Triangles:
    """Planar interpolation between closely spaced points along contour lines."""

    def __init__(self, contours, unit, spots=()):
        xy, owners = shp.get_coordinates(
            shp.segmentize(contours.lines, 5 / unit), return_index=True
        )
        z = contours.z[owners]
        if spots:
            points = np.array([p["geometry"]["coordinates"] for p in spots])
            xy = np.vstack((xy, np.column_stack(pixel(*points.T))))
            z = np.r_[z, [p["properties"]["altitude"] for p in spots]]
        # Duplicate endpoints are common. Delete conflicting observations
        # at the same point instead of selecting one by file order.
        order = np.lexsort((xy[:, 1], xy[:, 0]))
        xy, z = xy[order], z[order]
        first = np.r_[0, 1 + np.flatnonzero(np.any(np.diff(xy, axis=0) != 0, axis=1))]
        keep = first[np.minimum.reduceat(z, first) == np.maximum.reduceat(z, first)]
        self.origin = xy.min(axis=0)
        self.tri = Delaunay(xy[keep] - self.origin)
        self.heights = z[keep]
        t = self.tri.simplices
        self.ok = np.ptp(self.heights[t], axis=1) <= 5
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edge = self.tri.points[t[:, a]] - self.tri.points[t[:, b]]
            self.ok &= (edge**2).sum(axis=1) <= (MAX_SPAN_M / unit) ** 2

    def at(self, points):
        p = points - self.origin
        indices = self.tri.find_simplex(p)
        use = (indices >= 0) & self.ok[indices]
        result = np.full(len(indices), np.nan, dtype=np.float32)
        i = indices[use]
        transform = self.tri.transform[i]
        xy = np.einsum("nij,nj->ni", transform[:, :2], p[use] - transform[:, 2])
        z = self.heights[self.tri.simplices[i]]
        result[use] = z[:, 2] + np.sum((z[:, :2] - z[:, 2:]) * xy, axis=1)
        return result


class Grid:
    def __init__(self, x, y, values):
        self.x, self.y, self.values = x, y, values

    def sample(self, xy):
        """Bilinear samples, on pixel centres. No edge clamping or missing-value fills."""
        x, y = (np.asarray(xy) - [self.x + 0.5, self.y + 0.5]).T
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        h, w = self.values.shape
        ok = (i >= 0) & (i < w - 1) & (j >= 0) & (j < h - 1)
        x, y, i, j = x[ok] - i[ok], y[ok] - j[ok], i[ok], j[ok]
        top = self.values[j, i] * (1 - x) + self.values[j, i + 1] * x
        bottom = self.values[j + 1, i] * (1 - x) + self.values[j + 1, i + 1] * x
        z = np.full(len(ok), np.nan)
        z[ok] = (1 - y) * top + y * bottom
        return z


def raster(contours, bounds=BOUNDS, spots=()):
    west, south, east, north = bounds
    x0, y0 = pixel(west, north)
    x1, y1 = pixel(east, south)
    left, top = math.floor(x0), math.floor(y0)
    w, h = math.ceil(x1) - left, math.ceil(y1) - top
    model = Triangles(contours, mpp((y0 + y1) * 0.5), spots)
    grid = np.empty((h, w), dtype=np.float32)
    for row in range(0, h, 48):
        y, x = np.mgrid[row : min(h, row + 48), 0:w]
        pts = np.column_stack((x.ravel() + left + 0.5, y.ravel() + top + 0.5))
        grid[row : row + 48] = model.at(pts).reshape(x.shape)
    return Grid(left, top, np.round(grid, 2))


def check_spots(grid, spots):
    xy = np.array([p["geometry"]["coordinates"] for p in spots])
    measured = np.array([p["properties"]["altitude"] for p in spots])
    predicted = grid.sample(np.column_stack(pixel(*xy.T)))
    keep = np.isfinite(predicted)
    errors = abs(predicted[keep] - measured[keep])
    result = {"spots": len(xy), "checked": len(errors)}
    if len(errors):
        worst = np.flatnonzero(keep)[np.argmax(errors)]
        result.update(
            mae=round(float(errors.mean()), 3),
            median=round(float(np.median(errors)), 3),
            p90=round(float(np.percentile(errors, 90)), 3),
            worst=round(float(errors.max()), 3),
            worstUfi=spots[worst]["properties"]["ufi"],
        )
    return result


def surface(layers, bounds=BOUNDS):
    contours = Contours(layers[CONTOURS])
    checked = check_spots(raster(contours, bounds), layers[SPOTS])
    return contours, raster(contours, bounds, spots=layers[SPOTS]), checked
