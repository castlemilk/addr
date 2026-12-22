"""Roof faces and physical folds from a registered surface-height raster.

All geometry uses local east/north metres. Plane fits, labels and crease locations
see only fitting blocks. The remaining two-metre blocks are reserved for scoring.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point, mapping, shape
from shapely.ops import unary_union

from ...segmentation import iter_polygons, mask_to_polygons


def local_geometry(p, size, gsd):
    return affine_transform(p, [gsd, 0, 0, -gsd, -size * gsd / 2, size * gsd / 2])


def pixel_geometry(p, size, gsd):
    return affine_transform(p, [1 / gsd, 0, 0, -1 / gsd, size / 2, size / 2])


def grid(size, gsd):
    axis = (np.arange(size) + 0.5 - size / 2) * gsd
    return np.meshgrid(axis, -axis)


def check_blocks(size, gsd):
    blocks = np.floor((np.arange(size) + 0.5) * gsd / 2).astype(int)
    return (blocks[None, :] + 2 * blocks[:, None]) % 4 == 0


def feature(kind, geom, **properties):
    return {"kind": kind, "geometry": mapping(geom), **properties}


def fit_planes(xyz, rng):
    """Robustly extract large planar supports, including locally sampled small faces."""
    remaining = xyz.copy()
    planes = []
    min_count = max(30, int(len(xyz) * 0.012))
    for _ in range(12):
        if len(remaining) < min_count:
            break
        points = remaining[rng.choice(len(remaining), min(len(remaining), 4500), replace=False)]
        triples = rng.integers(0, len(points), (360, 3))
        seeds = triples[:180, 0]
        near = cKDTree(points[:, :2]).query(points[seeds, :2], k=min(60, len(points)))[1]
        for i in (1, 2):
            triples[: len(seeds), i] = near[
                np.arange(len(seeds)), rng.integers(1, near.shape[1], len(seeds))
            ]
        a, b, c = points[triples].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        good = (abs(normal[:, 2]) > 0.4) & (
            np.linalg.norm(normal[:, :2], axis=1) < 1.5 * abs(normal[:, 2])
        )
        a, normal = a[good], normal[good]
        if not len(normal):
            break
        slopes = -normal[:, :2] / normal[:, 2, None]
        offsets = a[:, 2] - (slopes * a[:, :2]).sum(axis=1)
        # Individual objectives avoid oversubscribing the camera / inference process with BLAS threads.
        errors = abs(
            points[:, 0, None] * slopes[:, 0]
            + points[:, 1, None] * slopes[:, 1]
            + offsets
            - points[:, 2, None]
        )
        best = np.argmax(np.maximum(0, 1 - (errors / 0.23) ** 2).sum(axis=0))
        coeff = np.r_[slopes[best], offsets[best]]
        design = np.column_stack([remaining[:, :2], np.ones(len(remaining))])
        for _ in range(3):
            good = abs(design @ coeff - remaining[:, 2]) < 0.23
            if good.sum() < min_count:
                break
            coeff = np.linalg.lstsq(design[good], remaining[good, 2], rcond=None)[0]
        good = abs(design @ coeff - remaining[:, 2]) < 0.23
        if good.sum() < min_count:
            break
        remaining = remaining[~good]
        if not any(
            np.linalg.norm(coeff[:2] - p[:2]) < 0.035 and abs(coeff[2] - p[2]) < 0.25
            for p in planes
        ):
            planes.append(coeff)
    return planes


def crease_kind(left, right, inward_left, tangent):
    """Classify a shared plane intersection from the gradient into each face."""
    inward = np.array([np.dot(left[:2], inward_left), -np.dot(right[:2], inward_left)])
    if max(inward) < -0.045:
        return "hip" if abs(np.dot(left[:2], tangent)) > 0.10 else "ridge"
    if min(inward) > 0.045:
        return "valley"
    return None


def crease_runs(labels, x, y, planes, footprint, gsd):
    """Trace only continuously observed adjacencies close to the analytic intersection."""
    neighbours = defaultdict(list)
    for backward, forward in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        a, b = labels[backward], labels[forward]
        ix = np.where((a >= 0) & (b >= 0) & (a != b))
        for i, j, x1, x2, y1, y2 in zip(
            a[ix],
            b[ix],
            x[backward][ix],
            x[forward][ix],
            y[backward][ix],
            y[forward][ix],
            strict=True,
        ):
            sign = 1 if i < j else -1
            neighbours[min(i, j), max(i, j)].append(
                [0.5 * (x1 + x2), 0.5 * (y1 + y2), sign * (x1 - x2), sign * (y1 - y2)]
            )
    features = []
    for (i, j), pairs in neighbours.items():
        p, q = planes[i], planes[j]
        delta = p - q
        norm = np.linalg.norm(delta[:2])
        if norm < 0.09:
            continue
        normal = delta[:2] / norm
        tangent = np.array([-normal[1], normal[0]])
        pairs = np.asarray(pairs)
        close = pairs[abs(pairs[:, :2] @ normal + delta[2] / norm) < 0.9]
        if len(close) < 5:
            continue
        u = close[:, :2] @ tangent
        order = np.argsort(u)
        for group in np.split(order, np.where(np.diff(u[order]) > max(0.8, 3 * gsd))[0] + 1):
            if len(group) < 5 or np.ptp(u[group]) < 1.6:
                continue
            side = (close[group, 2:] @ normal).sum()
            if abs(side) < len(group) * gsd * 0.20:
                continue
            kind = crease_kind(p, q, np.sign(side) * normal, tangent)
            if kind is None:
                continue
            ends = (
                -delta[2] / norm * normal
                + np.array([min(u[group]), max(u[group])])[:, None] * tangent
            )
            line = LineString(ends).intersection(footprint)
            # A continuous run must stay inside the detected roof, including its holes.
            for segment in line.geoms if hasattr(line, "geoms") else [line]:
                if segment.geom_type == "LineString" and segment.length >= 1.6:
                    heights = [float(p[0] * xx + p[1] * yy + p[2]) for xx, yy in segment.coords]
                    features.append(
                        feature(kind, segment, heights_m=heights, plane_ids=[int(i), int(j)])
                    )
    return features


def apices(lines, tolerance=0.8):
    ends = []
    for line in lines:
        if line["kind"] not in ("ridge", "hip"):
            continue
        coords = np.asarray(shape(line["geometry"]).coords)
        heights = line["heights_m"]
        for i, neighbor in ((0, 1), (-1, -2)):
            if line["kind"] == "hip" and heights[i] < max(heights) - 0.05:
                continue
            tangent = coords[neighbor] - coords[i]
            length = np.linalg.norm(tangent)
            if length > 1e-6:
                ends.append((coords[i], heights[i], line["kind"], tangent / length))
    candidates = []
    for xy, z, _, _ in ends:
        neighbours = [
            v for v in ends if np.linalg.norm(xy - v[0]) <= tolerance and abs(z - v[1]) < 0.4
        ]
        if not any(v[2] == "ridge" for v in neighbours) and len(neighbours) < 2:
            continue
        # A storage seam between collinear crest segments is not an apex point.
        if all(v[2] == "ridge" for v in neighbours):
            directions = [np.dot(neighbours[0][3], v[3]) for v in neighbours]
            if all(abs(v) > 0.985 for v in directions) and min(directions) < -0.985:
                continue
        candidates.append((z, xy))
    if not candidates:
        return []
    highest = max(z for z, _ in candidates)
    result = []
    for z, xy in sorted(candidates, key=lambda v: -v[0]):
        if highest - z <= 0.30 and all(
            Point(xy).distance(shape(f["geometry"])) > tolerance for f in result
        ):
            result.append(feature("apex", Point(xy), height_m=float(z)))
    return result


def extract(heights, footprint, gsd):
    size = len(heights)
    x, y = grid(size, gsd)
    inside = contains_xy(footprint, x, y)
    fit = (
        ndi.binary_erosion(inside, iterations=max(1, round(0.55 / gsd)))
        & ~check_blocks(size, gsd)
        & np.isfinite(heights)
    )
    rows, cols = np.where(fit)
    rng = np.random.default_rng(1844)
    sample = rng.choice(len(rows), min(12000, len(rows)), replace=False)
    planes = fit_planes(
        np.column_stack(
            [
                x[rows[sample], cols[sample]],
                y[rows[sample], cols[sample]],
                heights[rows[sample], cols[sample]],
            ]
        ),
        rng,
    )
    if not planes:
        return {"status": "no_supported_planes", "features": []}
    residual = np.stack(
        [abs(x[rows, cols] * a + y[rows, cols] * b + c - heights[rows, cols]) for a, b, c in planes]
    )
    best = np.argmin(residual, axis=0)
    seeds = np.full(x.shape, -1, dtype=np.int16)
    good = residual.min(axis=0) < 0.26
    seeds[rows[good], cols[good]] = best[good]
    for i in range(len(planes)):
        # Isolated accidental matches on plant or a crossing plane cannot seed a face.
        support = ndi.convolve((seeds == i).astype(np.uint8), np.ones((5, 5), np.uint8))
        seeds[(seeds == i) & (support < 8)] = -1
    distances, nearest = ndi.distance_transform_edt(seeds < 0, return_indices=True)
    labels = np.where(inside & (distances * gsd < 1.9), seeds[tuple(nearest)], -1)
    faces = []
    for i, coeff in enumerate(planes):
        parts, count = ndi.label(labels == i)
        counts = np.bincount(parts.ravel(), minlength=count + 1)
        keep = (labels == i) & (counts[parts] * gsd**2 >= 6)
        labels[(labels == i) & ~keep] = -1
        for polygon in mask_to_polygons(keep, min_area_px=6 / gsd**2, simplify_px=0):
            clipped = local_geometry(polygon, size, gsd).intersection(footprint)
            for part in iter_polygons(clipped):
                if part.area >= 5.5:
                    faces.append(feature("face", part, plane_id=i, plane=coeff.tolist()))
    lines = crease_runs(labels, x, y, planes, footprint, gsd)
    return {
        "status": "measured_planes" if faces else "no_supported_planes",
        "features": faces + lines + apices(lines),
    }


def compared_heights(measured, rgb, heights, footprint, gsd):
    x, y = grid(len(heights), gsd)
    inside = contains_xy(footprint, x, y) & np.isfinite(heights)
    check = check_blocks(len(heights), gsd)
    surfaces = []
    for model in (measured, rgb):
        pred = np.full(x.shape, np.nan)
        for f in model["features"]:
            if f["kind"] != "face":
                continue
            region = contains_xy(shape(f["geometry"]), x, y)
            a, b, c = f["plane"]
            pred[region] = a * x[region] + b * y[region] + c
        surfaces.append(pred)
    dsm, appearance = surfaces
    fit = inside & ~check & np.isfinite(appearance)
    offset = float(np.median(heights[fit] - appearance[fit])) if fit.any() else None
    if offset is not None:
        appearance += offset
    test = inside & check
    covered = test & np.isfinite(dsm)
    paired = covered & np.isfinite(appearance)

    def error(p, mask):
        return round(float(np.mean(abs(p[mask] - heights[mask]))), 3) if mask.any() else None

    return {
        "test_pixels": int(test.sum()),
        "covered_pixels": int(covered.sum()),
        "paired_pixels": int(paired.sum()),
        "dsm_mae_m": error(dsm, covered),
        "paired_dsm_mae_m": error(dsm, paired),
        "paired_rgb_mae_m": error(appearance, paired),
        "rgb_offset_m": offset,
    }


def merge_parts(parts, footprint):
    """Merge mesh subdivisions on the same plane; retain disconnected faces and holes."""
    groups = defaultdict(list)
    for part in parts:
        coords = np.asarray(part["ring_meters"])
        plane = np.linalg.lstsq(
            np.column_stack([coords, np.ones(len(coords))]), part["ring_z"], rcond=None
        )[0]
        key = tuple(np.round(plane, 4))
        from shapely.geometry import Polygon

        groups[key].append(Polygon(coords))
    faces = []
    for key, pieces in groups.items():
        for face in iter_polygons(unary_union(pieces).intersection(footprint)):
            if face.area > 0.03:
                faces.append(feature("face", face, plane=list(key)))
    return faces
