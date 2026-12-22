"""Check two Cambridge Road roofs with a denser, independent shadow projection.

The app uses adaptive centroid samples and a projected grid with barycentric
depth. This check uses another lattice, GEOS intersections and occluder planes.
The source meshes, ground heights and sun directions are deliberately shared.
This is a numerical check, not validation against measured solar exposure.
"""

import json
import subprocess
from math import ceil, cos, radians, sin, sqrt

import numpy as np
import shapely as shp

from .verify_property_api import get


def samples(model, placement):
    """Equal-area triangular tiles in barycentric coordinates, grouped by facet."""
    points = np.asarray(model["points"])
    faces = points[np.reshape(model["groups"]["roof"], (-1, 3))]
    result, normals, area, indices = [], [], [], []
    for facet, part in enumerate(model["catchment"]["facets"]):
        for index in part["triangles"]:
            a, b, c = faces[index]
            normal = np.cross(b-a, c-a)
            size = np.linalg.norm(normal)
            n = ceil(sqrt(size/2 * 64))
            for i in range(n):
                for j in range(n-i):
                    for offset in ([1/3, 2/3] if i+j < n-1 else [1/3]):
                        result.append(a + (b-a)*(i+offset)/n + (c-a)*(j+offset)/n)
                        normals.append(normal/size)
                        indices.append(facet)
                        area.append(size/2 / n**2)
    world = np.asarray(result) * placement["scale"] + [placement["dx"], placement["dy"], model["baseAhd"]]
    return world, np.asarray(normals), np.asarray(area), np.asarray(indices)


def horizon(src, sites, direction, limit):
    """Independent 5 cm steps along a ray, on the same elevation cells."""
    grid = src["frame"]
    ground = np.asarray(src["ground"]).reshape(-1, src["stride"])
    hidden = np.zeros(len(sites), dtype=bool)
    if ground.max() < sites[:, 2].min():
        return hidden
    x = (sites[:, 0] - grid["west"])/grid["step"] + src["margin"]
    y = (grid["north"] - sites[:, 1])/grid["step"] + src["margin"]
    # A ray travels at most one cell horizontally in each chunk. Skip the
    # 5 cm tests where even the tallest adjacent cell is below its start.
    pad = np.pad(ground, 1, mode="edge")
    bound = np.lib.stride_tricks.sliding_window_view(pad, (3, 3)).max(axis=(-1, -2))
    distances = np.arange(0, limit, .05)
    length = round(grid["step"] / .05)
    dx, dy = direction[0]/grid["step"], -direction[1]/grid["step"]
    high = ground.max()
    for begin in range(0, len(distances), length):
        t = distances[begin]
        z = sites[:, 2] + t*direction[2]
        if z.min() > high:
            break
        upper = bound[(y + t*dy).astype(int), (x + t*dx).astype(int)]
        subset = np.flatnonzero((upper >= z) & ~hidden)
        if not len(subset):
            continue
        for step in distances[begin:begin+length]:
            row = (y[subset] + step*dy).astype(int)
            col = (x[subset] + step*dx).astype(int)
            hidden[subset] |= ground[row, col] >= sites[subset, 2] + step*direction[2]
    return hidden


def projected_shade(src, sites, normals, triangles, trees, position, radius):
    """Project along sunlight and compare heights using each occluder's plane."""
    az, el = (radians(position[key]) for key in ("azimuth", "altitude"))
    light = np.array([sin(az)*cos(el), cos(az)*cos(el), sin(el)])
    u = np.array([cos(az), -sin(az), 0])
    transform = np.stack([u, np.cross(light, u), light], axis=1)
    horizon_limit = radius / cos(el)
    blocked = (normals @ light <= 0) | horizon(src, sites, light, horizon_limit)
    xy = sites @ transform
    projected = triangles @ transform
    lo, hi = projected.min(axis=1), projected.max(axis=1)
    possible = ((hi >= xy.min(axis=0)).all(axis=1) & (lo[:, :2] <= xy[:, :2].max(axis=0)).all(axis=1))
    faces = projected[possible]
    tree = trees[possible]
    planes = np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0])
    ok = np.abs(planes[:, 2]) > 1e-10
    faces, tree, planes = faces[ok], tree[ok], planes[ok]
    index = shp.STRtree(shp.polygons(faces[:, :, :2]))
    receiver, occluder = index.query(shp.points(xy[:, :2]), predicate="intersects")
    gap = faces[occluder, 0] - xy[receiver]
    distance = np.einsum("ij,ij->i", gap, planes[occluder]) / planes[occluder, 2]
    hits = (distance > .001) & (distance <= horizon_limit)
    blocked[receiver[hits & ~tree[occluder]]] = True
    without = ~blocked
    blocked[receiver[hits & tree[occluder]]] = True
    return ~blocked, without


def verify(model, source):
    light = model["sunlight"]
    assert not light["unavailable"]
    sites, normals, area, indices = samples(model, source["placement"])
    surfaces, trees = [], []
    for mesh in source["meshes"]:
        positions = np.reshape(mesh["positions"], (-1, 3, 3)) + [0, 0, mesh["base"]]
        surfaces.append(positions)
        trees.extend([mesh["kind"] == "tree"]*len(positions))
    triangles = np.concatenate(surfaces)
    mask = np.asarray(trees)
    assert len(sites) > sum(f["samples"] for f in light["facets"])
    print("Roof samples", len(sites), "occluding triangles", len(triangles), flush=True)
    for season, positions in source["positions"].items():
        assert light["sampleMinutes"] == 1 and len(positions) == 541
        times = np.zeros((2, len(sites)))
        for i, position in enumerate(positions):
            sun = projected_shade(source, sites, normals, triangles, mask, position, light["radiusM"])
            times += np.asarray(sun) * (.5 if i in (0, 540) else 1)
        times /= 60
        diffs = []
        for i, f in enumerate(light["facets"]):
            selected = indices == i
            assert abs(area[selected].sum() - f["surfaceM2"]) < 1e-6
            for hours, key, bins in zip(times, ["hours", "withoutTreesHours"], ["areaM2", "withoutTreesM2"], strict=True):
                means = np.average(hours[selected], weights=area[selected])
                bins_by_time = np.bincount((hours[selected]*2).astype(int), weights=area[selected], minlength=19)
                diff = np.abs(np.cumsum((bins_by_time - np.asarray(f[season][bins]))[::-1])[::-1])
                diffs.append([abs(means - f[season][key]), diff[8], max(diff)])
        max_time, max_four, max_area = np.max(diffs, axis=0)
        print(season, "largest difference", f"{max_time:.4f} h and {max_four:.4f} m² at 4 h",
              f"({max_area:.4f} m² across all 19 thresholds)", flush=True)
        assert max_time < .05 and max_area < .6, diffs


if __name__ == "__main__":
    for key in ("29790", "vicmap-addr-53123881"):
        print("Checking model", key, flush=True)
        payload = subprocess.check_output(["node", "scripts/verify-roof-light.mjs", key], timeout=120)
        verify(get(f"/properties/{key}/model?includeSun=true&rainMm=1"), json.loads(payload))
