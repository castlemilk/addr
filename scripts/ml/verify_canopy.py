"""Check new shade and upwind sightlines using ray/box intersections.

The app and the check share the registered ground, current crown intervals,
roof heights and sun direction. The check builds no traversal path. It clips
each ray against all candidate cell boxes, then tests a continuous proposed
crown. This tests model arithmetic, with no claims about observed weather.
"""

import json
import sqlite3
import subprocess
from math import cos, radians, sin, tan
from urllib.parse import urlencode

import numpy as np

from .verify_property_api import get


def model(field, history):
    """Collect each opaque interval at each cell, checking source heights independently."""
    existing = dict(field["foliage"])
    db = sqlite3.connect("file:data/vicmap/tree-urban-mooroolbark.sqlite?mode=ro", uri=True)
    try:
        for match in field["matches"]:
            height, = db.execute("SELECT height FROM tree WHERE ufi=?", (match["ufi"],)).fetchone()
            assert height == match["historicalM"]
            if history:
                for cell, start in np.reshape(match["spans"], (-1, 2)):
                    for k in (start, start + 1):
                        base = match["base"]
                        existing[cell][k] = base + (existing[cell][k] - base) * height / match["estimatedM"]
    finally:
        db.close()
    terrain = np.asarray(field["ground"])
    surface = terrain.copy()
    for cell, value in field["roofs"]:
        surface[cell] = max(terrain[cell], value)
    crowns = np.full((len(terrain), max(map(len, existing.values()))), np.nan)
    for cell, values in existing.items():
        crowns[cell, :len(values)] = values
    cells = np.asarray(field["indices"])
    cells = cells[(cells >= 0) & ~np.isin(cells, [c for c, _ in field["roofs"]])]
    return terrain, surface, crowns, cells


def boxes(dx, dy, step):
    # Clip the horizontal segment to pairs of parallel slabs, independently
    # of visit order. Ignore zero-length corner contacts.
    offsets = np.arange(-40, 41)
    x, y = np.meshgrid(offsets, offsets)
    def clip(v, offset):
        a = step * (offset - .5) / (v if abs(v) > 1e-12 else 1e-14)
        b = step * (offset + .5) / (v if abs(v) > 1e-12 else 1e-14)
        return np.minimum(a, b), np.maximum(a, b)
    x0, x1 = clip(dx, x)
    y0, y1 = clip(dy, y)
    start = np.maximum(0, np.maximum(x0, y0))
    end = np.minimum(40, np.minimum(x1, y1))
    mask = end - start > 1e-9
    return x[mask], y[mask], start[mask], end[mask]


def visible(scene, field, trees, bearing, elevation, eye_height):
    ground, surface, crowns, cells = scene
    dx, dy = sin(radians(bearing)), -cos(radians(bearing))
    slope = tan(radians(elevation))
    step = field["frame"]["step"]
    stride = field["stride"]
    x, y, start, end = boxes(dx, dy, step)
    nearby = cells[:, None] + y * stride + x
    eye = ground[cells] + eye_height
    lo = eye[:, None] + slope * start
    hi = eye[:, None] + slope * end
    blocked = surface[nearby] >= lo
    for k in range(0, crowns.shape[1], 2):
        blocked |= (lo <= crowns[nearby, k+1]) & (hi >= crowns[nearby, k])
    existing = ~blocked.any(axis=1)
    if eye_height < 1:
        grad_x = (ground[cells+1] - ground[cells-1]) / (2 * step)
        grad_y = (ground[cells+stride] - ground[cells-stride]) / (2 * step)
        existing &= slope > dx * grad_x + dy * grad_y
    proposed = existing.copy()
    for tree in trees:
        centre = field["indices"][tree["cell"]]
        radius = tree["diameterM"] / 2
        vertical = (tree["heightM"] - tree["baseM"]) / 2
        a = step * (cells % stride - centre % stride) / radius
        b = step * (cells // stride - centre // stride) / radius
        c = (eye - ground[centre] - tree["baseM"] - vertical) / vertical
        u, v, w = dx / radius, dy / radius, slope / vertical
        # Solve for entry and exit on the infinite line. Require some
        # part of this interval to lie on the 40 m segment.
        quadratic = u*u + v*v + w*w
        linear = 2*(a*u + b*v + c*w)
        constant = a*a + b*b + c*c - 1
        disc = linear**2 - 4*quadratic*constant
        root = np.sqrt(np.maximum(disc, 0))
        proposed &= (disc < -1e-10) | (root < linear) | (-linear-root > 80*quadratic)
    return existing, proposed


def verify(key, history, proposal):
    payload = subprocess.check_output(["node", "scripts/verify-roof-light.mjs", key, "--canopy"], timeout=120)
    data = json.loads(payload)
    field = data["field"]
    scene = model(field, history)
    n = len(scene[-1])
    cell_area = field["frame"]["step"]**2
    matches = {match["ufi"]: match["historicalM"] for match in field["matches"]}

    def run(mode, **args):
        q = urlencode(dict(planting=json.dumps(proposal), historicalHeights=str(history).lower(), **args))
        report = get(f"/properties/{key}/scenarios/{mode}?{q}")
        assert len(matches) == len(report["canopy"]["matches"])
        assert {m["ufi"]: m["historicalM"] for m in report["canopy"]["matches"]} == matches
        assert report["result"]["sampleAreaM2"] == n * cell_area
        return report

    def sampled(grid):
        assert grid["origin"] == field["frame"]["origin"]
        values = np.asarray([v for v in grid["values"] if v is not None])
        assert values.size == n
        return values

    gains = []
    for season, positions in data["positions"].items():
        heat = run("heat", season=season, series="true", hour=15)
        trees = heat["canopy"]["planted"]
        effect = heat["canopy"]["impact"]
        duration = np.zeros(n)
        for i, (sun, point) in enumerate(zip(positions, heat["series"]["points"], strict=True)):
            before, after = visible(scene, field, trees, sun["azimuth"], sun["altitude"], .05)
            assert abs(point["retained"] - (~before).mean()*100) <= .00501
            assert abs(point["withTrees"] - (~after).mean()*100) <= .00501
            duration += (before & ~after) * (.5 if i in (0, 9) else 1)
            if i == 7:
                assert point["at"] == 15
                assert np.array_equal(before, sampled(effect["retainedGrid"]) > 0)
                assert np.array_equal(after, sampled(heat["result"]["grid"]) > 0)
                assert np.count_nonzero(before & ~after)*cell_area == effect["newShadeM2"]
        assert np.array_equal(duration, sampled(heat["duration"]["newShade"]))
        assert np.count_nonzero(duration >= 1)*cell_area == heat["duration"]["oneHourNewM2"]
        gains.append(float(duration.sum()*cell_area))

    for bearing in range(0, 360, 45):
        wind = run("wind", bearing=bearing)
        rays = [visible(scene, field, wind["canopy"]["planted"], bearing+offset, angle, 1.5)
                for offset in range(-30, 31, 10) for angle in range(0, 16, 5)]
        existing, proposed = np.mean(rays, axis=0) * 100
        np.testing.assert_allclose(sampled(wind["canopy"]["impact"]["retainedGrid"]), existing, atol=.00501)
        np.testing.assert_allclose(sampled(wind["result"]["grid"]), proposed, atol=.00501)
    print(key, n, "points,", len(matches), "source heights,", n*8*28, "wind rays, summer/winter m²·h", gains, flush=True)


if __name__ == "__main__":
    verify("30288", False, [dict(lon=145.311376994, lat=-37.790938718, heightM=8, diameterM=6, baseM=2)])
    # Partly overlapping crowns with different clearances on a sloping site.
    verify("29790", True, [
        dict(lon=145.312608143, lat=-37.790228503, heightM=8, diameterM=6, baseM=2),
        dict(lon=145.312630878, lat=-37.790228503, heightM=5, diameterM=3, baseM=.5),
    ])
