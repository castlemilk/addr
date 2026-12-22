"""Independent checks shared by the public hydro and local drainage maps."""

import numpy as np
import shapely as shp
from pyproj import Geod


def search_pairs(lots, features, scale, bounds):
    """Query a wider window than the app, then solve the inverse geodesic.

    Derive the two limiting district scales numerically from GRS80 arcs.
    Compare a second, central projection to catch cutoffs that depend on
    which points were selected along long edges.
    """
    geod = Geod(ellps="GRS80")
    west, south, _, north = bounds

    def arc_scale(lat):
        east = geod.inv(west - .0005, lat, west + .0005, lat)[2]
        up = geod.inv(west, lat - .0005, west, lat + .0005)[2]
        return np.array([east, up]) * 1000

    lower = np.minimum(arc_scale(south), arc_scale(north))
    assert np.max(150 * scale / lower) < 152
    idx, lot = shp.STRtree(lots).query(features, predicate="dwithin", distance=152)
    old = shp.distance(features[idx], lots[lot])
    touching = shp.intersects(features[idx], lots[lot])

    def geodesic(metres):
        ratio = metres / scale
        first = shp.transform(lots, lambda xy: xy * ratio)
        second = shp.transform(features, lambda xy: xy * ratio)
        lines = shp.shortest_line(first[lot], second[idx])
        ends = shp.get_coordinates(lines).reshape(-1, 2, 2) / metres + bounds[:2]
        a, b = ends[:, 0, :], ends[:, 1, :]
        # Identical endpoints can return sub-nanometre residuals in inv.
        # Test actual contact as a topological predicate in the source frame.
        assert np.array_equal(a[touching], b[touching])
        return np.where(touching, 0, geod.inv(a[:, 0], a[:, 1], b[:, 0], b[:, 1])[2])

    dist = geodesic(lower)
    mid = geodesic(arc_scale((south+north)/2))
    for limit in (0, 30, 100, 150):
        assert np.array_equal(dist <= limit, mid <= limit), ("Projection-sensitive matches", limit)
    print(len(idx), "candidate pairs,", int(np.sum((old <= 150) != (dist <= 150))),
          "changes at 150 m from register scale. Largest separation from second nearest-point check (m)",
          round(float(np.max(np.abs(mid-dist))), 6))
    keep = dist <= 150
    # Display windows are rectangular. Measure polygon areas in the same
    # register frame as before, independent of the new proximity calculation.
    padding = np.tile(150 * scale / lower, 2) * [-1, -1, 1, 1]
    windows = shp.box(*(shp.bounds(lots) + padding).T)
    return idx[keep], lot[keep], dist[keep], windows


def check_gaps(gaps, lengths, lots, features, register):
    """Test the exported endpoints against uncut source geometry and inverse lengths."""
    if len(gaps):
        segments = np.asarray(gaps)
        assert segments.shape == (len(gaps), 2, 2)
        a, b = segments[:, 0, :], segments[:, 1, :]
        assert np.all(shp.distance(shp.points(register(a)), shp.boundary(lots)) < 1e-6)
        assert np.all(shp.distance(shp.points(register(b)), features) < 1e-6)
        measured = Geod(ellps="GRS80").inv(a[:, 0], a[:, 1], b[:, 0], b[:, 1])[2]
        np.testing.assert_allclose(measured, lengths, rtol=0, atol=1e-6)
    print(len(gaps), "measured gaps checked against both source geometries and GRS80 inverse lengths")
