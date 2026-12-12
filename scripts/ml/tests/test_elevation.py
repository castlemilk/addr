"""Check north, vertical datum, metre scale, crop gaps and source completeness offline."""

import io
import json

import numpy as np
import pytest
import shapely as shp
from PIL import Image
from scripts.ml import vicmap_elevation as feed
from scripts.ml.elevation_index import lot_elevation, png, profile
from scripts.ml.terrain import Contours, Grid, Triangles, geographic, mpp, pixel, to_lonlat
from shapely.geometry import box

X, Y = map(int, pixel(145.312523, -37.79044))
UNIT = mpp(Y)


def line(z, x0, x1, y):
    return {
        "properties": {"altitude": z},
        "geometry": {"type": "LineString", "coordinates": to_lonlat([(x0, y), (x1, y)])},
    }


def hillside(slope=0.1):
    y, _ = np.mgrid[0:64, 0:64]
    grid = Grid(X, Y, 100 + (y + 0.5) * slope * UNIT)
    parcel = box(X + 15, Y + 15, X + 37, Y + 40)
    contours = Contours([line(104, X + 5, X + 60, Y + 4 / (0.1 * UNIT))])
    street = {
        "length": 22 * UNIT,
        "name": "EXAMPLE ROAD",
        "front": to_lonlat([(X + 15, Y + 40), (X + 37, Y + 40)]),
    }
    return grid, parcel, contours, street


@pytest.mark.parametrize("slope,bearing", [(0.1, 0), (-0.15, 180)])
def test_street_section_uses_true_horizontal_metres(slope, bearing):
    grid, parcel, contours, street = hillside(slope)
    e = lot_elevation(parcel, grid, contours, [street])
    assert e["bearing"] == bearing
    assert e["grade"] == pytest.approx(abs(slope) * 100, abs=0.01)
    assert e["high"] - e["low"] == pytest.approx(25 * UNIT * abs(slope), abs=0.02)
    front, fall = e["profiles"]
    assert front["street"] == street["name"]
    assert front["length"] == pytest.approx(25 * UNIT, abs=0.01)
    assert front["samples"][0] - front["samples"][-1] == pytest.approx(slope * 25 * UNIT, abs=0.02)
    assert fall["samples"][0] > fall["samples"][-1]
    assert (
        fall["ends"][0][1] < fall["ends"][1][1]
        if slope > 0
        else fall["ends"][0][1] > fall["ends"][1][1]
    )
    assert len(e["contours"]) == 1
    a, b = e["contours"][0]["lines"][0]
    assert pixel(*a)[0] == pytest.approx(X + 15, abs=0.001)
    assert pixel(*b)[0] == pytest.approx(X + 37, abs=0.001)


def test_courtyard_and_abstention():
    grid, lot, contours, street = hillside()
    void = box(X + 22, Y + 20, X + 30, Y + 28)
    cut = lot.difference(void)
    profile_a = lot_elevation(cut, grid, contours, [street])["profiles"][0]
    assert profile_a["length"] == pytest.approx(12 * UNIT, abs=0.01)
    assert len(contours.clipped(cut)[0]["lines"]) == 2
    assert profile(cut, grid, np.array([X + 26, Y + 55]), [0, -1], "OUTSIDE") is None
    assert (
        lot_elevation(shp.MultiPolygon([lot, box(X, Y, X + 1, Y + 1)]), grid, contours, []) is None
    )
    grid.values[25, 25] = np.nan
    assert lot_elevation(lot, grid, contours, [street]) is None
    assert lot_elevation(cut, grid, contours, []) is not None
    flat, _, _, _ = hillside(0)
    assert lot_elevation(lot, flat, contours, []) is None
    gentle, _, _, _ = hillside(0.01)
    assert lot_elevation(lot, gentle, contours, [])["bearing"] is None


def test_refuse_a_thin_strip_even_with_many_interior_points():
    grid, _, contours, _ = hillside()
    # Two rows by 48 columns give a full-rank, poorly supported plane.
    strip = box(X + 4, Y + 24, X + 52, Y + 26)
    assert lot_elevation(strip, grid, contours, []) is None
    grid, parcel, contours, _ = hillside(0.009)
    site = lot_elevation(parcel, grid, contours, [])
    assert site["bearing"] is None
    (section,) = site["profiles"]
    assert section["street"] is None
    assert section["length"] == pytest.approx(25 * UNIT, abs=0.01)


def test_interpolate_known_slope_and_refuse_gap():
    lines = [line(100 + i, X, X + 15, Y + i * 6) for i in range(4)]
    lines.append(line(100, X + 1, X + 1, Y))
    c = Contours(lines)
    assert c.discarded == 1
    tri = Triangles(c, UNIT)
    result = tri.at(np.array([[X + 4, Y + 3], [X + 3, Y + 12], [X + 30, Y]]))
    assert result[:2] == pytest.approx([100.5, 102], abs=0.001)
    assert np.isnan(result[2])
    gap = Triangles(Contours([lines[0], line(102, X, X + 15, Y + 150)]), UNIT)
    assert np.isnan(gap.at(np.array([[X + 4, Y + 55]]))[0])


def test_pixel_centre_roundtrip_and_encoding():
    x, y = pixel(145.312523, -37.79044)
    assert geographic(x, y) == pytest.approx((145.312523, -37.79044), abs=1e-10)
    v = np.array([[99.92, 100.21], [98.06, 98.72]])
    assert Grid(X, Y, v).sample([[X + 0.5, Y + 0.5], [X + 1, Y + 1]]) == pytest.approx(
        [v[0, 0], v.mean()]
    )
    r, g, b = np.asarray(Image.open(io.BytesIO(png(v)))).astype(int).transpose(2, 0, 1)
    z = (65536 * r + g * 256 + b) / 10 - 10000
    assert np.max(np.abs(v - z)) < 0.051


def test_vicmap_pages_cannot_repeat_or_end_early(tmp_path, monkeypatch):
    monkeypatch.setattr(feed, "PAGE", 1)

    def write(offset, ufi):
        f = line(100, X, X + 2, Y + offset)
        f["properties"]["ufi"] = ufi
        response = {
            "type": "FeatureCollection",
            "timeStamp": "2026-01-01",
            "crs": {"properties": {"name": "urn:ogc:def:crs:EPSG::4326"}},
            "features": [f],
            "numberMatched": 2,
            "numberReturned": 1,
        }
        (tmp_path / f"{feed.CONTOURS}-{offset}.json").write_text(json.dumps(response))

    write(0, 23)
    with pytest.raises(FileNotFoundError):
        feed.pages(feed.CONTOURS, tmp_path, False)
    write(1, 23)
    with pytest.raises(ValueError, match="repeated"):
        feed.pages(feed.CONTOURS, tmp_path, False)
    write(1, 24)
    _, pages = feed.pages(feed.CONTOURS, tmp_path, False)
    assert len(pages) == 2 and pages[0]["sha256"] != pages[1]["sha256"]
