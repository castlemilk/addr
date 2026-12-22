import json

import numpy as np
import pytest
import shapely as shp
from scripts.ml import urban_heat as heat

BLOCK = {
    "MB_CODE16": "20653860000",
    "UHI18_M": 0,
    "OBJECTID": 1,
    "PERANYVEG": 28,
    "PERGRASS": 3,
    "PERSHRUB": 4,
    "PERANYTREE": 21,
    "PERTR03_10": 8,
    "PERTR10_15": 13,
    "PERTR15PL": 0,
}


def test_fixed_extent_requests():
    assert "geometryType=esriGeometryEnvelope" in heat.url(heat.BLOCKS)
    assert "returnIdsOnly=true" in heat.url(heat.SUBURBS, ids=True)
    assert "outSR=3111" in heat.url(heat.BLOCKS, native=True)
    assert "outSR=4326" in heat.url(heat.BLOCKS)


def test_validate_mapped_values():
    assert heat.reading(BLOCK, heat.BLOCKS)["excessC"] == 0
    assert heat.reading(BLOCK | {"UHI18_M": -1}, heat.BLOCKS)["excessC"] == -1
    for change in [
        {"MB_CODE16": 20653860000},
        {"UHI18_M": None},
        {"PERGRASS": 1},
        {"UHI18_M": float("nan")},
        {"PERANYTREE": 22},
        {"PERTR15PL": -1},
        {"PERANYVEG": 101},
    ]:
        with pytest.raises(ValueError):
            heat.reading(BLOCK | change, heat.BLOCKS)


def test_missing_rows_and_overlaps(tmp_path):
    region = shp.box(145.31, -37.79, 145.32, -37.78)
    features = [
        {
            "type": "Feature",
            "id": i,
            "properties": BLOCK | {"OBJECTID": i, "MB_CODE16": str(20653860000 + i)},
            "geometry": shp.geometry.mapping(region),
        }
        for i in (1, 2)
    ]
    (tmp_path / "55.ids.json").write_text(
        json.dumps({"objectIdFieldName": "OBJECTID", "objectIds": [1, 2]})
    )
    for items in [features[:1], [features[0]] * 2, features]:
        (tmp_path / "55.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": items})
        )
        with pytest.raises(ValueError):
            heat.read_layer(heat.BLOCKS, tmp_path, False)


def test_geometry_keeps_pin_and_lot_results_independent():
    left = shp.box(0, 0, 2, 2).difference(shp.box(0.5, 0.5, 1.5, 1.5))
    right = shp.box(2, 0, 4, 2)
    regions = np.array([left, right])
    values = [{"code": "a"}, {"code": "b"}]
    points = shp.points([[1, 1], [0.1, 1], [2, 1], [3.1, 1], [4.1, 1]])
    assert heat.pins_in(points, regions, values) == [None, "a", "boundary", "b", None]
    assert len(heat.preview(left)) == 2
    assert len(heat.preview(shp.union_all([left, shp.box(5, 0, 6, 1)]))) == 3
    sites = np.array(
        [
            shp.box(0, 0, 2, 2),
            shp.box(0.75, 0.75, 1.25, 1.25),
            shp.box(1.5, 0, 2.5, 2),
            shp.box(3, 0, 4, 2),
            shp.box(4, 0, 5, 1),
            shp.box(2 - 0.00001, 0, 3, 1),
        ]
    )
    shares = heat.lot_shares(sites, regions, values)
    assert shares[:5] == [[["a", 75]], [], [["a", 50], ["b", 50]], [["b", 100]], []]
    assert shares[5][1][0] == "a" and 0 < shares[5][1][1] < 0.01
    assert sum(p[1] for p in shares[5]) == 100
