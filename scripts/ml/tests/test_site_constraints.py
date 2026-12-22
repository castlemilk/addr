"""Planning evidence from synthetic district records. No network or installed release."""

import hashlib
import json
import sqlite3

import pytest
import shapely as shp
from scripts.ml import site_constraints as sites
from scripts.ml import site_frontage
from scripts.ml import vicmap_constraints as vic
from scripts.ml.street_frontage import LAT, LON, X, Y
from shapely.geometry import mapping


def point(x, y):
    return LON + x / X, LAT + y / Y


def box(left=0, bottom=0, right=20, top=20):
    return shp.box(*point(left, bottom), *point(right, top))


def feature(g, **attrs):
    return {"geometry": mapping(g), "properties": attrs}


def zone(g, ufi, date="2021-01-01", code="GRZ1"):
    return feature(
        g,
        zone_code=code,
        zone_status="g",
        zone_description="Residential",
        lga="YARRA RANGES",
        gaz_begin_date=date,
        ufi=ufi,
    )


def planning(zones, overlays=()):
    return sites.Planning(
        {sites.ZONE: zones, sites.OVERLAY: overlays, vic.BPA: [], vic.HERITAGE: []},
        box(-50, -50, 60, 60),
    )


def test_coverage_dissolves_per_code_without_losing_sources_dates_and_edges():
    lot = box()
    index = planning(
        [
            zone(box(right=12), 1),
            zone(box(left=5, right=13), 2),
            zone(box(left=11, right=19.95), 3, "2022-02-02"),
            zone(box(left=19.95), 4, code="TRZ3"),
            zone(box(left=20, right=21), 5),
        ],
        [zone(box(right=4), 6, code="SBO")],
    )
    site = index.for_lot(lot)
    assert site["zoneM2"] == pytest.approx(400)
    combined, edge, overlay = site["controls"]
    assert combined["gazetted"] == "" and combined["sourceIds"] == ["1", "2", "3"]
    large, other = combined["parts"]
    assert large["sourceIds"] == ["1", "2"] and large["areaM2"] == pytest.approx(260)
    assert other["gazetted"] == "2022-02-02"
    assert not combined["small"] and edge["small"] and edge["areaM2"] == pytest.approx(1)
    assert overlay["layer"] == sites.OVERLAY
    search = {}
    sites.record_coverage(search, "site", lot, site["controls"])
    [(key, size, percent, geometry, repairs)] = search["GRZ1"]["matches"]
    assert not repairs
    assert sites.area(shp.from_geojson(json.dumps(geometry))) == pytest.approx(399)
    assert key == "site" and size == pytest.approx(399) and percent == pytest.approx(99.75)
    assert search["TRZ3"]["matches"][0][2] == pytest.approx(0.25)
    assert search["SBO"]["matches"][0][2] == pytest.approx(20)
    assert index.for_lot(box(left=80, right=90)) is None


def test_compound_site_excludes_hole_and_disconnected_piece():
    lot = shp.union_all([box().difference(box(5, 5, 15, 15)), box(25, 0, 30, 10)])
    site = planning([zone(box(), 4), zone(box(6, 6, 14, 14), 5, code="TRZ3")]).for_lot(lot)
    assert site["zoneM2"] == pytest.approx(300)
    [control] = site["controls"]
    assert control["percent"] == pytest.approx(100 * 300 / 350)
    assert len(control["geometry"]["coordinates"]) == 2


def test_collapsed_source_and_unchecked_ordinance_are_not_guessed():
    collapsed = zone(shp.Polygon([point(2, 3)] * 4), 1)
    index = planning([collapsed])
    assert index.for_lot(box()) is None
    assert index.for_lot(box(left=5))["controls"] == []
    with pytest.raises(ValueError, match="Unusable"):
        sites.valid(collapsed["geometry"])
    draft = zone(box(), 4)
    draft["properties"]["zone_status"] = "draft"
    with pytest.raises(ValueError, match="status"):
        planning([draft])
    assert sites.ordinance("YARRA RANGES", "GRZ1").endswith("yran/ordinanceNumber/32.08-s1")
    assert not sites.ordinance("YARRA RANGES", "GRZ999")
    assert not sites.ordinance("UNVERIFIED", "GRZ1")


def test_street_edges_recover_actual_vertices_only_on_one_exterior():
    a, b = point(0, 0), point(20, 0)
    ring = [a, point(10, 0.15), b, point(20, 20), point(0, 20)]
    side = {"front": [a, b], "roadId": 17, "name": "Main", "reserveIds": ["27"]}
    [edge] = sites.street_edges(shp.Polygon(ring), [side])
    assert list(edge["geometry"]["coordinates"]) == ring[:3]
    assert edge["method"] == "profile" and edge["reservePfis"] == ["27"]
    assert edge["boundaryPfis"] == []
    assert edge["lengthM"] > 20
    ring[1] = point(10, 1)
    assert not sites.street_edges(shp.Polygon(ring), [side])
    assert not sites.street_edges(box(), [{**side, "front": [a, point(20, 20)]}])
    assert not sites.street_edges(box(), [{**side, "front": [point(1, 0), b]}])


def test_road_reserve_keeps_curve_and_requires_independent_agreement():
    # Neither a straight chord nor the parcel vertices should replace the site.
    a, bend, b = point(0, 0), point(10, 4), point(20, 0)
    site_curve = [a, point(10, 4.05), b]
    lot = shp.Polygon([*site_curve, point(20, 20), point(0, 20)])
    land = shp.Polygon([a, bend, b, point(20, -20), point(0, -20)])
    reserve = feature(land, pfi="18", z_level="G", intersection="N")
    axis = feature(
        shp.LineString([point(0, -8), point(20, -8)]),
        pfi=2345,
        road_seal="1",
        div_rd="U",
        vehicular_access="1",
        feature_type_code="road",
        road_status="O",
        ezi_road_name="MAIN COURT",
    )
    lines = [
        dict(pfi=n, roadAlignment=True, disparity=False, geometry=mapping(shp.LineString(pair)))
        for n, pair in [("7", [a, bend]), ("5", [b, bend])]
    ]
    parcel = {"cadastreStatus": "matched", "boundaries": lines}

    def reader(roads=None, reserves=None):
        return site_frontage.ReserveEdges(
            {
                "tr_road": [axis] if roads is None else roads,
                "road_casement_polygon": [reserve] if reserves is None else reserves,
            }
        )

    names = {"MAIN COURT"}
    index = reader()
    match = index.find(lot, parcel, names)
    assert list(match["geometry"]["coordinates"]) == site_curve
    assert match["lengthM"] > 21 and match["method"] == "roadReserve"
    assert match["boundaryPfis"] == ["5", "7"] and match["reservePfis"] == ["18"]
    assert match["roadId"] == 2345 and match["road"] == "MAIN COURT"
    assert not index.find(box(), parcel, names)  # endpoints agree but the path does not
    assert not index.find(lot, parcel, {"OTHER ROAD"})
    assert not index.find(lot, parcel, names | {"OTHER ROAD"})
    assert not index.find(lot, dict(parcel, cadastreStatus="partial"), names)
    assert not reader(roads=[]).find(lot, parcel, names)
    assert not reader(reserves=[]).find(lot, parcel, names)
    assert not reader(reserves=[reserve, reserve]).find(lot, parcel, names)
    other = dict(axis, properties=dict(axis["properties"], pfi=88, ezi_road_name="OTHER ROAD"))
    assert not reader(roads=[axis, other]).find(lot, parcel, names)
    for field, value in (("road_status", "C"), ("road_seal", "2"), ("vehicular_access", "0")):
        road = dict(axis, properties={**axis["properties"], field: value})
        assert not reader(roads=[road]).find(lot, parcel, names)
    assert not reader(reserves=[dict(reserve, geometry=mapping(lot))]).find(lot, parcel, names)
    lines[1]["disparity"] = True
    assert not index.find(lot, parcel, names)


def parcel(pid, geometry, level="G"):
    return feature(
        geometry,
        parcel_pfi=pid,
        parcel_ufi=pid + "u",
        spi="1\\PS01",
        z_level=level,
        horiz_pos_uncertainty=0.1,
    )


def boundary(a, b, number):
    return feature(
        shp.LineString([point(*a), point(*b)]),
        pfi=str(number),
        ufi=number,
        parcel="Y",
        horiz_pos_uncertainty=0.1,
        survey_disparity="Y",
        road_align="N",
        from_pfi=str(a),
        from_survey_x=145.0 if a == (0, 0) else None,
        from_survey_y=-37.8 if a == (0, 0) else None,
        to_pfi=str(b),
        to_survey_x=145.0 if b == (0, 0) else None,
        to_survey_y=-37.8 if b == (0, 0) else None,
    )


def cadastre(pieces, links=None, lines=()):
    return sites.Cadastre(
        {vic.PARCEL: pieces, vic.BOUNDARY: lines},
        [
            {"property_pfi": prop, "parcel_pfi": pid, "ufi": f"u{i}"}
            for i, (prop, pid) in enumerate(links or [("1", "a")])
        ],
    )


def test_repair_flags_follow_original_records_even_when_parcel_is_withheld():
    crossed = shp.Polygon([point(0, 0), point(4, 4), point(0, 4), point(4, 0)])
    index = planning([zone(crossed, 1), zone(box(left=5), 2, "2022-02-02")])
    [control] = index.for_lot(box())["controls"]
    assert control["areaM2"] == pytest.approx(308)
    assert control["sourceIds"] == ["1", "2"] and control["repairedSourceIds"] == ["1"]
    assert [p["repairedSourceIds"] for p in control["parts"]] == [["1"], []]
    search = {}
    sites.record_coverage(search, "one", box(), [control])
    assert search["GRZ1"]["matches"][0][4] == ["1"]
    result = cadastre([parcel("a", crossed)]).for_lot(box(), ["1"])
    assert result["cadastreStatus"] == "mismatch"
    [record] = result["parcels"]
    assert record["sourceRepaired"] and "geometry" not in record


def test_parcel_join_keeps_shared_units_and_interior_boundary_once():
    corners = [(0, 0), (20, 0), (20, 20), (0, 20), (0, 0)]
    lines = [boundary(a, b, i) for i, (a, b) in enumerate(zip(corners, corners[1:], strict=False))]
    lines.extend([boundary((10, 0), (10, 20), 4), boundary((20, 0), (21, 0), 5)])
    parcels = [parcel("a", box(right=10)), parcel("b", box(left=10))]
    index = cadastre(parcels, [("1", "a"), ("2", "a"), ("2", "b")], lines)
    result = index.for_lot(box(), ["2", "1"])
    assert result["cadastreStatus"] == "matched"
    assert result["parcels"][0]["propertyPfis"] == ["1", "2"]
    assert len(result["parcels"]) == 2 and len(result["boundaries"]) == 5
    assert result["fieldnotePoints"] == 1
    assert result["boundaries"][0]["from"]["lonGda94"] == 145
    assert result["boundaries"][0]["disparity"]
    assert result["unmappedBoundaryM"] < 0.01
    assert index.for_lot(box(), ["3"])["cadastreStatus"] == "incomplete"


def test_displaced_or_vertical_records_do_not_supply_lines():
    row = boundary((0, 0), (20, 0), 1)
    for item, reason in [
        (parcel("b", box()), "incomplete"),
        (parcel("a", box(top=19.7)), "mismatch"),
        (parcel("a", box(), "B"), "vertical"),
    ]:
        result = cadastre([item], lines=[row]).for_lot(box(), ["1"])
        assert result["cadastreStatus"] == reason
        assert not result["boundaries"] and all("geometry" not in p for p in result["parcels"])
    partial = cadastre([parcel("a", box())], lines=[row]).for_lot(box(), ["1"])
    assert partial["cadastreStatus"] == "partial"
    assert partial["unmappedBoundaryM"] == pytest.approx(60, abs=0.001)
    with pytest.raises(ValueError, match="coordinates"):
        sites.endpoint({"from_survey_x": 123456.0, "from_survey_y": 654321.0}, "from")


def test_spatial_page_rejects_wrong_crs_counts_order_and_status():
    payload = {
        "type": "FeatureCollection",
        "crs": {"properties": {"name": "urn:ogc:def:crs:EPSG::4326"}},
        "numberMatched": 1,
        "numberReturned": 1,
        "timeStamp": "2026-12-12T04:00:00Z",
        "features": [feature(box(), parcel_ufi=51, parv_ufi=61, status="A")],
    }

    def check(data, previous=None):
        return vic.checked(vic.PARCEL, json.dumps(data), 0, 1, previous)

    assert check(payload)[2] == (51, 61)
    for override in [
        {"numberMatched": 2},
        {"numberReturned": 0},
        {"crs": {"properties": {"name": "0"}}},
    ]:
        with pytest.raises(ValueError, match="Incomplete"):
            check({**payload, **override})
    with pytest.raises(ValueError, match="unordered"):
        check(payload, (51, 61))
    payload["features"][0]["properties"]["status"] = "P"
    with pytest.raises(ValueError, match="status"):
        check(payload)


def test_parcel_links_reject_unrequested_or_repeated_pairs(tmp_path):
    register = tmp_path / "register.sqlite"
    with sqlite3.connect(register) as db:
        db.execute("CREATE TABLE property(id TEXT)")
        db.execute("INSERT INTO property VALUES ('VIC:101')")
    path = tmp_path / f"{vic.LINKS}-0.json"
    link = {"property_pfi": "101", "parcel_pfi": "201", "ufi": "301"}

    def write(links):
        path.write_text(
            json.dumps(
                {
                    "type": "FeatureCollection",
                    "timeStamp": "2026-12-12T04:00:00Z",
                    "features": [{"properties": p} for p in links],
                    "numberMatched": len(links),
                    "numberReturned": len(links),
                }
            )
        )
        return vic.relationship_pages(tmp_path, register=register)

    assert write([link])[0] == [link]
    for invalid in [[link, link], [{**link, "property_pfi": "999"}]]:
        with pytest.raises(ValueError, match="relationship"):
            write(invalid)


def test_frozen_download_hash_required(tmp_path):
    manifest = b'{"example":"only"}'
    key = hashlib.sha256(manifest).hexdigest()[:16]
    (tmp_path / "current").write_text(key)
    folder = tmp_path / key
    folder.mkdir()
    (folder / "sources.json").write_bytes(manifest)
    assert vic.read(tmp_path, lambda _: ([], json.loads(manifest)))[2] == key
    with pytest.raises(ValueError, match="differ"):
        vic.read(tmp_path, lambda _: ([], {}))
    (folder / "sources.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="hash"):
        vic.read(tmp_path)
