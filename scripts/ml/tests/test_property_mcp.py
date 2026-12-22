"""The local property adapter can only read dedicated paths on the selected loopback origin."""

from __future__ import annotations

import asyncio
import json
from email.message import Message

import pytest
from mcp.server.mcpserver.exceptions import ResourceError, ToolError, UnexpectedToolError
from scripts.ml import property_mcp as api


@pytest.mark.parametrize("url", [
    "https://example.org", "http://example.org:3091", "http://127.0.0.1:3091/other",
    "http://user:credential@localhost:3091", "http://localhost:3091?token=secret",
    "http://localhost:0", "http://[::1]:65536", "file:///tmp/data",
])
def test_local_origin_only(monkeypatch, url):
    monkeypatch.setenv("ADDR_PROPERTY_API_URL", url)
    with pytest.raises(ToolError) as failure:
        api._target()
    assert url not in str(failure.value)


@pytest.mark.parametrize(("url", "expected"), [
    ("http://127.0.0.1:3091/", ("127.0.0.1", 3091)), ("http://localhost:3008", ("127.0.0.1", 3008)),
    ("http://[::1]:3095", ("::1", 3095)),
])
def test_target(monkeypatch, url, expected):
    monkeypatch.setenv("ADDR_PROPERTY_API_URL", url)
    assert api._target() == expected


def test_read_defaults_and_failures(monkeypatch):
    calls = []
    monkeypatch.delenv("ADDR_PROPERTY_API_URL", raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://other.example:3128")
    headers = Message()
    headers["Content-Type"] = "application/json"
    headers["Location"] = "https://other.example/secret"
    body = b'{"ok":true}'
    status = 200

    class Stub:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 3008)
            assert 0 < timeout < 90

        def request(self, verb, path, headers):
            assert verb == "GET" and set(headers) == {"Accept"}
            calls.append(path)

        def getresponse(self):
            self.status = status
            self.headers = headers
            return self

        def read(self, limit):
            assert limit == api.MAX_BYTES + 1
            return body[:limit]

        def close(self):
            pass

    monkeypatch.setattr(api.http.client, "HTTPConnection", Stub)
    assert api._read("/search", {"q": "a/b ?&", "lat": None}) == {"ok": True}
    assert calls == ["/api/v1/search?q=a%2Fb+%3F%26"]
    for code in [302, 400, 404, 422, 503]:
        status = code
        with pytest.raises(ToolError) as failure:
            api._read("", {})
        assert "secret" not in str(failure.value)
    assert calls[1:] == ["/api/v1"] * 5
    status = 422
    with pytest.raises(ToolError, match="list_suburb_properties"):
        api._read("/sites", {"salCode": "20766", "streetName": "Harbour Esplanade"})
    with pytest.raises(ToolError, match="planning.options"):
        api._read("/sites", {"salCode": "21755", "zoneCode": "GRZ9"})
    with pytest.raises(ToolError, match="get_ground_section without version"):
        api._read("/properties/29790/ground-section", {"version": "0" * 24})
    with pytest.raises(ToolError, match="get_station_wind without version"):
        api._read("/properties/28756/station-wind", {"version": "0" * 24})
    status = 200
    for invalid in [b"not json", b"[]", b"x" * (api.MAX_BYTES + 1)]:
        body = invalid
        with pytest.raises(ToolError):
            api._read("", {})


def test_review_and_standalone_share_safe_tools(monkeypatch):
    from scripts.ml.mcp_server import server as review

    async def exercise():
        server = api.property_server()
        standalone = {t.name: t for t in await server.list_tools()}
        combined = {t.name: t for t in await review.list_tools()}
        assert len(standalone) == 25
        assert all(t.input_schema == combined[name].input_schema and t.annotations == api.READ
                   for name, t in standalone.items())
        assert "search_addresses" in combined
        calls = []

        def stub(path, options):
            calls.append((path, options))
            return {"result": {"grid": {"values": [5]}, "sampleAreaM2": 1}}

        monkeypatch.setattr(api, "_read", stub)
        name = "explore_property_scenario"
        options = {"key": "vicmap-addr-50998190", "scenario": "wind", "bearing": 0, "trees": False}
        result = await server.call_tool(name, options)
        assert result.structured_content == {"result": {"sampleAreaM2": 1}}
        assert calls[0][0] == "/properties/vicmap-addr-50998190/scenarios/wind"
        assert calls[0][1]["trees"] is False and calls[0][1]["bearing"] == 0
        complete = await review.call_tool(name, {**options, "include_grid": True})
        assert complete.structured_content["result"]["grid"]["values"] == [5]
        async def rejected(tool, arguments):
            # The server raises ToolError. The stdio client receives isError.
            with pytest.raises(ToolError) as error:
                await server.call_tool(tool, arguments)
            assert not isinstance(error.value, UnexpectedToolError)

        for arguments in [{"rise": 1}, {"bearing": 360}, {"trees": 2}, {"key": "../../file"}, {"key": "0"}]:
            await rejected(name, {**options, **arguments})
        tree = {"lon": 145.31, "lat": -37.79, "height_m": 8, "diameter_m": 6, "base_m": 2}
        planted = {**options, "trees": True, "planting": [tree], "historical_heights": True}
        await server.call_tool(name, planted)
        assert calls[-1][1]["historicalHeights"]
        assert json.loads(calls[-1][1]["planting"]) == [
            {"lon": 145.31, "lat": -37.79, "heightM": 8, "diameterM": 6, "baseM": 2}]
        for bad in ([], [tree] * 9, [{**tree, "base_m": 8}], [{**tree, "height_m": True}], [{**tree, "role": "test"}]):
            await rejected(name, {**options, "planting": bad})
        await rejected(name, {"key": "1", "scenario": "flood", "planting": [tree]})
        await rejected("get_property", {"key": "29785", "include_history": "false"})
        await rejected("get_property_layer", {"key": "1", "layer": "../file"})
        await rejected("compare_properties", {"metric": "grade", "limit": 101})
        await rejected("compare_properties", {"metric": "grade", "offset": -1})
        await rejected("compare_properties", {"metric": "grade", "maximum": "3"})
        await rejected("get_property_layer", {"key": "1", "layer": "trees", "offset": -1})
        await rejected("find_properties", {"q": "Cambridge", "lat": -37})
        await rejected("compare_properties", {"metric": "lot", "overlap": "any"})
        await rejected("query_sites", {"bbox": "0,1,2,3", "polygon": [[0, 1], [0, 2], [1, 1]]})
        await rejected("search_suburbs", {"postcode": "800"})
        await rejected("search_suburbs", {"minimum": 10, "maximum": 0})
        await rejected("get_suburb_profile", {"sal": "../21755"})
        await rejected("get_suburb_boundary", {"sal": "21755", "version": "old"})
        await rejected("list_suburb_properties", {"sal": "21755", "limit": 201})
        await rejected("compare_suburbs", {"codes": "21755,21755"})
        await rejected("get_property_comparables", {"key": "../data"})
        await rejected("get_property_valuation", {"key": "0"})
        await rejected("query_sites", {"max_grade": 0, "min_grade": 2})
        await rejected("query_sites", {"min_lot_m2": 1, "max_lot_m2": 0})
        await rejected("query_sites", {"max_coverage_percent": 101})
        await rejected("query_sites", {"canopy_below": 101})
        await rejected("query_sites", {"street_name": " "})
        await rejected("query_sites", {"min_photo_percent": 100.001})
        await rejected("query_sites", {"utility_layer": "yvw_sewer_access"})
        await rejected("query_sites", {"utility_inset": "retained"})
        await rejected("query_sites", {"utility_digest": "d" * 64})
        await rejected("query_sites", {"utility_layer": "ga_power_lines", "utility_inset": "clear"})
        await rejected("query_sites", {"utility_layer": "ga_power_lines", "utility_digest": "bad"})
        await rejected("query_sites", {"max_hydro_distance_m": 0})
        await rejected("query_sites", {"hydro_layer": "mw_waterways"})
        await rejected("query_sites", {"hydro_layer": "drains", "max_hydro_distance_m": 151})
        await rejected("query_sites", {"hydro_layer": "streams", "hydro_version": "bad"})
        await rejected("get_site_design", {"key": "29790", "water_context": "map", "hydro_version": "d" * 24})
        await rejected("query_sites", {"water_layer": "mw_drains_survey_2021"})
        await rejected("query_sites", {"water_layer": "any", "max_water_distance_m": 151})
        await rejected("query_sites", {"max_water_distance_m": 0})
        await rejected("query_sites", {"catchment_code": "409"})
        await rejected("query_sites", {"heat_scope": "lot_temperature"})
        await rejected("query_sites", {"heat_block": "20653"})
        await rejected("query_sites", {"block_trees_below": 0})
        await rejected("query_sites", {"min_heat_c": 51})
        await rejected("query_sites", {"heat_scope": "unmapped", "min_heat_c": 0})
        await rejected("query_sites", {"heat_version": "d" * 24})
        await rejected("get_site_assessment", {"key": "29790", "heat_version": "stale"})
        await rejected("query_sites", {"catchment_split": "any"})
        await rejected("query_sites", {"drainage_version": "a" * 24})
        await rejected("query_sites", {"sewer_review": "depth"})
        await rejected("query_sites", {"sewer_version": "1" * 24})
        await rejected("query_sites", {"sewer_version": "bad", "sewer_review": "inside"})
        await rejected("query_sites", {"photo_review": "roof_work"})
        await rejected("query_sites", {"photo_version": "1" * 24})
        await rejected("query_sites", {"planning_code": "sbo"})
        await rejected("query_sites", {"min_control_percent": 0})
        await rejected("query_sites", {"planning_code": "SBO", "min_control_percent": 101})
        await rejected("query_sites", {"ground": "unsupported"})
        await rejected("query_sites", {"polygon": [[0, 1], [181, 2], [1, 2]]})
        await rejected("get_site_assessment", {"key": "bad"})
        await rejected("get_site_design", {"key": "1", "water_context": "forecast"})
        await rejected("get_site_design", {"key": "1", "setback_m": -1})
        await rejected("get_site_design", {"key": "1", "street_setback_m": 101})
        await rejected("get_site_design", {"key": "1", "avoid_codes": "SBO,"})
        await rejected("get_site_design", {"key": "1", "planning_version": "stale"})
        recorded = "229249A:2022-10-26:8:" + "c" * 24
        for args in [{"hour": -1}, {"hour": 24}, {"year": 2025}, {"season": "wet"}, {"min_air_c": 60}, {"version": "bad"}]:
            await rejected("get_station_wind", {"key": "1", **args})
        for args in [{"season": "summer"}, {"hour": 0}, {"year": 2022}, {"min_air_c": 0}, {"rain_date": "invalid"}]:
            await rejected("get_station_wind", {"key": "1", "rain_date": "2022-10-26", **args})
        await rejected("get_rainfall", {"key": "1", "date": "20221110"})
        await rejected("get_rainfall", {"key": "1", "gauge": "nearby"})
        await rejected("get_site_design", {"key": "1", "rain_record": "forecast"})
        await rejected("get_site_design", {"key": "1", "rain_record": recorded, "rain_mm": 0})
        await rejected("get_site_design", {"key": "1", "rain_mm": -1})
        await rejected("get_site_design", {"key": "1", "outlet_percent": 0})
        await rejected("get_site_design", {"key": "1", "outlet_percent": 101, "polygon": [[0, 0], [1, 0], [0, 1]]})
        await rejected("get_site_design", {"key": "1", "polygon": [[0, 0], [180, 1], [0, 91]]})
        for args in ({"dimension": "../roof"}, {"offset": -1}, {"version": "old"}, {"reviewed_only": "true"},
                     {"limit": 0}, {"limit": 4097}, {"include_geometry": 1}):
            await rejected("get_property_record", {"key": "29790", **args})
        for args in ({"include_upstream": 1}, {"margin_m": 60}, {"frontage": 0}, {"frontage": 1.5}, {"along_percent": 101}, {"excess_mm": -1},
                     {"excess_mm": 1001}, {"along_percent": -1}, {"version": "stale"}, {"include_map": "false"}):
            await rejected("get_ground_section", {"key": "29790", **args})
        await rejected("get_property_terrain", {"key": "1", "scope": "outside"})
        await rejected("get_property_model", {"key": "1", "rain_record": "bad"})
        await rejected("get_property_model", {"key": "1", "rain_record": recorded, "rain_mm": 0})
        await rejected("get_property_model", {"key": "1", "rain_mm": -1})
        await rejected("get_property_model", {"key": "1", "trial_height_m": 0})
        await rejected("get_property_model", {"key": "1", "trial_height_m": 151})
        assert len(calls) == 3
        await server.call_tool("search_suburbs", {"q": "Darwin", "postcode": "0800", "minimum": 0})
        assert calls[-1][0] == "/suburbs" and calls[-1][1]["min"] == 0
        await server.call_tool("list_suburb_properties", {"sal": "21755", "street": "Cambridge Road"})
        assert calls[-1][0] == "/suburbs/21755/properties"
        await server.call_tool("query_sites", {"sal_code": "21755", "min_lot_m2": 1000, "max_grade": 10})
        assert calls[-1][1]["salCode"] == "21755" and calls[-1][1]["minLotM2"] == 1000
        await server.call_tool("get_property", {"key": "29785", "include_history": True})
        assert calls[-1] == ("/properties/29785", {"includeHistory": True})
        await server.call_tool("query_sites", {"flood": "either", "min_grade": 10, "canopy_below": 10,
                                              "strip": "estimated", "ground": "lotOnly"})
        assert calls[-1][0] == "/sites" and calls[-1][1]["ground"] == "lotOnly"
        assert calls[-1][1]["minGrade"] == 10 and calls[-1][1]["canopyBelow"] == 10
        await server.call_tool("query_sites", {"street_name": "Cambridge Road", "min_grade": 10})
        assert calls[-1][1]["streetName"] == "Cambridge Road"
        await server.call_tool("query_sites", {"min_photo_percent": 0, "photo_version": "1" * 24})
        assert calls[-1][1]["minPhotoPercent"] == 0 and calls[-1][1]["photoVersion"] == "1" * 24
        await server.call_tool("query_sites", {"utility_layer": "mw_drains_survey_2021", "utility_inset": "below",
                                               "utility_digest": "d" * 64})
        assert calls[-1][1]["utilityLayer"] == "mw_drains_survey_2021"
        assert calls[-1][1]["utilityInset"] == "below" and calls[-1][1]["utilityDigest"] == "d" * 64
        await server.call_tool("query_sites", {"min_heat_c": 0, "block_trees_below": 15, "canopy_below": 10,
                                               "heat_scope": "mapped", "heat_version": "e" * 24,
                                               "heat_block": "20653860000"})
        assert calls[-1][1]["minHeatC"] == 0 and calls[-1][1]["heatBlock"] == "20653860000"
        assert calls[-1][1]["heatScope"] == "mapped" and calls[-1][1]["heatVersion"] == "e" * 24
        assert calls[-1][1]["canopyBelow"] == 10 and calls[-1][1]["blockTreesBelow"] == 15
        await server.call_tool("get_site_assessment", {"key": "29790", "heat_version": "e" * 24})
        assert calls[-1][1]["heatVersion"] == "e" * 24
        await server.call_tool("query_sites", {"catchment_code": "0409", "catchment_split": "multiple",
                                               "water_layer": "any", "max_water_distance_m": 0,
                                               "drainage_version": "a" * 24})
        assert calls[-1][1]["catchmentCode"] == "0409" and calls[-1][1]["catchmentSplit"] == "multiple"
        assert calls[-1][1]["waterLayer"] == "any" and calls[-1][1]["maxWaterDistanceM"] == 0
        assert calls[-1][1]["drainageVersion"] == "a" * 24
        await server.call_tool("query_sites", {"hydro_layer": "waterbodies", "max_hydro_distance_m": 0,
                                               "hydro_version": "d" * 24})
        assert calls[-1][1]["hydroLayer"] == "waterbodies" and calls[-1][1]["maxHydroDistanceM"] == 0
        assert calls[-1][1]["hydroVersion"] == "d" * 24
        await server.call_tool("get_site_design", {"key": "29790", "water_context": "hydro", "hydro_version": "d" * 24})
        assert calls[-1][1]["waterContext"] == "hydro" and calls[-1][1]["hydroVersion"] == "d" * 24
        await server.call_tool("query_sites", {"sewer_review": "outside", "sewer_version": "c" * 24})
        assert calls[-1][1]["sewerReview"] == "outside" and calls[-1][1]["sewerVersion"] == "c" * 24
        await server.call_tool("query_sites", {"photo_review": "canopy", "photo_version": "b" * 24})
        assert calls[-1][1]["photoReview"] == "canopy" and calls[-1][1]["photoVersion"] == "b" * 24
        await server.call_tool("query_sites", {"planning_code": "SBO", "min_control_percent": 0,
                                               "planning_version": "a" * 24})
        assert calls[-1][1]["planningCode"] == "SBO" and calls[-1][1]["minControlPercent"] == 0
        assert calls[-1][1]["planningVersion"] == "a" * 24
        await server.call_tool("get_property_record", {"key": "29790", "reviewed_only": True, "dimension": "trees",
                                                       "version": "a"*32, "include_geometry": True})
        assert calls[-1] == ("/properties/29790/record", {
            "dimension": "trees", "reviewedOnly": True, "includeGeometry": True, "limit": 50, "offset": 0, "version": "a"*32,
        })
        await server.call_tool("get_ground_section", {"key": "29790"})
        assert calls[-1] == ("/properties/29790/ground-section", {
            "frontage": None, "alongPercent": 50, "excessMm": 10, "marginM": 40, "includeMap": False, "includeUpstream": False, "version": None,
        })
        await server.call_tool("get_ground_section", {"key": "29790", "frontage": 1, "along_percent": 0,
                                                      "excess_mm": 0, "margin_m": 80, "include_map": True, "include_upstream": True, "version": "a"*24})
        assert calls[-1] == ("/properties/29790/ground-section", {
            "frontage": 1, "alongPercent": 0, "excessMm": 0, "marginM": 80, "includeMap": True, "includeUpstream": True, "version": "a"*24,
        })
        await server.call_tool("get_station_wind", {"key": "28756", "year": 2020, "hour": 0, "min_air_c": 0})
        assert calls[-1] == ("/properties/28756/station-wind", {
            "season": "all", "year": 2020, "hour": 0, "minAirC": 0, "version": None, "rainDate": None,
        })
        await server.call_tool("get_station_wind", {"key": "28374", "rain_date": "2022-10-26"})
        assert calls[-1][1]["rainDate"] == "2022-10-26"
        await server.call_tool("get_rainfall", {"key": "28374", "gauge": "229249A", "include_month": True, "include_peaks": True})
        assert calls[-1] == ("/properties/28374/rainfall", {
            "gauge": "229249A", "date": "2022-10-26", "version": None, "includeMonth": True, "includePeaks": True,
        })
        await server.call_tool("get_site_design", {"key": "28374", "rain_record": recorded})
        assert calls[-1][1]["rainMm"] is None and calls[-1][1]["rainRecord"] == recorded
        await server.call_tool("get_site_assessment", {"key": "28345"})
        assert calls[-1][0] == "/properties/28345/assessment"
        await server.call_tool("get_site_design", {"key": "28374", "loss_mm": 0, "outlet_percent": 0,
                                                 "polygon": [[0, 0], [1, 0], [0, 1]]})
        path, options = calls[-1]
        assert path == "/properties/28374/design" and options["lossMm"] == 0 and options["rainMm"] == 30
        assert options["outletPercent"] == 0
        assert json.loads(options["polygon"]) == [[0, 0], [1, 0], [0, 1]]
        assert options["setbackM"] == options["streetSetbackM"] == 0
        assert not options.get("includeCells") and not options.get("waterContext")
        for mode in ("map", "summary"):
            await server.call_tool("get_site_design", {"key": "28374", "water_context": mode})
            assert calls[-1][1]["waterContext"] == mode
        await server.call_tool("get_site_design", {"key": "28374", "include_cells": True})
        assert calls[-1][1]["includeCells"] is True
        await server.call_tool("get_property_model", {"key": "29790"})
        assert not calls[-1][1].get("includeSun")
        await server.call_tool("get_property_model", {"key": "29790", "include_sun": True, "rain_mm": 0})
        assert calls[-1] == ("/properties/29790/model", {"rainMm": 0, "includeSun": True, "rainRecord": None, "original": None, "trialHeightM": None})
        await server.call_tool("get_property_model", {"key": "29790", "rain_record": recorded})
        assert calls[-1] == ("/properties/29790/model", {"rainMm": None, "includeSun": None, "rainRecord": recorded, "original": None, "trialHeightM": None})
        await server.call_tool("get_property_model", {"key": "29790", "original": True})
        assert calls[-1][1]["original"] is True
        await server.call_tool("get_property_model", {"key": "29790", "trial_height_m": 6.5})
        assert calls[-1][1]["trialHeightM"] == 6.5
        await server.call_tool("list_measurement_areas", {})
        assert calls[-1] == ("/measurement-areas", {})
        await server.call_tool("query_measurement_sites", {"metric": "canopy", "offset": 12, "version": "a"*32})
        assert calls[-1] == ("/measurement-sites", {"suburb": "MOOROOLBARK", "metric": "canopy",
                                                     "limit": 12, "offset": 12, "version": "a"*32})
        await server.call_tool("query_property_quality", {"signal": "missing", "metric": "width", "limit": 10})
        assert calls[-1] == ("/quality", {"suburb": "MOOROOLBARK", "metric": "width", "signal": "missing",
                                          "limit": 10, "offset": 0, "version": None})
        await server.call_tool("get_site_design", {"key": "28374", "setback_m": 1.5, "street_setback_m": 6,
                                                   "avoid_codes": "SBO,BPA", "planning_version": "f" * 24})
        _, options = calls[-1]
        assert options["setbackM"] == 1.5 and options["streetSetbackM"] == 6
        assert options["avoidCodes"] == "SBO,BPA" and options["planningVersion"] == "f" * 24

    asyncio.run(exercise())


def test_resources_use_the_same_local_reads_and_exact_keys(monkeypatch):
    calls = []

    def stub(path, options):
        calls.append((path, options))
        return {"path": path}

    monkeypatch.setattr(api, "_read", stub)

    async def exercise():
        server = api.property_server()
        assert {str(r.uri) for r in await server.list_resources()} == {
            "addr://property-api/catalog", "addr://property-api/openapi.json",
        }
        for uri, path in [("property-api/catalog", ""), ("property-api/openapi.json", "/openapi.json"),
                          ("properties/vicmap-addr-50998190", "/properties/vicmap-addr-50998190")]:
            result, = await server.read_resource("addr://" + uri)
            assert result.mime_type == "application/json"
            assert json.loads(result.content) == {"path": path}
            assert calls[-1] == (path, {})
        for key in ("0", "bad_key", "001", "invalid%2Fpath"):
            with pytest.raises(ResourceError):
                await server.read_resource("addr://properties/" + key)
        assert len(calls) == 3
        await server.call_tool("search_suburbs", {"q": "Darwin", "postcode": "0800", "minimum": 0})
        assert calls[-1][0] == "/suburbs" and calls[-1][1]["min"] == 0
        await server.call_tool("list_suburb_properties", {"sal": "21755", "street": "Cambridge Road"})
        assert calls[-1][0] == "/suburbs/21755/properties"
        await server.call_tool("query_sites", {"sal_code": "21755", "min_lot_m2": 1000, "max_grade": 10})
        assert calls[-1][1]["salCode"] == "21755" and calls[-1][1]["minLotM2"] == 1000

    asyncio.run(exercise())
