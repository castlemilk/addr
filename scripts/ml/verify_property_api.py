"""Exercise the Go property service and a fresh MCP stdio process against installed study data."""

from __future__ import annotations

import asyncio
import hashlib
import http.client
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from . import property_mcp, study_expected

CAMBRIDGE = "32db808e-1bd3-454c-a020-8512ee05b6e5"
DISTRICT = "vicmap-addr-50998190"
DOCKLANDS = "5d231741-7bdc-40ae-9645-de8db2bb10e8"
HILL_SKETCH = [[145.31245616149, -37.79042778015], [145.31251419735, -37.79045608366],
               [145.31253807118, -37.79042550404], [145.31248003532, -37.79039720053]]


def get(endpoint, status=200, *, optional_release=False):
    host, port = property_mcp._target()
    conn = http.client.HTTPConnection(host, port, timeout=75)
    try:
        conn.request("GET", "/api/v1" + endpoint)
        response = conn.getresponse()
        body = response.read()
        if optional_release and response.status == 503 and os.environ.get("ADDR_EXPECT_SUBURBS") != "1":
            status = 503
        assert response.status == status, (endpoint, response.status, body[:120])
        assert "no-store" in response.getheader("Cache-Control", "")
        assert response.headers.get_content_type() == (
            "application/geo+json" if status == 200 and "/layers/" in endpoint else "application/json"
        )
        assert all(word not in body for word in (b"/Users/", b"file://", b"imageSha", b"modelSignature", b'"trial":'))
        return json.loads(body)
    finally:
        conn.close()


def layer_pages(uuid, layer, total, *, limit=None):
    """Verify the default page size and pin the response version across the whole result."""
    endpoint = f"/properties/{uuid}/layers/{layer}"
    version, offset = None, 0
    while True:
        params = {"limit": limit} if limit else {}
        if version:
            params.update(offset=offset, layerVersion=version)
        response = get(endpoint + ("?" + urlencode(params) if params else ""))
        assert response["uuid"] == uuid and response["layer"] == layer
        version = version or response["layerVersion"]
        assert len(version) == 24 and all(c in "0123456789abcdef" for c in version)
        assert response["layerVersion"] == version
        page = response["page"]
        assert page["total"] == total and page["offset"] == offset and page["limit"] == (limit or 25)
        assert len(response["features"]) == min(page["limit"], total - offset)
        yield response
        offset += len(response["features"])
        if offset == total:
            assert page["nextOffset"] is None
            return
        assert page["nextOffset"] == offset


def verify_standard_release(snapshot):
    """Check every site, including full geometry, against the same standard release."""
    query = f"/sites?geometry=all&limit=250&snapshot={snapshot}"
    cursor = ""
    seen = set()
    while True:
        page = get(query + (f"&cursor={cursor}" if cursor else ""))
        assert page["release"]["version"] == snapshot and not page["release"]["study"]
        assert page["totals"]["studyChecked"] == 0 and page["totals"]["studyM2"] is None
        for row in page["results"]:
            assert row["key"] not in seen and not row["studies"]
            seen.add(row["key"])
            assert all(row[k] is None for k in (
                "studyM2", "commonM2", "eitherM2", "studyBuildingM2", "candidateStudyM2"
            )), row["key"]
            assert all(layer["kind"] != "study" for layer in row["layers"]), row["key"]
        cursor = page.get("nextCursor")
        if not cursor:
            break
        assert page["results"]
    assert len(seen) == page["totals"]["sites"] == 9917
    print("Checked standard release without local study geometry or measures on", len(seen), "sites", flush=True)


async def verify_hydro(call, validate, version):
    # Public coverage must work independently of the local service snapshot.
    await call("query_sites", max_hydro_distance_m=0, error=True)
    await call("query_sites", hydro_layer="hydrants", max_hydro_distance_m=151, error=True)
    await call("get_site_design", key="29790", water_context="map", hydro_version="a" * 24, error=True)
    if not version:
        assert os.environ.get("ADDR_EXPECT_HYDRO") != "1"
        await call("query_sites", hydro_layer="waterbodies", error=True)
        await call("get_site_design", key="29790", water_context="hydro", error=True)
        get("/sites?hydroLayer=waterbodies", 422)
        get("/properties/29790/design?waterContext=hydro", 422)
        return
    found = await call("query_sites", hydro_layer="waterbodies", max_hydro_distance_m=0, hydro_version=version,
                       limit=6)
    validate(found, "sites")
    assert found == get("/sites?hydroLayer=waterbodies&maxHydroDistanceM=0&limit=6&hydroVersion=" + version)
    assert found["hydroIndex"]["version"] == version
    assert found["totals"]["sites"] == len(found["hydroMatches"]) == 6
    for key in ("vicmap-addr-51696510", "29790"):
        detail = await call("get_site_design", key=key, water_context="hydro", hydro_version=version)
        validate(detail, "design")
        assert detail == get(f"/properties/{key}/design?waterContext=hydro&hydroVersion={version}")
        water = detail["water"]
        assert len(water["sources"]) == 9 and not water["catchments"] and not water["partial"]
        assert all(a["paths"] and a["vicmap"]["ufi"] > 0 for a in water["nearby"])
        if key == "29790":
            assert not water.get("hydroOutline") and water["hydroArea"]["areaM2"] == 0
            nearest = water["nearby"][0]
            assert round(nearest["distanceM"], 2) == 34.78
            assert nearest["distanceLine"]["type"] == "LineString"
            assert nearest["distanceLine"]["coordinates"][1] == nearest["paths"][0]["coordinates"]
        else:
            hit = found["hydroMatches"][str(detail["sitePfi"])]
            assert hit["hydroArea"] == water["hydroArea"] and hit["count"] == 2
            assert all(("distanceLine" in a) == (a["distanceM"] > 0) for a in water["nearby"])
            assert round(hit["hydroArea"]["areaM2"], 2) == 6338.74
            assert water["hydroOutline"]["type"] == "MultiPolygon"
    await call("get_site_design", key="29790", water_context="hydro", hydro_version="0" * 24, error=True)
    await call("query_sites", hydro_layer="drains", hydro_version="0" * 24, error=True)


async def verify_service_layers(call, validate, kipling):
    """Check the local release, missing optional maps and a physically isolated standard build."""
    starboard = "vicmap-addr-424921909"
    detail = await call("get_site_design", key=starboard, detail=True)
    validate(detail, "design")
    assert detail == get(f"/properties/{starboard}/design?detail=true")
    compact = await call("get_site_design", key=starboard)
    validate(compact, "design")
    utilities = detail["utilities"]
    expected = dict(utilities)
    for key in ("records", "observations"):
        expected[key] = [dict(record, paths=[]) for record in utilities[key]]
    assert compact["utilities"] == expected
    assert not compact.get("water") and not detail.get("water")
    await call("get_site_design", key=starboard, water_context="forecast", error=True)
    get(f"/properties/{starboard}/design?waterContext=forecast", 400)
    key = "vicmap-addr-425155761"
    modes = {}
    for mode in ("summary", "map"):
        context = await call("get_site_design", key=key, water_context=mode)
        validate(context, "design")
        assert context == get(f"/properties/{key}/design?waterContext={mode}")
        water = modes[mode] = context["water"]
        assert water["addressId"] == 425155761 and water["radiusM"] == 150
        assert water["available"] == kipling["available"]
        assert not context.get("assessment") and not context.get("cells")
        if not water["available"]:
            assert not water["sources"] and not water["nearby"] and not water["catchments"]
            continue
        assert len(water["sources"]) == 5 and not water["partial"]
        assert all(len(x["sha256"]) == 64 and x["available"] for x in water["sources"])
        assert [round(c["percent"], 2) for c in water["catchments"]] == [32.61, 32.04, 30.38, 4.97]
        assert [c["name"] for c in water["catchments"] if c["atPin"]] == ["BRUSHY CREEK (UPPER)"]
        assert all(bool(c.get("geometry")) == (mode == "map") for c in water["catchments"])
        assert len(water["nearby"]) == 7 and all(bool(a["paths"]) == (mode == "map") for a in water["nearby"])
    for part in modes["map"]["catchments"]:
        part.pop("geometry")
    for asset in modes["map"]["nearby"]:
        asset["paths"] = []
        assert bool(asset.pop("distanceLine", None)) == (asset["distanceM"] > 0)
    assert modes["summary"] == modes["map"]
    await call("query_sites", catchment_code="409", error=True)
    await call("query_sites", max_water_distance_m=0, error=True)
    await call("query_sites", water_layer="any", max_water_distance_m=151, error=True)
    await call("query_sites", utility_layer="yvw_sewer_access", error=True)
    await call("query_sites", utility_inset="below", error=True)
    get("/sites?utilityLayer=yvw_sewer_access", 400)
    get("/sites?utilityInset=below", 400)
    get("/sites?utilityDigest=" + "e" * 64, 400)
    await call("query_sites", sewer_review="depth", error=True)
    await call("query_sites", sewer_version="0" * 24, error=True)
    get("/sites?sewerReview=depth", 400)
    get("/sites?sewerVersion=" + "1" * 24, 400)
    if not kipling["available"]:
        await call("query_sites", sewer_review="flagged", error=True)
        get("/sites?sewerReview=inside", 422)
        available = get("/sites?overview=map&limit=1")
        assert not available["sewerReviewAvailable"] and not available["sewerMatches"] and not available.get("sewerArchive")
        assert not available.get("drainageIndex") and not available["drainageMatches"]
        await call("query_sites", catchment_split="multiple", error=True)
        get("/sites?waterLayer=any", 422)
        assert not available.get("utilityIndex") and not available["utilityMatches"]
        await call("query_sites", utility_layer="ga_power_lines", error=True)
        get("/sites?utilityLayer=ga_power_lines", 422)
        for item in (kipling, utilities):
            assert not item.get("levelMethod")
            for key in ("records", "sources", "observations", "retrieved", "catchment", "sewerBasin", "electricityArea"):
                assert not item[key], key
        return
    split = await call("query_sites", catchment_split="multiple", limit=1)
    validate(split, "sites")
    assert split == get("/sites?catchmentSplit=multiple&limit=1")
    assert split["totals"]["sites"] == 616 and len(split["drainageMatches"]) == 1
    version = split["drainageIndex"]["version"]
    await call("query_sites", catchment_split="aboveOne", cursor=split["nextCursor"], error=True)
    await call("query_sites", catchment_code="9999", error=True)
    await call("query_sites", water_layer="any", drainage_version="0" * 24, error=True)
    nearby = await call("query_sites", street_name="KIPLING AVENUE", catchment_code="5560",
                        water_layer="mw_retarding_basins", max_water_distance_m=30, drainage_version=version)
    validate(nearby, "sites")
    assert nearby == get("/sites?streetName=KIPLING+AVENUE&catchmentCode=5560&waterLayer=mw_retarding_basins"
                         "&maxWaterDistanceM=30&drainageVersion=" + version)
    assert nearby["totals"]["sites"] == 1 and nearby["streetMatches"]["423893630"]["id"] == 425155761
    match = nearby["drainageMatches"]["423893630"]
    assert [s["code"] for s in match["catchments"]] == ["5565", "5564", "5560", "5567"]
    assert match["nearby"]["count"] == 1 and match["nearby"]["sourceId"] == "113"
    assert match["nearby"]["distanceM"] == modes["summary"]["nearby"][0]["distanceM"]
    touching = await call("query_sites", water_layer="mw_waterways", max_water_distance_m=0, limit=1)
    assert touching == get("/sites?waterLayer=mw_waterways&maxWaterDistanceM=0&limit=1")
    assert touching["totals"]["sites"] == 25
    assert utilities["available"] and utilities["sources"] == kipling["sources"]
    sources = {row["layer"]: row for row in utilities["sources"]}
    assert len(sources) == len(utilities["sources"]) == 17
    layer = "vic_easements_approved"
    crossings = await call("query_sites", utility_layer=layer, limit=1)
    validate(crossings, "sites")
    assert crossings == get("/sites?utilityLayer=vic_easements_approved&limit=1")
    index = crossings["utilityIndex"]
    assert len(index["options"]) == 11 and index["insetM"] == 2 and index["minLineM"] == 1
    digest = index["sha256"]
    for option in index["options"]:
        original = sources[option["layer"]]
        assert original["sha256"] == digest and not original["community"]
        assert all(option[k] == original[k] for k in ("provider", "url", "credit", "limitations", "sourceDate", "reuse"))
    assert len(crossings["utilityMatches"]) == 1 and crossings["totals"]["sites"] == 5530
    another = await call("query_sites", utility_layer=layer, utility_digest=digest,
                         cursor=crossings["nextCursor"], limit=1)
    assert len(another["utilityMatches"]) == 1 and not crossings["utilityMatches"].keys() & another["utilityMatches"].keys()
    await call("query_sites", utility_layer="ga_power_lines", cursor=crossings["nextCursor"], error=True)
    await call("query_sites", utility_layer=layer, utility_digest="0" * 64, error=True)
    get("/sites?utilityLayer=ga_power_lines&utilityDigest=" + "0" * 64, 422)
    for source_layer, group, address_id, expected_inset in [
        (layer, "unavailable", 51696831, None),
        ("mw_drains_survey_2021", "retained", 50998367, True),
        ("ga_power_lines", "below", 210071423, False),
    ]:
        query = {"street_name": "KIPLING AVENUE"} if source_layer == "mw_drains_survey_2021" else {}
        selected = await call("query_sites", utility_layer=source_layer, utility_inset=group,
                              utility_digest=digest, limit=1, **query)
        assert selected["results"][0]["addresses"][0]["id"] == address_id
        row = selected["utilityMatches"][str(address_id)]
        assert row["lines"] == 1 and row["insetLines"] == (None if expected_inset is None else int(expected_inset))
        site = await call("get_site_design", key=f"vicmap-addr-{address_id}")
        [record] = [r for r in site["utilities"]["records"]
                    if r["layer"] == source_layer and r["sourceId"] == row["firstSourceId"]]
        assert record["inset"] is expected_inset and record["relation"] == "inside" and record["insideM"] > 0
    page = await call("query_sites", sewer_review="inside", limit=2)
    validate(page, "sites")
    assert page == get("/sites?sewerReview=inside&limit=2")
    archive = page["sewerArchive"]
    assert archive["sha256"] == sources["yvw_sewer_access"]["sha256"] and page["sewerReviewAvailable"]
    assert len(page["sewerMatches"]) == 2 and page["totals"]["sites"] == 694
    more = await call("query_sites", sewer_review="inside", sewer_version=archive["version"],
                      cursor=page["nextCursor"], limit=2)
    assert len(more["sewerMatches"]) == 2 and not page["sewerMatches"].keys() & more["sewerMatches"].keys()
    await call("query_sites", sewer_review="outside", cursor=page["nextCursor"], error=True)
    await call("query_sites", sewer_review="flagged", sewer_version="0" * 24, error=True)
    for query, expected_count in [("flagged", 1067), ("outside", 373), ("incomplete", 819)]:
        found = await call("query_sites", sewer_review=query, sewer_version=archive["version"], limit=1)
        assert found["sewerArchive"] == archive and found["totals"]["sites"] == expected_count
        address = found["results"][0]["addresses"][0]
        hit = found["sewerMatches"][str(address["id"])]
        design = await call("get_site_design", key=address["uuid"])
        [match] = [r for r in design["utilities"]["records"]
                   if r["layer"] == hit["firstLayer"] and r["sourceId"] == hit["firstSourceId"]]
        assert match["levelCheck"]["review"] is (query != "incomplete")
        assert match["levelCheck"]["terrainStatus"] != "within_limit"
        if query == "outside":
            assert not hit["inside"] and match["relation"] != "inside"
    assert sum(s["community"] for s in sources.values()) == 4
    for source in sources.values():
        assert source["retrieved"] == "2026-12-13" and source["radiusM"] in (2, 30)
        assert source["credit"] and source["reuse"] and source["url"].startswith("https://")
        assert len(source["sha256"]) == 64 and source["limitations"] and source["sourceCrs"].startswith("EPSG:")
    drain = sources["mw_drains_survey_2021"]
    assert drain["sourceCrs"] == "EPSG:28355" and drain["sourceDate"] == "2021-10-11"
    assert sources["yvw_sewer_pipes"]["sourceCrs"] == "EPSG:7855"
    assert not kipling["observations"]
    [pipe] = [r for r in kipling["records"] if r["sourceId"] == "SEWERPIPES.74727626"]
    attrs = {a["field"]: a["value"] for a in pipe["attributes"]}
    assert attrs["PIPE_MATERIAL"] == "VITREOUS CLAY (SPIGOT/SOCKET)"
    assert attrs["NOMINAL_PIPE_SIZE"] == "375" and attrs["DATA_QUALITY_RATING"] == "D"
    assert not any("DEPTH" in field or "INVERT" in field for field in attrs)
    assert pipe["levelCheck"] == {"sourceStatus": "agrees", "terrainStatus": "within_limit", "review": False}
    method = kipling["levelMethod"]
    assert method["terrainLimitM"] == 5 and method["sourceTolerance"] == .02 and method["matchM"] == .01
    assert method["terrainUrl"].startswith("https://discover.data.vic.gov.au/")
    for number, record, status, terrain in [
        (420854224, "127004710", "disagrees", "not_checked"),
        (50998938, "125857160", "agrees", "outside_limit"),
        (50998890, "126401352", "nonpositive", "not_checked"),
    ]:
        address = f"vicmap-addr-{number}"
        response = await call("get_site_design", key=address)
        validate(response, "design")
        assert response == get(f"/properties/{address}/design")
        layers = response["utilities"]
        assert layers["levelMethod"] == method
        assert not any(r.get("levelCheck") for r in layers["observations"])
        for r in layers["records"]:
            assert bool(r.get("levelCheck")) == (r["group"] == "sewer")
            assert not any("DEPTH" in a["field"] or "INVERT" in a["field"] for a in r["attributes"])
        [branch] = [r for r in layers["records"] if r["sourceId"] == "SEWERBRANCHES." + record]
        assert branch["levelCheck"] == {"review": True, "sourceStatus": status, "terrainStatus": terrain}
    mapped = {"osm_drains": "way/1366114273", "osm_power_ways": "way/516756209", "osm_power_poles": "node/5044094784"}
    assert {r["layer"]: r["sourceId"] for r in utilities["observations"]} == {
        layer: key for layer, key in mapped.items() if sources[layer]["available"]
    }
    for key in ("observations", "records"):
        for record in utilities[key]:
            source = sources[record["layer"]]
            assert source["available"] and source["community"] == (key == "observations")
            assert record["distanceM"] <= source["radiusM"] and record["paths"]
            if source["community"]:
                assert record["inset"] is None and source["reuse"] == "ODbL 1.0"


async def verify_surface_storage(call, validate, sketch):
    """A roof-free area and the same area under a new roof at 34 Kipling."""
    args = dict(key="28374", surface_polygon=sketch, surface_type="paving", surface_retention_mm=20)
    result = await call("get_site_design", **args, detail=True)
    validate(result, "design")
    assert result.get("proposal") is None
    rain = result["rain"]
    surface = rain["surface"]
    assert surface["applied"]["type"] == "Polygon" and round(surface["appliedM2"]) == 24
    assert round(surface["retainedL"]) == 480 and round(surface["excessL"]) == 240 and round(rain["changeL"]) == -240
    compact = await call("get_site_design", **args)
    assert compact["rain"]["surface"].get("applied") is None
    assert compact["rain"]["proposed"] == rain["proposed"]
    combined = await call("get_site_design", **args, polygon=sketch, storage_l=500, outlet_percent=25)
    validate(combined, "design")
    assert combined["rain"]["surface"]["appliedM2"] == 0 and round(combined["rain"]["changeL"]) == -260
    garden = await call("get_site_design", **{**args, "surface_type": "garden", "surface_retention_mm": 40})
    assert round(garden["rain"]["changeL"]) == -480 and garden["rain"]["surface"]["excessL"] == 0
    for invalid in ({"surface_type": "unknown"}, {"surface_retention_mm": -1},
                    {"surface_polygon": [[0, 0], [1, 1], [2, 1]]}):
        await call("get_site_design", error=True, **{**args, **invalid})
    await call("get_site_design", key="28374", error=True, surface_type="garden")
    print("Checked independent and overlapping ground storage via MCP", flush=True)


async def verify_planting(call, validate):
    """Keep the optional tree settings, placement and paired grids consistent across transports."""
    key = "30288"
    tree = dict(lon=145.311376994, lat=-37.790938718, height_m=8, diameter_m=6, base_m=2)
    options = dict(key=key, planting=[tree], series=True)
    for mode in ("heat", "wind"):
        path = f"/properties/{key}/scenarios/{mode}"
        for historical in (False, True):
            args = dict(options, scenario=mode, historical_heights=historical)
            report = await call("explore_property_scenario", **args, include_grid=True)
            validate(report, mode)
            request = dict(series="true", historicalHeights=str(historical).lower())
            existing = get(path + "?" + urlencode(request))
            request["planting"] = report["input"]["planting"]
            assert report == get(path + "?" + urlencode(request))
            impact = report["canopy"]["impact"]
            assert impact["retainedGrid"] == existing["result"]["grid"]
            assert len(report["canopy"]["matches"]) == 20 and report["canopy"]["planted"][0]["cell"] == 956
            pairs = zip(report["series"]["points"], existing["series"]["points"], strict=True)
            assert all(p["retained"] == q["withTrees"] and p["withoutTrees"] == q["withoutTrees"] for p, q in pairs)
            if mode == "heat":
                assert report["result"]["shadeM2"] == 375 + historical
                assert impact["newShadeM2"] == 31 and "screenedPoints" not in impact
                duration = report["duration"]
                assert duration["oneHourNewM2"] == 68
                for x, y, z in zip(duration["newShade"]["values"], duration["directSun"]["values"],
                                   existing["duration"]["directSun"]["values"], strict=True):
                    assert x == (None if z is None else z - y)
            else:
                assert impact["screenedPoints"] == 2.73 and "newShadeM2" not in impact
            small = await call("explore_property_scenario", **args)
            assert "grid" not in small["result"] and "retainedGrid" not in small["canopy"]["impact"]
            assert not {"addedShade", "newShade", "directSun"}.intersection(small.get("duration", {}))
    await call("explore_property_scenario", scenario="heat", key=CAMBRIDGE, planting=[tree], error=True)
    await call("explore_property_scenario", scenario="wind", key=key, planting=[tree, tree], error=True)
    await call("explore_property_scenario", scenario="flood", key=key, planting=[tree], error=True)
    print("Verified paired planting, historical heights, all-day shade and compact MCP results.", flush=True)


def check_station_peaks(endpoint, version, validate):
    """Re-rank all station days independently from the offline-verified observations."""
    source = Path("data/observations/mooroolbark/rainfall.json")
    if not source.exists():
        return  # A separately hosted service can have an archive the client lacks.
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:24] == version
    flow = source.with_name("streamflow.json")
    flow_files = flow.read_bytes() if flow.exists() else None
    archive = {s["id"]: s["days"] for s in json.loads(flow_files)["stations"]} if flow_files else {}
    for station in json.loads(raw)["stations"]:
        data = get(endpoint + "?" + urlencode({"gauge": station["id"], "version": version, "includePeaks": "true"}))
        validate(data, "rainfall")
        peaks = data["peaks"]
        days = station["days"]
        assert data["gauge"] == station["id"] and not data["month"]
        coverage = []
        for year in sorted({d[:4] for d in days}):
            rows = [row for d, row in days.items() if d.startswith(year)]
            coverage.append(dict(year=int(year), days=len(rows), checked=sum(r["status"] == "checked" for r in rows),
                                 sampled=sum(any(r["levels"]) for r in rows)))
        assert peaks["coverage"] == coverage
        if flow_files and data.get("flow"):
            assert data["flow"]["version"] == hashlib.sha256(flow_files).hexdigest()[:24]
            complete = {d: r for d, r in archive[station["id"]].items() if r["status"] == "checked"}
            assert data["flow"]["checkedDays"] == len(complete)
            highs = []
            for date, row in complete.items():
                hour, reading = max(enumerate(row["hours"], 1), key=lambda pair: pair[1]["meanM3s"])
                end = datetime.fromisoformat(date + "T09:00:00+10:00")
                at = (end - timedelta(hours=24-hour)).isoformat()
                highs.append(dict(date=date, hour=hour, value=reading["meanM3s"], at=at, unit="m³/s",
                                  status=days[date]["status"]))
            assert data["flow"]["highs"] == sorted(highs, key=lambda row: (-row["value"], row["date"]))[:5]
        for metric in ("hours", "days", "levels"):
            candidates = []
            for date, row in days.items():
                status = row["status"]
                if metric == "levels":
                    samples = [(value[1], i, value[0]) for i, value in enumerate(row["levels"], 1) if value]
                elif status == "checked" and row["totalMm"] > 0:
                    samples = ([(row["totalMm"], 24, 86400)] if metric == "days" else
                               [(rain, i, 3600*i) for i, rain in enumerate(row["amounts"], 1)])
                else:
                    continue
                if samples:
                    value, hour, elapsed = max(samples, key=lambda point: point[0])
                    end = datetime.fromisoformat(date + "T09:00:00+10:00")
                    at = (end + timedelta(seconds=elapsed-86400)).isoformat()
                    candidates.append(dict(date=date, status=status, hour=hour, value=value, at=at,
                                           unit="m" if metric == "levels" else "mm"))
            ranked = sorted(candidates, key=lambda row: (-row["value"], row["date"]))
            assert peaks[metric] == ranked[:5], (station["id"], metric)
    print("Checked station rankings and annual coverage against the local archive.", flush=True)


async def check_urban_heat(call, validate):
    assessment = await call("get_site_assessment", key=CAMBRIDGE)
    index = assessment.get("heatIndex")
    if not index:
        assert os.environ.get("ADDR_EXPECT_HEAT") != "1", "Missing installed neighbourhood heat layer"
        await call("query_sites", heat_scope="all", error=True)
        return
    validate(assessment, "assessment")
    version = index["version"]
    assert assessment == get(f"/properties/{CAMBRIDGE}/assessment?heatVersion={version}")
    heat = assessment["site"]["heat"]
    assert heat["addressId"] == 50999467 and heat["block"]["code"] == "20653860000"
    assert heat["suburb"]["code"] == "MOOROOLBARK" and heat["coveragePercent"] == 100
    assert round(heat["block"]["excessC"], 2) == 7.76
    assert round(heat["suburb"]["excessC"], 2) == 7
    gap = await call("get_site_assessment", key="vicmap-addr-51340551", heat_version=version)
    validate(gap, "assessment")
    h = gap["site"]["heat"]
    assert not h.get("block") and h["pinStatus"] == "outside"
    assert len(h["shares"]) == 2 and round(h["coveragePercent"], 2) == 33.93
    query = dict(min_heat_c=8, block_trees_below=15, canopy_below=10, heat_version=version, limit=10)
    page = await call("query_sites", **query)
    validate(page, "sites")
    assert page == get("/sites?minHeatC=8&blockTreesBelow=15&canopyBelow=10&limit=10&heatVersion=" + version)
    assert page["nextCursor"] and page["heatIndex"] == index
    more = await call("query_sites", cursor=page["nextCursor"], **query)
    for site in page["results"] + more["results"]:
        block = site["heat"]["block"]
        assert block["excessC"] >= 8 and block["treePercent"] < 15 and site["canopyPercent"] < 10
    alternate = await call("query_sites", street_name="Diane Crescent", heat_block="20657010000", limit=60)
    match = next(r for r in alternate["results"] if r["addresses"][0]["id"] == 51236926)
    assert match["heat"]["addressId"] == 221726561
    await call("query_sites", heat_scope="unmapped", min_heat_c=0, error=True)
    await call("query_sites", heat_scope="multiple", cursor=page["nextCursor"], error=True)
    await call("query_sites", heat_scope="all", heat_version="0"*24, error=True)
    await call("get_site_assessment", key=CAMBRIDGE, heat_version="0"*24, error=True)
    print(f"Verified historical block readings, coverage gaps, street pins and {page['totals']['sites']} matches via MCP.")


async def check_station_wind(call, validate):
    key = "28756"
    endpoint = f"/properties/{key}/station-wind"
    expected = os.getenv("ADDR_EXPECT_WIND")
    local = Path("data/observations/mooroolbark/wind/wind.json").exists()
    if not (local if expected is None else expected == "1"):
        get(endpoint, 422)
        await call("get_station_wind", key=key, error=True)
        return
    sample = await call("get_station_wind", key=key, hour=15)
    assert sample == get(endpoint + "?hour=15")
    validate(sample, "stationWind")
    assert sample["addressPfi"] == 50998229 and sample["scheduled"] == 1827
    assert get(f"/properties/{key}")["links"]["stationWind"] == f"/api/v1/properties/{sample['uuid']}/station-wind"
    assert [(s["name"], s["count"], s["calm"]) for s in sample["stations"]] == [
        ("Scoresby", 1787, 32), ("Ferny Creek", 1801, 44), ("Viewbank", 1794, 36),
    ]
    assert sample["stations"][1]["elevationM"] == 512.9 and sample["stations"][1]["location"]["csvElevationM"] == 561
    assert sample["stations"][0]["location"]["bureauId"] == "086104"
    assert sample["pairs"][0]["sameSector"] == 718 and sample["pairs"][0]["bothDirectional"] == 1717
    version = sample["version"]
    hot = await call("get_station_wind", key=sample["uuid"], hour=15, min_air_c=30, version=version)
    assert hot == get(endpoint + f"?hour=15&minAirC=30&version={version}")
    validate(hot, "stationWind")
    assert [s["count"] for s in hot["stations"]] == [97, 26, 124]
    assert all(s["air"]["lowC"] >= 30 for s in hot["stations"])
    empty = await call("get_station_wind", key="vicmap-addr-50998229", hour=0, min_air_c=55, season="autumn", year=2024)
    validate(empty, "stationWind")
    assert empty["hour"] == 0 and empty["scheduled"] == 92
    assert all(s["count"] == 0 and s.get("air") is None for s in empty["stations"])
    day = await call("get_station_wind", key="28374", rain_date="2022-10-26", version=version)
    assert day == get("/properties/28374/station-wind?rainDate=2022-10-26&version=" + version)
    validate(day, "stationWind")
    assert day["scheduled"] == 24 and len(day["timeline"]) == 25
    assert day["timeline"][8]["localTime"] == "2022-10-25T18:00:00+11:00"
    assert day["timeline"][8]["gaugeTime"] == "2022-10-25T17:00:00+10:00"
    ferny = [next(s for s in day["timeline"][i]["readings"] if s["stationId"] == "94872099999") for i in (7, 8)]
    assert [(r["fromDegrees"], r["speedKmh"], r["airC"]) for r in ferny] == [(130, 5.4, 17.2), (320, 7.56, 14.2)]
    await call("get_station_wind", key=key, rain_date="2022-10-26", hour=0, error=True)
    early = await call("get_station_wind", key=key, rain_date="2011-02-05")
    validate(early, "stationWind")
    assert [s["count"] for s in early["stations"]] == [8, 8, 8]
    dunns = next(s for s in early["stations"] if s["id"] == "94872099999")
    assert dunns["location"]["inferred"] and dunns["location"]["bureauId"] == "086372"
    assert dunns["name"] == "Dunns Hill" and dunns["elevationM"] == 561
    last = await call("get_station_wind", key=key, rain_date="2025-08-24")
    assert last["timeline"][-1]["gaugeTime"] == "2025-08-24T09:00:00+10:00"
    for gap in ("2011-01-31", "2011-03-01", "2019-12-31", "2025-08-25"):
        await call("get_station_wind", key=key, rain_date=gap, error=True)
    get(endpoint + "?rainDate=2023-02-29", 422)
    get(endpoint + "?hour=24", 400)
    get(endpoint + "?version=" + "0" * 24, 422)
    await call("get_station_wind", key=key, version="0" * 24, error=True)
    await call("get_station_wind", key=DOCKLANDS, error=True)
    print("Verified historical wind, station-specific air thresholds and missing samples", flush=True)


async def check_rainfall(call, validate):
    key = "28374"
    endpoint = f"/properties/{key}/rainfall"
    expected = os.getenv("ADDR_EXPECT_RAINFALL")
    local = Path("data/observations/mooroolbark/rainfall.json").exists()
    if not (local if expected is None else expected == "1"):
        get(endpoint, 422)
        await call("get_rainfall", key=key, error=True)
        return
    event = await call("get_rainfall", key=key, include_month=True, include_peaks=True)
    assert event == get(endpoint + "?includeMonth=true&includePeaks=true")
    check_station_peaks(endpoint, event["version"], validate)
    validate(event, "rainfall")
    assert len(event["month"]) == 31 and event["gauge"] == "229249A"
    assert event["hours"][7]["rainMm"] == 41.8
    assert event["hours"][-1]["throughMm"] == 57.4
    if os.getenv("ADDR_EXPECT_STREAMFLOW") == "1":
        assert event.get("flow")
    if event.get("flow"):
        assert event["flow"]["checkedHours"] == 20 and not event["flow"].get("meanM3s")
        assert event["hours"][7]["flow"] == dict(start="2022-10-25T16:00:00+10:00", quality=110,
                                                status="quality", meanM3s=None)
        winter = await call("get_rainfall", key=key, date="2022-08-23", gauge="229249A")
        validate(winter, "rainfall")
        assert winter == get(endpoint + "?date=2022-08-23&gauge=229249A")
        assert winter["flow"]["status"] == "checked" and winter["flow"]["meanM3s"] == 2.26
        assert winter["hours"][14]["flow"]["meanM3s"] == 6.827
        assert winter["hours"][14]["end"] == "2022-08-23T00:00:00+10:00"
        assert winter["hours"][14]["flow"]["start"] == "2022-08-22T23:00:00+10:00"
    record = event["hours"][7]["rainRecord"]
    hill = await call("get_rainfall", key="vicmap-addr-50999467", gauge=event["gauge"])
    assert not hill.get("peaks")
    validate(hill, "rainfall")
    assert hill["uuid"] == "vicmap-addr-50999467" and hill["roofUuid"] == CAMBRIDGE
    roof = await call("get_property_model", key=hill["roofUuid"], rain_record=record)
    validate(roof, "model")
    assert roof == get(f"/properties/{CAMBRIDGE}/model?" + urlencode({"rainRecord": record}))
    projected = roof["catchment"]
    assert projected["recorded"]["rainRecord"] == record
    assert len(projected["facets"]) == 11 and round(projected["grossLitres"]) == 14598
    assert projected["facets"] == get(f"/properties/{CAMBRIDGE}/model?rainMm=45.4")["catchment"]["facets"]
    assert abs(sum(f["grossLitres"] for f in projected["facets"]) - projected["grossLitres"]) < 0.001
    await call("get_property_model", key=key, rain_record=record, rain_mm=0, error=True)
    design = await call("get_site_design", key=key, rain_record=record)
    assert design == get(f"/properties/{key}/design?" + urlencode({"rainRecord": record}))
    validate(design, "design")
    rain = design["rain"]
    assert rain["rainMm"] == 45.4 and rain["existing"] == get(f"/properties/{key}/design?rainMm=45.4")["rain"]["existing"]
    assert rain["recorded"]["steps"][-1]["existingRunoffL"] == rain["existing"]["runoffL"]
    checked = [g for g in event["gauges"] if g["day"]["status"] == "checked"]
    comparisons = rain["recorded"]["comparisons"]
    assert len(comparisons) == len(checked) == 3
    for g, scenario in zip(checked, comparisons, strict=True):
        assert scenario["gauge"] == g["id"] and len(g["cumulativeMm"]) == 24
        step = scenario["balance"]
        assert step["end"] == event["hours"][7]["end"] and step["throughMm"] == g["cumulativeMm"][7]
        at_gauge = get(endpoint + "?" + urlencode({"gauge": g["id"], "version": event["version"]}))
        assert [h["throughMm"] for h in at_gauge["hours"]] == g["cumulativeMm"]
        match = get(f"/properties/{key}/design?" + urlencode({"rainRecord": at_gauge["hours"][7]["rainRecord"]}))
        assert step == match["rain"]["recorded"]["steps"][-1]
    assert not event["gauges"][2]["cumulativeMm"]
    await call("get_site_design", key=key, rain_record=record, rain_mm=0, error=True)
    for date, status in (("2011-02-05", "review"), ("2011-02-06", "missing"), ("2023-11-25", "mismatch")):
        day = await call("get_rainfall", key=key, date=date, gauge="229249A")
        validate(day, "rainfall")
        assert day["gauges"][0]["day"]["status"] == status
        assert all(not h.get("rainRecord") for h in day["hours"])
        await call("get_site_design", key=key, rain_record=record.replace(event["date"], date), error=True)
        await call("get_property_model", key=key, rain_record=record.replace(event["date"], date), error=True)
    await call("get_rainfall", key=key, version="0" * 24, error=True)
    get(endpoint + "?date=2023-02-29", 400)
    get(endpoint + "?date=2021-01-01", 422)
    print("Gauge windows, site balances, source checks and unavailable days passed", flush=True)


async def check_suburbs(call, validate):
    """Compare the seven stdio tools with the GET binding and generated OpenAPI schemas."""
    search = "/suburbs?postcode=3138&state=VIC"
    found = get(search, optional_release=True)
    validate(found, "suburbs", "503" if found.get("code") == 14 else "200")
    operations = [
        ("suburbs", "search_suburbs", search, {"postcode": "3138", "state": "VIC"}),
        ("suburbProfile", "get_suburb_profile", "/suburbs/21755", {"sal": "21755"}),
        ("suburbProfile", "get_suburb_profile", "/suburbs/51230", {"sal": "51230"}),
        ("suburbProperties", "list_suburb_properties", "/suburbs/51230/properties", {"sal": "51230"}),
        ("suburbBoundary", "get_suburb_boundary", "/suburbs/21755/boundary?preview=true",
         {"sal": "21755", "preview": True}),
        ("suburbProperties", "list_suburb_properties", f"/suburbs/21755/properties?selected={CAMBRIDGE}&locate=true",
         {"sal": "21755", "selected": CAMBRIDGE, "locate": True}),
        ("compareSuburbs", "compare_suburbs", "/compare/suburbs?codes=21755,51230", {"codes": "21755,51230"}),
        ("comparables", "get_property_comparables", f"/properties/{CAMBRIDGE}/comparables", {"key": CAMBRIDGE}),
        ("valuation", "get_property_valuation", f"/properties/{CAMBRIDGE}/valuation", {"key": CAMBRIDGE}),
    ]
    if found.get("code") == 14:
        for operation, tool, path, arguments in operations:
            validate(get(path, 503), operation, "503")
            await call(tool, error=True, **arguments)
        print("No suburb release. Verified seven unavailable responses.", flush=True)
        return
    assert found["results"][0]["salCode"] == "21755"
    version = found["release"]["version"]
    for operation, tool, path, arguments in operations:
        query = path + ("&" if "?" in path else "?") + "version=" + version
        result = await call(tool, version=version, **arguments)
        validate(result, operation)
        assert result == get(query), operation
    await call("get_suburb_profile", sal="21755", version="0" * 64, error=True)
    await call("query_sites", sal_code="20766", error=True)
    print("Suburb discovery, property traversal and valuation evidence passed", flush=True)


async def check(client):
    await client.initialize()
    tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    assert len(tools) == 25
    for tool in tools.values():
        hints = tool.annotations
        assert hints.read_only_hint and hints.idempotent_hint and not hints.destructive_hint and not hints.open_world_hint
        assert tool.output_schema and tool.description
        Draft202012Validator.check_schema(tool.input_schema)
    print("Read-only tools discovered", sorted(tools), flush=True)
    async def read_resource(uri):
        result, = (await client.read_resource(uri)).contents
        assert result.mime_type == "application/json"
        return json.loads(result.text)

    resources = {str(r.uri) for r in (await client.list_resources()).resources}
    assert resources == {"addr://property-api/catalog", "addr://property-api/openapi.json"}
    assert [t.uri_template for t in (await client.list_resource_templates()).resource_templates] == ["addr://properties/{key}"]
    spec = get("/openapi.json")
    assert await read_resource("addr://property-api/openapi.json") == spec
    assert spec["openapi"] == "3.1.0"
    assert all(list(op) == ["get"] for op in spec["paths"].values())

    project = Path(__file__).resolve().parents[2]
    assert spec == json.loads((project / "internal/property/openapi.json").read_text())
    operations = {op["get"]["operationId"]: op["get"] for op in spec["paths"].values()}
    assert len(operations) == len(spec["paths"]) == 28

    def validate(payload, operation, status="200"):
        responses = operations[operation]["responses"]
        response = responses[status] if status in responses else responses["default"]
        media, = response["content"].values()
        schema = media["schema"]
        Draft202012Validator({**schema, "components": spec["components"]}).validate(payload)

    async def call(name, error=False, **arguments):
        result = await client.call_tool(name, arguments, read_timeout_seconds=90)
        assert bool(result.is_error) == error, (name, str(result.content)[:200])
        if error:
            assert "Traceback" not in str(result.content)
            return None
        assert result.structured_content is not None
        return result.structured_content

    await check_suburbs(call, validate)
    await check_station_wind(call, validate)
    await check_rainfall(call, validate)
    catalog = await call("list_property_examples")
    validate(catalog, "catalog")
    assert catalog == json.loads((project / "src/gen/property/v1/catalog.json").read_text())
    for entry in catalog["operations"]:
        operation = spec["paths"][entry["path"]]["get"]
        assert entry["operationId"] == operation["operationId"] and entry["summary"] == operation["summary"]
        assert entry["parameters"] == operation.get("parameters", [])
        assert [entry["responseMediaType"]] == list(operation["responses"]["200"]["content"])
        assert entry["procedure"].startswith("/property.v1.PropertyService/")
    assert catalog == get("")
    assert await read_resource("addr://property-api/catalog") == catalog
    assert {v["metric"] for v in catalog["metrics"]} == set(tools["compare_properties"].input_schema["properties"]["metric"]["enum"])
    assert set(catalog["layers"]) == set(tools["get_property_layer"].input_schema["properties"]["layer"]["enum"])
    found = await call("find_properties", q="27 Cambridge Rd", limit=2)
    validate(found, "search")
    assert found == get("/search?q=27%20Cambridge%20Rd&limit=2")
    assert found["results"][0]["uuid"] == CAMBRIDGE
    choices = await call("find_properties", q="Unit 18 66-74 Brice Avenue", limit=2)
    validate(choices, "search")
    assert choices == get("/search?q=18%2F66-74%20Brice%20Ave&limit=2")
    assert all(r["ambiguous"] and r["sharedBoundary"] for r in choices["results"])
    assert {r["id"]: r["preview"]["pinCheck"]["relation"] for r in choices["results"]} == {
        26296: "outside", 172867007: "inside"
    }
    prefix = "/properties/" + CAMBRIDGE
    property_data = await call("get_property", key=CAMBRIDGE)
    validate(property_data, "property")
    assert await read_resource("addr://properties/" + CAMBRIDGE) == property_data
    assert property_data == get("/properties/29790") == get("/properties/" + CAMBRIDGE.upper())
    assert "history" not in property_data
    for key in ("29785", "29790", "30288", "29545"):
        with_photos = await call("get_property", key=key, include_history=True)
        validate(with_photos, "property")
        assert with_photos == get(f"/properties/{key}?includeHistory=true")
        history = with_photos["history"]
        assert "panel" not in history and "/api/scenes/image" not in str(history)
        if key == "30288" or os.getenv("ADDR_EXPECT_STANDARD") == "1":
            assert history["unavailable"] and not history["areas"] and not history["captures"]
            assert "coveragePercent" not in history
        elif history["captures"]:
            assert [c["acquired"] for c in history["captures"]] == ["2023-12-20", "2025-11-06"]
            assert round(history["coveragePercent"], 2) == {"29785": 100, "29790": 6.61, "29545": 81.92}[key]
            assert abs(sum(s["areaM2"] for s in history["spots"]) - history["areas"][0]["flaggedM2"]) < .05
            if key == "29785":
                alias = await call("get_property", key="vicmap-addr-50999466", include_history=True)
                assert alias["history"]["areas"] == history["areas"] and history["spots"]
            if key == "29545":
                assert history["areas"][3]["kind"] == "paving" and history["areas"][3]["litM2"] > 0
        else:
            assert history["unavailable"] and os.getenv("ADDR_EXPECT_HISTORY") != "1"
    await call("get_property", key=CAMBRIDGE, include_history="yes", error=True)
    await call("query_sites", min_photo_percent=101, error=True)
    await call("query_sites", photo_review="confirmed", error=True)
    if history["captures"]:
        pairs = await call("query_sites", min_photo_percent=0, limit=8)
        validate(pairs, "sites")
        assert pairs == get("/sites?minPhotoPercent=0&limit=8")
        archive = pairs["photoArchive"]
        assert archive["coveredSites"] == 104 and archive["litSites"] == 103 and archive["fullSites"] == 55
        second_page = await call("query_sites", min_photo_percent=0, limit=8, cursor=pairs["nextCursor"],
                                 photo_version=archive["version"])
        assert second_page["results"][0]["key"] != pairs["results"][0]["key"]
        await call("query_sites", min_photo_percent=0, photo_version="0"*24, error=True)
        for minimum, expected in ((80, 71), (100, 55)):
            result = await call("query_sites", min_photo_percent=minimum, photo_version=archive["version"])
            assert result["totals"]["sites"] == expected
            assert all(site["photoCoverage"]["coveragePercent"] >= minimum for site in result["results"])
        review = await call("query_sites", photo_review="paving")
        validate(review, "sites")
        assert review == get("/sites?photoReview=paving")
        assert review["totals"]["sites"] == 1
        patch = review["results"][0]["photoCoverage"]["review"]
        assert patch["addressUuid"] == "vicmap-addr-50999175" and patch["flaggedM2"] == 30.9
        target = await call("get_property", key=patch["addressUuid"], include_history=True)
        assert patch["version"] == target["history"]["version"] and patch["spots"] == target["history"]["spots"]
        same = await call("query_sites", photo_review="flagged", min_photo_percent=80,
                          photo_version=review["photoArchive"]["version"])
        assert same["totals"]["sites"] == 3
        await call("query_sites", photo_review="roof", photo_version=archive["version"], error=True)
    else:
        await call("query_sites", photo_review="flagged", error=True)
        get("/sites?photoReview=flagged", 422)
        await call("query_sites", min_photo_percent=0, error=True)
        get("/sites?minPhotoPercent=0", 422)
    if os.environ.get("ADDR_EXPECT_SURVEY_MARKS") == "1":
        references = property_data["surveyMarks"]
        assert references["radiusM"] == 250
        assert references["terrainVersion"] == property_data["elevation"]["version"]
        a, b = references["marks"]
        assert (a["ufi"], a["heightTechnique"], a["distanceM"]) == (52349974, "UNKNOWN", 52.11)
        assert (a["smesSymbol"], a["heightClass"]) == ("SST", "estimated")
        assert (b["smesSymbol"], b["heightClass"]) == ("SCT", "levelled")
        assert (b["ufi"], b["heightAhdM"], b["terrainAhdM"]) == (52351907, 111.62, 111.37)
        assert "groundToMarkM" not in b and "verticalUncertaintyM" not in b
        wet = await call("get_property", key="vicmap-addr-51696510")
        validate(wet, "property")
        assert wet["surveyMarks"]["marks"] == []
        shared = await call("get_property", key="vicmap-addr-51341104")
        assert not shared.get("elevation")
        assert shared["surveyMarks"]["terrainVersion"] == references["terrainVersion"]
        point, = shared["surveyMarks"]["marks"]
        assert (point["ufi"], point["heightClass"], point["terrainAhdM"]) == (52351966, "level-adjusted", 111.77)
    assert property_data["address"]["id"] == 29790
    assert property_data["pinCheck"]["relation"] == "inside"
    assert property_data["pinCheck"]["edgeDistanceM"] == 6.95
    assert "vicmapAlternative" not in property_data["pinCheck"]
    outside = await call("get_property", key="28826")
    validate(outside, "property")
    assert outside == get("/properties/60aa7490-c2a0-4154-ab05-732cedc0a658")
    position = outside["pinCheck"]
    assert position["relation"] == "outside" and position["edgeDistanceM"] == 263.232
    alternative = position["vicmapAlternative"]
    assert alternative["separationM"] == 278.693 and alternative["edgeDistanceM"] == 7.874
    assert alternative["address"]["uuid"] == "vicmap-addr-54164070"
    inside = await call("get_property", key=alternative["address"]["uuid"])
    validate(inside, "property")
    assert inside["address"] == alternative["address"] and "vicmapAlternative" not in inside["pinCheck"]
    assert inside["pinCheck"]["relation"] == "inside" and inside["pinCheck"]["edgeDistanceM"] == 7.874
    reciprocal = inside["pinCheck"]["localAlternative"]
    assert reciprocal["address"] == outside["address"] and reciprocal["edgeDistanceM"] == 263.232
    assert reciprocal["separationM"] == alternative["separationM"]
    assert reciprocal.get("nearby") == alternative.get("nearby")
    if "surroundings" in outside:
        assert outside["layers"]["surroundings"]["count"] == 126
        assert inside["layers"]["surroundings"]["count"] == 104
        overlap = alternative["nearby"]
        assert overlap["version"] == inside["surroundings"]["version"] == outside["surroundings"]["version"]
        assert overlap["radiusM"] == 120
        assert [len(overlap[k]) for k in ("localOnly", "shared", "vicmapOnly")] == [122, 4, 100]
        assert "tr_road.58433344" in overlap["shared"]
        parcel_only = await call("get_property", key="vicmap-addr-173026800")
        validate(parcel_only, "property")
        assert parcel_only["surroundings"]["parcels"] == 11
        assert parcel_only["surroundings"]["nearestTransport"] == {}
    else:
        assert "nearby" not in alternative
    assert property_data["metrics"]["grade"] > 5
    assert property_data["planning"]["areaM2"] == 0
    assert property_data["frontages"] and property_data["elevation"]["profiles"]
    if os.getenv("ADDR_EXPECT_SERVICE_AREAS") == "1" or "serviceAreas" in property_data:
        areas = property_data["serviceAreas"]
        assert {r["name"] for r in areas["areas"] if r["relation"] == "inside"} == {
            "AusNet", "Yarra Valley Water", "Melbourne Water", "Southern Rural Water",
        }
        for pin, count in [("13342", 0), ("13473", 2), ("10001", 1)]:
            mapped = await call("get_property_layer", key=pin, layer="providers")
            validate(mapped, "layer")
            assert mapped == get(f"/properties/{pin}/layers/providers")
            assert len([r for r in mapped["serviceAreas"]["areas"]
                        if r["layer"] == "electricity_distributor" and r["relation"] != "nearby"]) == count
    await call("get_property_layer", key="1", layer="providers", error=True)
    assert "stormwater" not in property_data
    city = get("/properties/2001")
    assert "pinCheck" not in city
    if os.getenv("ADDR_EXPECT_SURROUNDINGS") == "1" or "surroundings" in city:
        for address, total, at_pin in [("2001", 34, 1), ("3036", 59, 2), ("7009", 25, 0), ("9596", 138, 1)]:
            summary = await call("get_property", key=address)
            validate(summary, "property")
            assert summary["layers"]["surroundings"]["count"] == total
            context = summary["surroundings"]
            assert len(context["atPin"]) == at_pin
            assert {s["layer"] for s in context["sources"]} == {"tr_road", "road_casement_polygon", "parcel_view"}
            features = []
            for offset in range(0, total, 100):
                mapped = await call("get_property_layer", key=address, layer="surroundings", limit=100, offset=offset)
                validate(mapped, "layer")
                assert mapped["surroundings"] == context
                assert mapped == get(f"/properties/{address}/layers/surroundings?limit=100&offset={offset}")
                features.extend(f["properties"]["surrounding"] for f in mapped["features"])
                assert mapped["page"]["nextOffset"] == (len(features) if len(features) < total else None)
            assert len(features) == total == len({(f["layer"], f["ufi"]) for f in features})
            assert [f for f in features if f["relation"] != "nearby"] == context["atPin"]
            assert all(row in features for row in context["nearestTransport"].values())
            if address == "3036":
                assert context["nearestTransport"]["roadCasement"] in context["atPin"]
            assert all(("nearestPoint" in f) == (f["relation"] == "nearby") for f in features)
    else:
        assert city["layers"]["surroundings"]["count"] is None
        await call("get_property_layer", key="2001", layer="surroundings", error=True)
    if os.getenv("ADDR_EXPECT_STORMWATER") == "1" or "stormwater" in city:
        for address, count in [("2001", 8), ("4872", 221), ("5012", 0), ("5018", 63), ("9564", 57)]:
            key = get("/properties/"+address)["address"]["uuid"]
            summary = await call("get_property", key=key)
            assert summary["layers"]["stormwater"]["count"] == count
            validate(summary, "property")
            items = []
            while True:
                offset = len(items)
                mapped = await call("get_property_layer", key=key, layer="stormwater", limit=100, offset=offset)
                validate(mapped, "layer")
                assert mapped["stormwater"] == summary["stormwater"]
                assert mapped == get(f"/properties/{key}/layers/stormwater?limit=100&offset={offset}")
                items.extend(f["properties"]["stormwater"] for f in mapped["features"])
                if mapped["page"]["nextOffset"] is None:
                    break
                assert mapped["page"]["nextOffset"] == len(items) > offset
            assert len(items) == count == len({item["key"] for item in items})
            if address == "5018":
                entry, = (r for r in items if r["key"] == "pipe-1451331")
                assert entry["downstream"] == {"number": 1151657, "endpointGapM": 3898.106}
            if address == "9564":
                assert any("reference" not in r and r["key"].startswith("pipe-local-") for r in items)
    else:
        assert city["layers"]["stormwater"]["count"] is None
        await call("get_property_layer", key="2001", layer="stormwater", error=True)
    for layer in catalog["layers"]:
        if (layer == "stormwater" or (layer == "surroundings" and "surroundings" not in property_data)
                or (layer == "providers" and "serviceAreas" not in property_data)):
            assert property_data["layers"][layer]["count"] is None
            await call("get_property_layer", key=CAMBRIDGE, layer=layer, error=True)
            continue
        payload = await call("get_property_layer", key=CAMBRIDGE, layer=layer, limit=2)
        validate(payload, "layer")
        assert payload["page"]["total"] == property_data["layers"][layer]["count"]
        assert len(payload["features"]) <= 2
        version = payload["layerVersion"]
        assert len(version) == 24 and all(c in "0123456789abcdef" for c in version)
        assert payload == get(f"{prefix}/layers/{layer}?limit=2&layerVersion={version}")
        if layer == "surroundings":
            assert payload["surroundings"] == property_data["surroundings"]
            assert payload["surroundings"]["atPin"][0]["pfi"] == "3228117"
            nearest = property_data["surroundings"]["nearestTransport"]
            assert {name: (row["ufi"], row["distanceM"]) for name, row in nearest.items()} == {
                "roadCasement": ("896288156", 6.95), "trail": ("67112028", 9.69),
                "unnamedRoad": ("51103946", 22.046), "namedRoad": ("51137562", 35.888),
            }
            assert all("nearestPoint" in row for row in nearest.values())
        if layer == "providers":
            assert payload["serviceAreas"] == property_data["serviceAreas"]
            assert payload == get(prefix + "/layers/providers?limit=2")
            assert payload["page"]["nextOffset"] == 2
        if layer == "trees":
            assert payload == get(prefix + "/layers/trees?limit=2")
            assert payload["page"]["nextOffset"] == 2
            next_page = await call("get_property_layer", key=CAMBRIDGE, layer=layer, limit=3,
                                   offset=payload["page"]["nextOffset"], layer_version=version)
            assert next_page == get(prefix + "/layers/trees?limit=3&offset=2")
            assert next_page["layerVersion"] == version
            assert next_page["features"][0] not in payload["features"]
            stale = "0" * 24
            await call("get_property_layer", key=CAMBRIDGE, layer=layer, offset=2, layer_version=stale, error=True)
            get(f"{prefix}/layers/trees?offset=2&layerVersion={stale}", status=422)
            get(f"{prefix}/layers/trees?layerVersion=invalid", status=400)
        if layer == "street":
            surface = payload["street"]["surfaces"][0]
            assert surface["key"] in {item["properties"]["key"] for item in payload["features"]}
            assert surface["rows"] * surface["columns"] == len(surface["green"]) == len(surface["dark"])
        if layer == "elevation":
            assert payload["features"][0]["properties"]["groundMetresAhd"] == property_data["elevation"]["profiles"][0]["samples"]
    if os.environ.get("ADDR_EXPECT_TREE_SURVEY") == "1":
        wetland = "vicmap-addr-51696510"
        for layer in ("trees", "survey"):
            data = await call("get_property_layer", key=wetland, layer=layer, limit=100)
            validate(data, "layer")
            assert data == get(f"/properties/{wetland}/layers/{layer}?limit=100")
            if layer == "trees":
                patch, = [f["properties"] for f in data["features"] if "Canopy patch" in f["properties"]["label"]]
                assert "height" not in patch and round(patch["area"], 2) == 5534.38
                facts = {f["name"]: f["value"] for f in patch["facts"]}
                assert facts["2019 positions with heights"] == 22
                assert facts["2017–18 LiDAR range"] == "6.83–18.33 m"
                assert facts["Median historical height"] == 9.98
            else:
                assert len(data["features"]) == 43
                assert all(f["geometry"]["type"] == "Point" for f in data["features"])
    shell = await call("get_property_model", key=CAMBRIDGE)
    validate(shell, "model")
    assert shell == get(prefix + "/model") and shell["baseAhd"] is not None
    assert shell["measurements"]["planM2"] == property_data["roof"]["areaM2"]
    trial = await call("get_property_model", key=CAMBRIDGE, trial_height_m=6.5)
    assert trial == get(prefix + "/model?trialHeightM=6.5")
    assert trial["measurements"]["peakM"] == 6.5 and trial["trialHeightM"] == 6.5
    assert trial["sourceVersion"] == shell["sourceVersion"]
    assert trial["measurements"]["planM2"] == shell["measurements"]["planM2"]
    await call("get_property_model", key=CAMBRIDGE, trial_height_m=1, error=True)
    assert not shell.get("sunlight")
    solar = await call("get_property_model", key=CAMBRIDGE, include_sun=True)
    validate(solar, "model")
    assert solar == get(prefix + "/model?includeSun=true")
    assert solar["points"] == shell["points"]
    assert solar["sharedRoof"] is False
    assert solar["sunlight"]["sampleMinutes"] == 1
    shared = await call("get_property_model", key="29778", include_sun=True)
    assert shared["sharedRoof"] and shared["sunlight"]["unavailable"]
    facets = solar["sunlight"]["facets"]
    assert len(facets) == 11
    assert any(f["winter"]["hours"] < f["winter"]["withoutTreesHours"] for f in facets)
    unavailable = await call("get_property_model", key="28374", include_sun=True, rain_mm=1)
    validate(unavailable, "model")
    assert unavailable["sunlight"]["unavailable"] and not unavailable["sunlight"]["facets"]
    assert unavailable["catchment"]["grossLitres"] > 0
    for indices in shell["groups"].values():
        assert len(indices) % 3 == 0 and min(indices) >= 0 and max(indices) < len(shell["points"])
    areas = await call("list_measurement_areas")
    validate(areas, "measurementAreas")
    assert areas == get("/measurement-areas")
    options = {a["suburb"]: a["counts"] for a in areas["areas"]}
    assert len(options) == len(areas["areas"]) and options["MOOROOLBARK"]["width"] > 0
    assert options["DOCKLANDS"]["buildings"] and "width" not in options["DOCKLANDS"]
    assert all(isinstance(n, int) and n > 0 for counts in options.values() for n in counts.values())
    selection = await call("query_measurement_sites")
    validate(selection, "measurementSites")
    assert selection == get("/measurement-sites")
    targets = selection["rows"]
    assert selection["page"]["total"] == sum(selection["counts"].values())
    assert len(targets) == len({r["siteGroup"] for r in targets}) == 12
    assert [r["stratum"] for r in targets] == ["shared", "partial", "flat", "slope"] * 3
    assert all(r["uuid"] in r["members"] and set(r) == {"uuid", "name", "members", "stratum", "siteGroup"}
               for r in targets)
    more = await call("query_measurement_sites", offset=selection["page"]["nextOffset"], version=selection["version"])
    validate(more, "measurementSites")
    assert more["version"] == selection["version"] and more["page"]["offset"] == 12
    members = [uuid for r in targets + more["rows"] for uuid in r["members"]]
    assert len(members) == len(set(members))
    await call("query_measurement_sites", metric="grade", error=True)
    await call("query_measurement_sites", version="0"*32, error=True)
    validate(get("/measurement-sites?version=" + "0"*32, 422), "measurementSites", "422")
    print("Independent measurement sites, privacy, paging and version checks passed", flush=True)
    quality = await call("query_property_quality", signal="conflict", limit=10)
    validate(quality, "propertyQuality")
    assert quality == get("/quality?signal=conflict&limit=10")
    assert quality["records"] == quality["addresses"] + quality["linked"]
    coverage = {c["key"]: c for c in quality["comparisons"]}
    assert 0 < coverage["metric.width"]["compared"] <= quality["linked"]
    assert 0 < coverage["roof.height"]["conflicts"] <= coverage["roof.height"]["compared"] <= quality["linked"]
    assert any(r["uuid"] == CAMBRIDGE and r["peerUuid"] == "vicmap-addr-50999467" for r in quality["rows"])
    await call("query_property_quality", version="0"*32, error=True)
    record = await call("get_property_record", key=CAMBRIDGE, limit=1)
    validate(record, "propertyRecord")
    assert record == get(prefix + "/record?limit=1")
    assert next(r["siteGroup"] for r in quality["rows"] if r["uuid"] == CAMBRIDGE) == record["identity"]["siteGroup"]
    assert record["page"]["nextOffset"] == 1 and len(record["dimensions"]) >= 17
    assert sum(d["total"] for d in record["dimensions"]) == record["page"]["total"]
    roofs = await call("get_property_record", key="29790", version=record["version"], dimension="roofs", include_geometry=True)
    validate(roofs, "propertyRecord")
    height = next(f for f in roofs["readings"] if f["key"] == "roof.height")
    assert height["geometry"]["type"] == "Polygon" and float(height["original"]) == property_data["roof"]["heightM"]
    assert all(f["dimension"] == "roofs" for f in roofs["readings"])
    whole = get(prefix + "/record?limit=4096&version=" + record["version"])
    validate(whole, "propertyRecord")
    fields = {f["key"]: f for f in whole["readings"]}
    assert len(fields) == record["page"]["total"] == len({f["version"] for f in whole["readings"]})
    assert all("geometry" not in f and "geometry" not in f.get("reviewed", {}) for f in fields.values())
    assert "original" not in fields["observed.runoff.entry"]
    assert fields["runoff.upstream"]["original"] == fields["runoff.area"]["original"] == "700"
    assert {"scenario.shade", "scenario.tree-shade", "scenario.direct", "scenario.wind", "scenario.wet"} <= fields.keys()
    if os.getenv("ADDR_EXPECT_RAINFALL") == "1":
        assert fields["gauge.229249A.day"]["original"] == "57.4"
    if os.getenv("ADDR_EXPECT_WIND") == "1":
        assert any(f["key"].startswith("wind.") and f["unit"] == "%" for f in fields.values())
    assert not any(key in f for f in fields.values() for key in ("evidence", "annotations", "notes", "tags", "actor"))
    print("Verified", len(fields), "property readings, modelled examples, missing observations and source bindings.")
    await call("get_property_record", key=CAMBRIDGE, version="0"*32, error=True)
    await call("get_property_record", key=CAMBRIDGE, dimension="imaginary", error=True)
    section = await call("get_ground_section", key=CAMBRIDGE)
    validate(section, "groundSection")
    assert section == get(prefix + "/ground-section")
    assert section["frontage"] == 1 and section["alongPercent"] == 50 and section["runoff"]["excessMm"] == 10
    assert not section["features"] and "grid" not in section["runoff"]
    assert section["section"]["samples"][0]["distanceM"] == 0 and section["section"]["fallOnLotM"] > 3
    pinned = await call("get_ground_section", key="29790", version=section["version"], include_map=True,
                        frontage=1, along_percent=25, excess_mm=0)
    validate(pinned, "groundSection")
    assert pinned == get(prefix + "/ground-section?includeMap=true&frontage=1&alongPercent=25&excessMm=0")
    assert pinned["runoff"]["incomingL"] == 0 and pinned["runoff"]["grid"]["downstream"]
    assert pinned["runoff"]["shifts"] == section["runoff"]["shifts"]
    wide = await call("get_ground_section", key="30288", margin_m=80)
    assert wide == get("/properties/30288/ground-section?marginM=80")
    assert wide["runoff"]["comparison"]["atEdge"] and wide["runoff"]["marginM"] == 80
    extra = await call("get_ground_section", key="30288", include_upstream=True)
    validate(extra, "groundSection")
    assert extra == get("/properties/30288/ground-section?includeUpstream=true")
    flow = extra["runoff"]
    assert flow["upstream"]["additionalCells"] == 47 and not flow["upstream"]["runs"]
    assert flow["contributingM2"] == 1988 and flow["upstream"]["contributingM2"] == wide["runoff"]["contributingM2"]
    await call("get_ground_section", key=CAMBRIDGE, version="0"*24, error=True)
    terrain = await call("get_property_terrain", key=CAMBRIDGE)
    validate(terrain, "terrain")
    assert terrain == get(prefix + "/terrain")
    assert min(v for v in terrain["grid"]["values"] if v is not None) > 90
    catchment = await call("get_property_model", key=CAMBRIDGE, rain_mm=10)
    validate(catchment, "model")
    rain = catchment["catchment"]
    assert rain["grossLitres"] == 10 * shell["measurements"]["planM2"]
    assert abs(sum(f["grossLitres"] for f in rain["facets"]) - rain["grossLitres"]) < .1
    assert (await call("get_property_model", key=CAMBRIDGE, rain_mm=0))["catchment"]["grossLitres"] == 0
    lot = await call("get_property_terrain", key="28345", scope="lot")
    validate(lot, "terrain")
    assert lot["scope"] == "lot" and not lot["buffered"]
    assert sum(v is not None for v in lot["grid"]["values"]) == 873
    await call("get_property_terrain", key="28345", error=True)
    await check_urban_heat(call, validate)
    site = await call("get_site_assessment", key="28345")
    validate(site, "assessment")
    design = await call("get_site_design", key="28374", detail=True)
    validate(design, "design")
    assert design == get("/properties/28374/design?detail=true")
    assert design["sitePfi"] == 50998367 and design["snapshot"] == site["release"]["version"]
    # Both configurations are useful in development. When checking the
    # standard release, fail if the reader picked up either local source.
    if os.environ.get("ADDR_EXPECT_STANDARD") == "1":
        assert not site["release"]["study"], "Local study enabled on the standard release"
        assert not design["utilities"]["available"], "Local utilities enabled on the standard release"
        verify_standard_release(design["snapshot"])
    await verify_hydro(call, validate, design.get("hydroVersion"))
    await verify_service_layers(call, validate, design["utilities"])
    assert abs(design["rain"]["grossL"] - design["lotM2"] * 30) < 1e-5
    assert design["rain"]["existing"]["capturedL"] == 0
    assert design["shade"]["unavailable"] and not design["shade"]["samples"]
    # The same hillside footprint must use the selected roof and crown scan
    # when opened through the district ID or the matched local search result.
    light = await call("get_site_design", key="vicmap-addr-50999467", polygon=HILL_SKETCH, hour=16, detail=True)
    validate(light, "design")
    assert light["shade"]["uuid"] == CAMBRIDGE and len(light["shade"]["samples"]) == 16
    compact = await call("get_site_design", key=CAMBRIDGE, polygon=HILL_SKETCH, hour=16)
    validate(compact, "design")
    assert compact["sun"] == light["sun"] and not compact["shade"]["samples"]
    assert "cells" not in compact and "cells" not in light
    mapped = await call("get_site_design", key=CAMBRIDGE, polygon=HILL_SKETCH, hour=16, include_cells=True)
    validate(mapped, "design")
    query = urlencode(dict(polygon=json.dumps(HILL_SKETCH), hour=16, includeCells="true"))
    assert mapped == get(f"/properties/{CAMBRIDGE}/design?{query}")
    cells = mapped.pop("cells")
    assert mapped == compact and cells["elevation"] and cells["credit"]
    assert len(cells["areaM2"]) == cells["rows"] * cells["cols"]
    assert sum(a > 0 for a in cells["areaM2"]) == 1443
    assert abs(sum(cells["shadow"]["shadedM2"]) - compact["sun"]["shadowM2"]) < 1e-6
    for stage in ("existing", "proposed"):
        assert abs(sum(cells[stage]["leavingL"]) - compact["rain"][stage]["edgeL"]) < 1e-6
        assert abs(sum(cells[stage]["remainingL"]) - compact["rain"][stage]["remainingL"]) < 1e-6
    unsupported = await call("get_site_design", key="28434", include_cells=True)
    assert "cells" not in unsupported and unsupported["rain"]["existing"]["edgeL"] is None
    if light["planning"]["available"]:
        version = light["planning"]["version"]
        [overlay] = [c for c in design["planning"]["controls"] if c["code"] == "SBO"]
        assert overlay["repairedSourceIds"] == ["20829905"]
        repair = await call("get_site_design", key="vicmap-addr-50998850", planning_version=version,
                            setback_m=2, street_setback_m=6)
        validate(repair, "design")
        assert any(p["sourceRepaired"] and p["pfi"] == "1347598" for p in repair["planning"]["parcels"])
        [edge] = repair["planning"]["streetEdges"]
        assert edge["method"] == "roadReserve" and edge["road"] == "MILTON COURT"
        assert edge["reservePfis"] == ["218438800"] and edge["boundaryPfis"] == ["407610571"]
        assert not edge.get("geometry") and round(repair["envelope"]["remainingM2"], 1) == 657
        await call("get_site_design", key="vicmap-addr-53335131", street_setback_m=6, error=True)
        checked = await call("get_site_design", key=CAMBRIDGE, planning_version=version,
                             setback_m=2, street_setback_m=6, avoid_codes="TRZ3")
        validate(checked, "design")
        assert checked == get(f"/properties/{CAMBRIDGE}/design?setbackM=2&streetSetbackM=6&avoidCodes=TRZ3&planningVersion={version}")
        assert round(checked["envelope"]["remainingM2"], 1) == 945.9
        assert checked["envelope"]["avoidCodes"] == ["TRZ3"] and not checked["envelope"].get("remaining")
        assert not checked["planning"]["boundaries"] and all(not c.get("geometry") for c in checked["planning"]["controls"])
        assert len(light["planning"]["boundaries"]) == 7 and light["planning"]["fieldnotePoints"] == 1
        assert sum(c["small"] for c in light["planning"]["controls"]) == 1
        await call("get_site_design", key=CAMBRIDGE, planning_version="0"*24, error=True)
    await call("get_site_design", key=CAMBRIDGE, avoid_codes="UNKNOWN", error=True)
    await call("get_site_design", key=CAMBRIDGE, setback_m=-1, error=True)
    impact = light["sun"]["impact"]
    assert 0 < impact["treeM2"] <= impact["overlapM2"]
    assert abs(impact["addedM2"] + impact["overlapM2"] - light["sun"]["shadowM2"]) < 1e-6
    sketch = [[145.3230635597, -37.7878049063], [145.3230910416, -37.7877555777],
              [145.3230494333, -37.7877410973], [145.3230219514, -37.7877904258]]
    await verify_surface_storage(call, validate, sketch)
    comparison = await call("get_site_design", key="28374", polygon=sketch, storage_l=500, season="summer",
                            height_m=4, snapshot=design["snapshot"])
    validate(comparison, "design")
    assert round(comparison["rain"]["changeL"]) == -260
    assert round(comparison["proposal"]["areaM2"]) == 24
    assert comparison["sun"]["altitude"] > 60 and comparison["sun"]["heightM"] == 4
    assert all(not r["paths"] for r in comparison["utilities"]["records"])
    assert not comparison["rain"].get("outlet")
    for percent in (0, 50, 100):
        moved = await call("get_site_design", key="28374", polygon=sketch, storage_l=500, outlet_percent=percent)
        validate(moved, "design")
        outlet = moved["rain"]["outlet"]
        assert outlet["percent"] == percent and outlet["routed"] and round(outlet["releasedL"]) == 220
        assert round(moved["rain"]["changeL"]) == -260
        assert abs(outlet["lon"] - sketch[2 if percent == 50 else 0][0]) < 1e-8
        balance = moved["rain"]["proposed"]
        assert abs(balance["edgeL"] + balance["remainingL"] - balance["runoffL"]) < 1e-5
    await call("get_site_design", key="28374", outlet_percent=0, error=True)
    if comparison["utilities"]["available"]:
        assert len(comparison["proposal"]["contacts"]) == 3
    else:
        assert comparison["utilities"]["records"] == [] and not comparison["proposal"]["contacts"]
    await call("get_site_design", key="28374", polygon=[[0, 0], [1, 2], [3, 3]], error=True)
    assert site == get("/properties/28345/assessment")
    assert site["site"] == get("/properties/vicmap-addr-50998375/assessment")["site"]
    assert round(site["site"]["planningM2"], 1) == 215.9
    assert site["site"]["planningBuildingM2"] == 0
    assert site["site"]["groundCoverage"] == "lotOnly" and site["site"]["groundSamples"] == 873
    version = site["release"]["version"]
    study = bool(site["release"]["study"])
    # Study readings are private, so their expected values come from a local file.
    reviewed = study_expected.load(site["release"]["study"]) if study else None
    if study:
        assert study_expected.rounded("site", site["site"]) == reviewed["site"]
    else:
        assert site["site"]["studyM2"] is site["site"]["studyBuildingM2"] is None
        assert not site["release"]["studyUrl"] and not site["site"]["studies"]
        assert all(layer["kind"] != "study" for layer in site["site"]["layers"])
        get("/sites?flood=study&limit=1", status=422)
        await call("query_sites", flood="study", error=True)
    district = await call("query_sites", limit=1)
    validate(district, "sites")
    kipling_street = await call("query_sites", street_name="Kipling Avenue", limit=100)
    [linked] = kipling_street["streetMatches"].values()
    assert linked["id"] == 425155761 and linked["streetName"] == "KIPLING AVENUE"
    assert linked in next(site for site in kipling_street["results"] if site["addresses"][0]["id"] == 423893630)["addresses"]
    avenue = await call("query_sites", street_name="Kipling Avenue", flood="planning", limit=50)
    validate(avenue, "sites")
    assert avenue == get("/sites?streetName=Kipling%20Avenue&flood=planning&limit=50")
    assert avenue["totals"]["sites"] == len(avenue["results"]) == 40
    assert all(any(a["streetName"] == "KIPLING AVENUE" for a in s["addresses"]) for s in avenue["results"])
    road = await call("query_sites", street_name="Cambridge Road", min_grade=10, canopy_below=15)
    assert road == get("/sites?streetName=cambridge%20%20road&minGrade=10&canopyBelow=15")
    assert road["totals"]["sites"] == 15
    await call("query_sites", street_name="Cambridge", error=True)
    if district.get("planning"):
        control_version = district["planning"]["version"]
        assert control_version == light["planning"]["version"]
        code = await call("query_sites", planning_code="SBO", min_control_percent=1,
                          planning_version=control_version, geometry="all", limit=3)
        validate(code, "sites")
        assert code == get(f"/sites?planningCode=SBO&minControlPercent=1&planningVersion={control_version}&geometry=all&limit=3")
        assert code["totals"]["sites"] == 824
        assert any(r["planningMatch"]["repairedSourceIds"] for r in code["results"])
        assert all(r["planningMatch"]["percent"] >= 1 for r in code["results"])
        for row in code["results"]:
            [layer] = [item for item in row["layers"] if item["kind"] == "control"]
            assert layer["geometry"]["type"] in ("Polygon", "MultiPolygon")
        await call("query_sites", planning_code="SBO", cursor=code["nextCursor"], error=True)
        await call("query_sites", planning_code="UNKNOWN", error=True)
        await call("query_sites", planning_code="SBO", planning_version="0" * 24, error=True)
        assert get("/sites?planningCode=TRZ3&minControlPercent=1")["totals"]["sites"] == 0
    else:
        await call("query_sites", planning_code="SBO", error=True)
    await call("query_sites", min_control_percent=0, error=True)
    totals = district["totals"]
    assert (totals["sites"], totals["addresses"], totals["planningHits"]) == (9917, 10352, 955)
    assert round(totals["lotM2"]) == 10419351 and round(totals["stripM2"]) == 555564
    assert (totals["lotGrids"], totals["bufferedGrids"], totals["groundSamples"]) == (9223, 8754, 6258455)
    for kind, count in [("lot", 9223), ("buffered", 8754), ("lotOnly", 469), ("slopeOnly", 60), ("missing", 634)]:
        subset = await call("query_sites", ground=kind, limit=1)
        assert subset["totals"]["sites"] == count
        row = subset["results"][0]
        if kind != "lot":
            assert row["groundCoverage"] == kind
        if kind in ("slopeOnly", "missing"):
            assert row["groundSamples"] is None and row["groundStepM"] is None
        else:
            assert row["groundSamples"] >= 4 and row["groundStepM"] in (1, 2, 3)
    if study:
        assert get("/sites?ground=lotOnly&flood=either&limit=1")["totals"]["sites"] == reviewed["selections"]["lotOnly"]
    await call("query_sites", ground="lot", cursor=district["nextCursor"], error=True)
    wide = await call("query_sites", min_strip_width=26.5, limit=40)
    assert wide["totals"]["sites"] == 36 and all(r["stripWidthM"] >= 26.5 for r in wide["results"])
    cambridge = next(r for r in wide["results"] if r["addresses"][0]["id"] == 50999467)
    assert cambridge["stripComparison"] == {"medianM": 4.25, "measuredSites": 5502, "atLeastAsWide": 36}
    await call("query_sites", min_strip_width=26.5, cursor=district["nextCursor"], error=True)
    flood = "either" if study else "planning"
    query = dict(flood=flood, min_grade=10, canopy_below=10, strip="estimated", limit=7, snapshot=version)
    page = await call("query_sites", **query)
    all_rows = get(f"/sites?minGrade=10&canopyBelow=10&flood={flood}&strip=estimated&limit=100")
    assert all_rows["totals"]["sites"] == (reviewed["selections"]["worked"] if study else 16)
    rows = list(page["results"])
    while page.get("nextCursor"):
        page = await call("query_sites", **query, cursor=page["nextCursor"])
        assert page["totals"] == all_rows["totals"]
        rows.extend(page["results"])
    assert rows == all_rows["results"]
    if study:
        assert study_expected.rounded("totals", totals) == reviewed["totals"]
        assert get("/sites?review=boundary&limit=1")["totals"]["sites"] == reviewed["selections"]["boundary"]
    bounds = await call("query_sites", bbox="145.31,-37.79,145.32,-37.78", limit=1)
    poly = [[145.31, -37.79], [145.32, -37.79], [145.32, -37.78], [145.31, -37.78]]
    polygon = await call("query_sites", polygon=poly, limit=1)
    validate(bounds, "sites")
    validate(polygon, "sites")
    assert bounds["totals"] == polygon["totals"]
    assert bounds["totals"]["sites"] == 1149
    assert round(bounds["totals"]["within"]["lotM2"]) == 808757
    assert 0 < bounds["results"][0]["within"]["lotM2"] <= bounds["results"][0]["lotM2"]
    assert bounds["results"][0]["within"] == polygon["results"][0]["within"]
    assert not totals.get("within")
    assert (bounds["totals"]["within"]["studyM2"] is not None) is study
    await call("query_sites", polygon=[poly[i] for i in [0, 2, 1, 3]], error=True)
    await call("query_sites", snapshot="0" * 24, error=True)
    await call("query_sites", review="trees", cursor=district["nextCursor"], error=True)
    print("Site snapshots, regions, matched IDs, mapped clips, roof rainfall and strict terrain passed", flush=True)
    rows = await call("compare_properties", metric="grade", minimum=7, maximum=15, limit=3)
    validate(rows, "compare")
    assert rows == get("/compare?metric=grade&min=7&max=15&limit=3")
    assert rows["missing"] >= 0 and len(rows["results"]) == 3
    assert all(7 <= r["value"] <= 15 for r in rows["results"])
    assert rows["results"][0]["value"] >= rows["results"][1]["value"]
    overlaps = await call("compare_properties", metric="planningOverlap", overlap="any", group="site", limit=1)
    assert overlaps == get("/compare?metric=planningOverlap&overlap=any&group=site&limit=1")
    assert overlaps["page"]["total"] > 0 and 0 < overlaps["results"][0]["value"] <= 100
    parts = [get("/compare?metric=planningOverlap&overlap=" + part + "&group=site&limit=1")["page"]["total"]
             for part in ("partial", "full", "none")]
    assert sum(parts[:2]) == overlaps["page"]["total"]
    assert sum(parts) == get("/compare?metric=planningOverlap&group=site&limit=1")["page"]["total"]
    assert sum(parts) <= overlaps["measured"]
    print("Mooroolbark sites by overlap (part, whole, none)", parts, flush=True)
    top = await call("get_property", key=overlaps["results"][0]["uuid"])
    assert top["planning"]["percent"] == top["metrics"]["planningOverlap"] == overlaps["results"][0]["value"]
    print("Search, full property, all layers, paging, solid, terrain and comparison passed", flush=True)

    await verify_planting(call, validate)
    for example in catalog["examples"]:
        uuid, name = example["uuid"], example["scenario"]
        report = await call("explore_property_scenario", key=uuid, scenario=name, include_grid=True, series=True)
        validate(report, name)
        assert report == get(example["api"].removeprefix("/api/v1") + "?series=true")
        assert report["uuid"] == uuid and report["input"] == example["settings"]
        result = report["result"]
        points = report["series"]["points"]
        assert len(points) >= 8 and all(0 <= v["percent"] <= 100 for v in points)
        value = next(v["percent"] for v in points if v["at"] == report["input"][report["series"]["axis"]])
        assert value == result[report["series"]["measure"]]
        grid = result["grid"]
        assert len(grid["values"]) == grid["rows"] * grid["cols"]
        assert result["sampleAreaM2"] == sum(v is not None for v in grid["values"]) * grid["step"]**2
        if name == "flood":
            assert report["evidence"]["roofs"] is None and report["evidence"]["crowns"] is None
            assert result["wetM2"] == sum(v is not None and v > 0 for v in grid["values"]) * grid["step"]**2
            assert result["maxDepth"] == max(v for v in grid["values"] if v is not None)
            assert 0 < report["planning"]["percent"] < 100
            assert report["planning"]["controls"][0]["code"].startswith("SBO")
            changed = await call("explore_property_scenario", key=uuid, scenario=name, rise=2)
            assert changed["result"]["wetM2"] > result["wetM2"]
            assert changed["planning"] == report["planning"]
        else:
            assert all(p["withTrees"] == p["percent"] and p["withoutTrees"] is not None for p in points)
            if name == "heat":
                shade = report["duration"]["addedShade"]["values"]
                assert len(shade) == len(grid["values"]) and all(v is None or 0 <= v <= 9 for v in shade)
                assert report["duration"]["threeHourM2"] == sum(
                    v is not None and v >= 3 for v in shade
                ) * grid["step"]**2
            assert report["evidence"]["roofs"] > 0 and report["evidence"]["crowns"] > 0
            changed = await call("explore_property_scenario", key=uuid, scenario=name, trees=False)
            other = changed["result"]
            if name == "heat":
                assert result["shadeM2"] == grid["values"].count(0) * grid["step"]**2
                assert result["shadeM2"] - other["shadeM2"] == result["treeShadeM2"] > 0
            else:
                assert other["openPercent"] > result["openPercent"]
        assert "grid" not in changed["result"]
        print(name, {k: v for k, v in result.items() if k not in {"grid", "assumptions"}}, flush=True)
    assert (await call("get_property", key=DISTRICT))["address"]["uuid"] == DISTRICT
    absent = await call("get_property", key=DOCKLANDS)
    validate(absent, "property")
    assert absent["elevation"] is None and absent["planning"] is None
    assert absent["metrics"]["grade"] is None
    missing = await call("explore_property_scenario", key=DOCKLANDS, scenario="heat")
    validate(missing, "heat")
    assert missing["result"] is None and missing["unavailable"]
    await call("get_property_layer", key=DOCKLANDS, layer="planning", error=True)
    await call("get_property_model", key=DOCKLANDS, error=True)
    await call("explore_property_scenario", key=CAMBRIDGE, scenario="wind", rise=1, error=True)
    await call("compare_properties", metric="grade", overlap="any", error=True)
    await call("get_property", key="../secrets", error=True)
    await call("get_property", key="00000000-0000-0000-0000-000000000000", error=True)
    rejected = {
        "suburbs": ["/suburbs?postcode=313", "/suburbs?limit=201"],
        "suburbProfile": ["/suburbs/21755?version=stale"],
        "suburbBoundary": ["/suburbs/21755/boundary?preview=xyz"],
        "suburbProperties": ["/suburbs/21755/properties?offset=-1"],
        "compareSuburbs": ["/compare/suburbs?codes=21755"],
        "comparables": [prefix + "/comparables?version=bad"],
        "valuation": [prefix + "/valuation?version=bad"],
        "sites": ["/sites?flood=none", "/sites?bbox=1,2,3,1", "/sites?limit=251", "/sites?canopyBelow=130"],
        "design": ["/properties/28374/design?lossMm=-1", "/properties/28374/design?rainMm=NaN"],
        "assessment": ["/properties/28345/assessment?snapshot=stale"],
        "measurementAreas": ["/measurement-areas?metric=width"],
        "measurementSites": ["/measurement-sites?metric=grade", "/measurement-sites?limit=65",
                             "/measurement-sites?offset=-1", "/measurement-sites?version=bad"],
        "propertyQuality": ["/quality?signal=privileged", "/quality?metric=invalid", "/quality?limit=2501"],
        "propertyRecord": [prefix + "/record?dimension=__proto__", prefix + "/record?limit=4097", prefix + "/record?version=bad"],
        "groundSection": ["/properties/29790/ground-section?frontage=0", "/properties/29790/ground-section?excessMm=NaN"],
        "terrain": ["/properties/28345/terrain?scope=invalid"],
        "model": [prefix + "/model?rainMm=-1"],
        "search": ["/search", "/search?q=x&q=y", "/search?q=x&limit=13", "/search?q=x&lat=1"],
        "compare": ["/compare?metric=__proto__", "/compare?metric=lot&min=2&max=1"],
        "property": ["/properties/27Cambridge"],
        "layer": [prefix + "/layers/constructor", prefix + "/layers/trees?offset=-1"],
        "heat": [prefix + "/scenarios/heat?rise=1", prefix + "/scenarios/heat?trees=yes",
                 prefix + "/scenarios/heat?planting=%5B%5D", prefix + "/scenarios/heat?historicalHeights=maybe"],
        "flood": [prefix + "/scenarios/flood?rise=Infinity"],
        "wind": [prefix + "/scenarios/wind?bearing=360"],
    }
    for operation, suffixes in rejected.items():
        for suffix in suffixes:
            failure = get(suffix, 400)
            validate(failure, operation, "400")
            assert failure["code"] == 3 and failure["message"]
    missing_key = get("/properties/999999999999", 404)
    validate(missing_key, "property", "404")
    assert missing_key["code"] == 5
    unavailable = get("/properties/" + DOCKLANDS + "/terrain", 422)
    validate(unavailable, "terrain", "422")
    assert unavailable["code"] == 9
    print("District, unavailable and rejected requests passed", flush=True)


async def main():
    # Stop before the long run if the private study is installed without its expected values.
    study = get(study_expected.SITE)["release"]["study"]
    if study:
        study_expected.load(study)
    config = StdioServerParameters(command=sys.executable, args=["-m", "scripts.ml.property_mcp"],
                                   env={"ADDR_PROPERTY_API_URL": os.environ.get("ADDR_PROPERTY_API_URL", "http://127.0.0.1:3008")})
    async with stdio_client(config) as streams:
        async with ClientSession(*streams) as client:
            await check(client)


if __name__ == "__main__":
    asyncio.run(main())
