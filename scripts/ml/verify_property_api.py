"""Exercise the real Next server and a fresh MCP stdio process against installed study data."""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import sys

from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from . import property_mcp

CAMBRIDGE = "32db808e-1bd3-454c-a020-8512ee05b6e5"
DISTRICT = "vicmap-addr-50998190"
DOCKLANDS = "5d231741-7bdc-40ae-9645-de8db2bb10e8"


def get(endpoint, status=200):
    host, port = property_mcp._target()
    conn = http.client.HTTPConnection(host, port, timeout=75)
    try:
        conn.request("GET", "/api/v1" + endpoint)
        response = conn.getresponse()
        body = response.read()
        assert response.status == status, (endpoint, response.status, body[:120])
        assert "no-store" in response.getheader("Cache-Control", "")
        assert response.headers.get_content_type() == (
            "application/geo+json" if status == 200 and "/layers/" in endpoint else "application/json"
        )
        assert all(word not in body for word in (b"/Users/", b"file://", b"imageSha", b"modelSignature", b'"trial":'))
        return json.loads(body)
    finally:
        conn.close()


async def check(client):
    await client.initialize()
    tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    assert len(tools) == 8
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

    def validate(payload, ref):
        schema = {"$ref": "#/components/schemas/" + ref, "components": spec["components"]}
        Draft202012Validator(schema).validate(payload)

    async def call(name, error=False, **arguments):
        result = await client.call_tool(name, arguments, read_timeout_seconds=90)
        assert bool(result.is_error) == error, (name, str(result.content)[:200])
        if error:
            assert "Traceback" not in str(result.content)
            return None
        assert result.structured_content is not None
        return result.structured_content

    catalog = await call("list_property_examples")
    validate(catalog, "Catalog")
    assert catalog == get("")
    assert await read_resource("addr://property-api/catalog") == catalog
    assert {v["metric"] for v in catalog["metrics"]} == set(tools["compare_properties"].input_schema["properties"]["metric"]["enum"])
    assert set(catalog["layers"]) == set(tools["get_property_layer"].input_schema["properties"]["layer"]["enum"])
    found = await call("find_properties", q="27 Cambridge Rd", limit=2)
    validate(found, "Search")
    assert found == get("/search?q=27%20Cambridge%20Rd&limit=2")
    assert found["results"][0]["uuid"] == CAMBRIDGE
    prefix = "/properties/" + CAMBRIDGE
    property_data = await call("get_property", key=CAMBRIDGE)
    validate(property_data, "Property")
    assert await read_resource("addr://properties/" + CAMBRIDGE) == property_data
    assert property_data == get("/properties/29790") == get("/properties/" + CAMBRIDGE.upper())
    assert property_data["address"]["id"] == 29790
    assert property_data["metrics"]["grade"] > 5
    assert property_data["planning"]["areaM2"] == 0
    assert property_data["frontages"] and property_data["elevation"]["profiles"]
    for layer in catalog["layers"]:
        payload = await call("get_property_layer", key=CAMBRIDGE, layer=layer, limit=2)
        validate(payload, "Layer")
        assert payload["page"]["total"] == property_data["layers"][layer]["count"]
        assert len(payload["features"]) <= 2
        if layer == "trees":
            assert payload == get(prefix + "/layers/trees?limit=2")
            assert payload["page"]["nextOffset"] == 2
            assert payload["features"] != get(prefix + "/layers/trees?limit=2&offset=2")["features"]
        if layer == "street":
            surface = payload["street"]["surfaces"][0]
            assert surface["key"] in {item["properties"]["key"] for item in payload["features"]}
            assert surface["rows"] * surface["columns"] == len(surface["green"]) == len(surface["dark"])
        if layer == "elevation":
            assert payload["features"][0]["properties"]["groundMetresAhd"] == property_data["elevation"]["profiles"][0]["samples"]
    shell = await call("get_property_model", key=CAMBRIDGE)
    validate(shell, "Model")
    assert shell == get(prefix + "/model") and shell["baseAhd"] is not None
    assert shell["measurements"]["planM2"] == property_data["roof"]["areaM2"]
    for indices in shell["groups"].values():
        assert len(indices) % 3 == 0 and min(indices) >= 0 and max(indices) < len(shell["points"])
    terrain = await call("get_property_terrain", key=CAMBRIDGE)
    validate(terrain, "Terrain")
    assert terrain == get(prefix + "/terrain")
    assert min(v for v in terrain["grid"]["values"] if v is not None) > 90
    rows = await call("compare_properties", metric="grade", minimum=7, maximum=15, limit=3)
    validate(rows, "Comparison")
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

    for example in catalog["examples"]:
        uuid, name = example["uuid"], example["scenario"]
        report = await call("explore_property_scenario", key=uuid, scenario=name, include_grid=True, series=True)
        validate(report, "Scenario")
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
    validate(absent, "Property")
    assert absent["elevation"] is None and absent["planning"] is None
    assert absent["metrics"]["grade"] is None
    missing = await call("explore_property_scenario", key=DOCKLANDS, scenario="heat")
    validate(missing, "Scenario")
    assert missing["result"] is None and missing["unavailable"]
    await call("get_property_layer", key=DOCKLANDS, layer="planning", error=True)
    await call("get_property_model", key=DOCKLANDS, error=True)
    await call("explore_property_scenario", key=CAMBRIDGE, scenario="wind", rise=1, error=True)
    await call("compare_properties", metric="grade", overlap="any", error=True)
    await call("get_property", key="../secrets", error=True)
    await call("get_property", key="00000000-0000-0000-0000-000000000000", error=True)
    for suffix in ["/search", "/search?q=x&q=y", "/search?q=x&limit=13", "/search?q=x&lat=1", "/compare?metric=__proto__",
                   "/compare?metric=lot&min=2&max=1", "/properties/27Cambridge", prefix + "/layers/constructor",
                   prefix + "/layers/trees?offset=-1", prefix + "/scenarios/heat?rise=1", prefix + "/scenarios/heat?trees=yes",
                   prefix + "/scenarios/flood?rise=Infinity", prefix + "/scenarios/wind?bearing=360"]:
        validate(get(suffix, 400), "Error")
    validate(get("/properties/999999999999", 404), "Error")
    validate(get("/properties/" + DOCKLANDS + "/terrain", 422), "Error")
    print("District, unavailable and rejected requests passed", flush=True)


async def main():
    config = StdioServerParameters(command=sys.executable, args=["-m", "scripts.ml.property_mcp"],
                                   env={"ADDR_PROPERTY_API_URL": os.environ.get("ADDR_PROPERTY_API_URL", "http://127.0.0.1:3008")})
    async with stdio_client(config) as streams:
        async with ClientSession(*streams) as client:
            await check(client)


if __name__ == "__main__":
    asyncio.run(main())
