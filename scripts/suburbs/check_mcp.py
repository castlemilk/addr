"""Verify real local delivery through all seven MCP tools and the site filter."""

import asyncio
import os

from mcp.server.mcpserver.exceptions import ToolError

from scripts.ml.property_mcp import property_server

from .sources import check

CAMBRIDGE = "32db808e-1bd3-454c-a020-8512ee05b6e5"


async def run():
    # The adapter allows only a loopback HTTP origin with an explicit port.
    if "APP_URL" in os.environ:
        os.environ["ADDR_PROPERTY_API_URL"] = os.environ["APP_URL"]
    server = property_server()

    async def call(tool, **params):
        answer = await server.call_tool(tool, params)
        check(answer.structured_content, "Empty result from " + tool)
        return answer.structured_content

    found = await call("search_suburbs", postcode="3138", state="VIC")
    version = found["release"]["version"]
    sal = found["results"][0]["salCode"]
    check(sal == "21755", "Unexpected postcode match")
    profile = await call("get_suburb_profile", sal=sal, version=version)
    check(profile["suburb"]["addresses"] > 0 and profile["market"], "Missing profile")
    preview = await call("get_suburb_boundary", sal=sal, preview=True, version=version)
    check(preview["geometry"]["coordinates"] and preview["preview"], "Missing preview")
    # The largest installed detail must fit the MCP response limit too.
    west = await call("get_suburb_boundary", sal="60731", version=version)
    check(west["geometry"]["coordinates"] and not west["preview"], "Missing detail")
    page = await call(
        "list_suburb_properties",
        sal=sal,
        selected=CAMBRIDGE,
        locate=True,
        version=version,
    )
    check(
        page["selected"]["uuid"] == CAMBRIDGE and page["page"]["offset"] > 0,
        "Selected the wrong address or page",
    )
    pair = await call("compare_suburbs", codes=sal + ",51230", version=version)
    check(len(pair["results"]) == 2 and not pair["samePeriod"], "Missing comparison")
    sales = await call("get_property_comparables", key=CAMBRIDGE, version=version)
    value = await call("get_property_valuation", key=CAMBRIDGE, version=version)
    check(value["evidence"] == sales, "Valuation and comparable evidence differ")
    if not sales["results"]:
        check(not value["available"] and sales["reasons"], "Unsupported valuation")
    selection = await call(
        "query_sites",
        sal_code=sal,
        street_name="Cambridge Road",
        min_lot_m2=1200,
        max_lot_m2=1500,
        min_frontage_m=30,
        min_depth_m=35,
        max_grade=10,
        max_coverage_percent=20,
        min_remaining_m2=1000,
        min_combined_m2=3000,
        zone_code="GRZ1",
        planning_code="DDO8",
    )
    check(
        selection["totals"]["sites"] == 1
        and selection["results"][0]["screening"]["adjoining"][0]["combinedM2"] >= 3000,
        "Site selection differs from Explorer",
    )
    try:
        await call("get_suburb_profile", sal=sal, version="0" * 64)
    except ToolError as error:
        check("snapshot changed" in str(error), "No actionable release error")
    else:
        raise AssertionError("MCP accepted an unknown version")
    print("Verified seven live suburb tools, site filtering and stale-release refusal.")


if __name__ == "__main__":
    asyncio.run(run())
