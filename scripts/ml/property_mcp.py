"""Local, read-only property tools shared by addr-properties and addr-review.

Run from the repository root with the addr app already serving /api/v1.
The host selects the loopback port. Tools never accept URLs or credentials.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import re
from typing import Annotated, Any, Literal
from urllib.parse import urlencode

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ResourceNotFoundError, ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
MAX_BYTES = 2 * 1024 * 1024
KEY = r"^(?:[1-9][0-9]{0,14}|vicmap-addr-[1-9][0-9]{0,14}|[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12})$"
PropertyKey = Annotated[str, Field(pattern=KEY, description="Exact UUID from find_properties, district vicmap-addr-PFI or local numeric ID as text.")]
Layer = Literal["lot", "roofs", "trees", "ground", "street", "objects", "survey", "elevation", "planning"]
Metric = Literal["strip", "frontage", "width", "remaining", "green", "dark", "streetTrees", "paths", "crossings",
                 "grade", "relief", "elevation", "planningOverlap", "lot", "buildings", "built", "aerialRoof", "savedRoof", "crowns",
                 "canopy", "survey", "solar", "pool"]
Limit = Annotated[int, Field(ge=1, le=100, strict=True)]
Offset = Annotated[int, Field(ge=0, le=1_000_000, strict=True)]
Result = dict[str, Any]


def _target() -> tuple[str, int]:
    origin = os.environ.get("ADDR_PROPERTY_API_URL", "http://127.0.0.1:3008")
    match = re.fullmatch(r"http://(localhost|127\.0\.0\.1|\[::1\]):([1-9][0-9]{0,4})/?", origin)
    if not match or int(match[2]) > 65535:
        raise ToolError("Set ADDR_PROPERTY_API_URL to a loopback HTTP origin with an explicit port.")
    return ("::1" if match[1] == "[::1]" else "127.0.0.1", int(match[2]))


def _read(path: str, params: Result) -> Result:
    # Direct connection only. Never forward a client header, follow redirects or use an environment proxy.
    host, port = _target()
    query = urlencode({k: str(v).lower() if isinstance(v, bool) else v for k, v in params.items() if v is not None})
    conn = http.client.HTTPConnection(host, port, timeout=30)
    try:
        conn.request("GET", "/api/v1" + path + ("?" + query if query else ""),
                     headers={"Accept": "application/json, application/geo+json"})
        response = conn.getresponse()
        if response.status == 400:
            raise ToolError("Invalid property query. Check metric, paired coordinates, ranges and scenario settings.")
        if response.status == 404:
            raise ToolError("Address or locality unavailable. Choose an exact UUID from find_properties and check the register.")
        if response.status == 422:
            raise ToolError("Evidence unavailable for this layer or model. Check get_property for available data.")
        if response.status != 200 or response.headers.get_content_type() not in {"application/json", "application/geo+json"}:
            raise ToolError("The local addr API did not return a property response. Check its version and data.")
        body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise ToolError("Response exceeds the local read limit. Request fewer features.")
        payload = json.loads(body)
        if not isinstance(payload, dict):
            raise ToolError("Invalid property response. Check the local addr API.")
        return payload
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise ToolError("Cannot read the local addr API. Start the app and check ADDR_PROPERTY_API_URL.") from exc
    finally:
        conn.close()


async def _get(path: str, **params: Any) -> Result:
    return await asyncio.to_thread(_read, path, params)


def _property(key: str) -> str:
    if not re.fullmatch(KEY, key):
        raise ToolError("Choose an exact identifier from find_properties.")
    return "/properties/" + key


def register_property_tools(server: MCPServer) -> None:
    async def resource(path: str) -> str:
        try:
            return json.dumps(await _get(path), ensure_ascii=False, separators=(",", ":"))
        except ToolError as exc:
            raise ResourceError(str(exc)) from exc

    @server.resource("addr://property-api/catalog", name="property-catalog", mime_type="application/json",
                     description="Local property layers, comparison metrics, units and three example sites.")
    async def catalog_resource() -> str:
        return await resource("")

    @server.resource("addr://property-api/openapi.json", name="property-contract", mime_type="application/json",
                     description="OpenAPI 3.1 contract for the HTTP responses behind the property tools.")
    async def contract_resource() -> str:
        return await resource("/openapi.json")

    @server.resource("addr://properties/{key}", name="property-evidence", mime_type="application/json",
                     description="Read the current property summary and layer links using a UUID from find_properties.")
    async def property_resource(key: str) -> str:
        try:
            path = _property(key)
        except ToolError as exc:
            raise ResourceNotFoundError("Use a property UUID or ID from find_properties.") from exc
        return await resource(path)

    @server.tool(title="Browse property data and examples", annotations=READ)
    async def list_property_examples() -> Result:
        """List supported layers, metrics, units, flood, heat and wind examples and their local URLs."""
        return await _get("")

    @server.tool(title="Find properties by address", annotations=READ)
    async def find_properties(q: Annotated[str, Field(min_length=1, max_length=128)],
                              limit: Annotated[int, Field(ge=1, le=12, strict=True)] = 8,
                              lat: Annotated[float, Field(ge=-90, le=90)] | None = None,
                              lon: Annotated[float, Field(ge=-180, le=180)] | None = None) -> Result:
        """Search local and Vicmap district addresses. Rank near optional lat/lon. Resolve ambiguous results by UUID."""
        if (lat is None) != (lon is None) or not q.strip():
            raise ToolError("Supply an address and either both coordinates or neither.")
        return await _get("/search", q=q, limit=limit, lat=lat, lon=lon)

    @server.tool(title="Read property intelligence", annotations=READ)
    async def get_property(key: PropertyKey) -> Result:
        """Read lot, roof, canopy, street, terrain, planning evidence, provenance and layer links. Missing is unknown."""
        return await _get(_property(key))

    @server.tool(title="Read a property layer", annotations=READ)
    async def get_property_layer(key: PropertyKey, layer: Layer, limit: Limit = 25, offset: Offset = 0) -> Result:
        """Read WGS84 GeoJSON features for one layer. Follow page.nextOffset. Planning controls do not predict flooding."""
        return await _get(_property(key) + "/layers/" + layer, limit=limit, offset=offset)

    @server.tool(title="Read a property roof mesh", annotations=READ)
    async def get_property_model(key: PropertyKey) -> Result:
        """Read the selected closed 3D building mesh with east, north, up metre coordinates and base datum if known."""
        return await _get(_property(key) + "/model")

    @server.tool(title="Read a property elevation grid", annotations=READ)
    async def get_property_terrain(key: PropertyKey) -> Result:
        """Get interpolated ground in metres AHD, row-major from the north-west. Null cells are outside the lot."""
        return await _get(_property(key) + "/terrain")

    @server.tool(title="Compare properties", annotations=READ)
    async def compare_properties(metric: Metric, suburb: Annotated[str, Field(min_length=1, max_length=80)] = "MOOROOLBARK",
                                 minimum: float | None = None, maximum: float | None = None,
                                 order: Literal["asc", "desc"] = "desc", limit: Limit = 25, offset: Offset = 0,
                                 group: Literal["address", "site"] = "address",
                                 overlap: Literal["any", "none", "partial", "full"] | None = None) -> Result:
        """Rank values in a locality, ALL local records or MOOROOLBARK-VICMAP. Missing address counts are separate.
        Group by site to collapse shared lots for site metrics. Use overlap=any with planningOverlap for all positive clips.
        """
        if overlap is not None and metric != "planningOverlap":
            raise ToolError("Use overlap only with planningOverlap.")
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ToolError("minimum cannot exceed maximum.")
        return await _get("/compare", metric=metric, suburb=suburb, min=minimum, max=maximum,
                          order=order, limit=limit, offset=offset, group=group, overlap=overlap)

    @server.tool(title="Explore property scenarios", annotations=READ)
    async def explore_property_scenario(
        key: PropertyKey, scenario: Literal["flood", "heat", "wind"],
        rise: Annotated[float, Field(ge=0, le=5, description="Flood only. Metres above low ground.")] | None = None,
        season: Literal["summer", "winter"] | None = None,
        hour: Annotated[float, Field(ge=8, le=17, description="Heat only. Decimal Melbourne hour.")] | None = None,
        bearing: Annotated[float, Field(ge=0, le=359.99, description="Wind only. Degrees from north, upwind.")] | None = None,
        trees: Annotated[bool, Field(strict=True, description="Use modelled crowns for heat or wind.")] | None = None,
        series: Annotated[bool, Field(strict=True, description="Compare water levels, daylight hours or eight wind directions.")] = False,
        include_grid: Annotated[bool, Field(strict=True)] = False,
    ) -> Result:
        """Explore connected water, direct sunlight or upwind sightlines. Geometry only, never forecasts or safety advice.
        Use rise for flood, season and hour for heat, bearing for wind. Request the optional cell grid only for mapping.
        """
        options = {"rise": rise, "season": season, "hour": hour, "bearing": bearing, "trees": trees}
        allowed = {"flood": {"rise"}, "heat": {"season", "hour", "trees"}, "wind": {"bearing", "trees"}}
        if any(v is not None and k not in allowed[scenario] for k, v in options.items()):
            raise ToolError("Only pass settings for the requested scenario.")
        report = await _get(_property(key) + "/scenarios/" + scenario, series=series, **options)
        if not include_grid and report.get("result"):
            report["result"].pop("grid", None)
        return report


def property_server() -> MCPServer:
    server = MCPServer("addr-properties", title="addr properties", version="1.0.0", instructions=(
        "Read local property evidence. Use find_properties before choosing a UUID. "
        "Read addr://property-api/openapi.json for the HTTP response schemas. Preserve uncertainty, "
        "attribution and scenario assumptions. Do not report missing observations as zero or scenarios as forecasts."
    ))
    register_property_tools(server)
    return server


if __name__ == "__main__":
    property_server().run(transport="stdio")
