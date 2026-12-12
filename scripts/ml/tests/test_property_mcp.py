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
        assert len(standalone) == 8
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
        await rejected("get_property_layer", {"key": "1", "layer": "../file"})
        await rejected("compare_properties", {"metric": "grade", "limit": 101})
        await rejected("find_properties", {"q": "Cambridge", "lat": -37})
        await rejected("compare_properties", {"metric": "lot", "overlap": "any"})
        assert len(calls) == 2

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

    asyncio.run(exercise())
