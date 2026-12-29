"""Real MCP protocol over stdio against the three real server processes (offline fixture data)."""
import asyncio

import pytest

from wayfinder.config import Settings
from wayfinder.db import MemoryRepo
from wayfinder.tools import MCPHub, ToolError


@pytest.fixture()
async def hub():
    h = MCPHub(Settings(offline=True, tool_timeout_s=15), MemoryRepo())
    await h.start(timeout=40)
    yield h
    await h.stop()


async def test_servers_connect_and_expose_all_tools(hub):
    health = hub.health()
    assert all(v["up"] for v in health.values())
    assert set().union(*(set(v["tools"]) for v in health.values())) == {
        "geocode", "climate_normals", "forecast", "travel_guide", "country_info", "attractions", "fx_rate"}


async def test_tools_return_structured_data_and_results_are_cached(hub):
    a = await hub.call("climate_normals", lat=38.72, lon=-9.14)
    assert len(a["months"]) == 12 and a["months"][0]["temp_mean_c"] is not None
    calls = hub.calls
    b = await hub.call("climate_normals", lat=38.72, lon=-9.14)
    assert b == a and hub.calls == calls and hub.cache_hits == 1                # served from the cache, no second MCP call
    assert (await hub.call("country_info", iso2="jp"))["currency_code"] == "JPY"
    assert (await hub.call("attractions", lat=1.0, lon=2.0, limit=3))["places"]


async def test_tool_errors_are_typed_and_trip_the_breaker(hub):
    for _ in range(5):
        with pytest.raises(ToolError):
            await hub.call("attractions", lon=1.0)                                # missing required arg -> tool error
    with pytest.raises(ToolError, match="circuit open"):
        await hub.call("attractions", lat=1.0, lon=2.0)
    assert hub.health()["places"]["breaker_open"] and not hub.health()["geo"]["breaker_open"]   # other servers unaffected


async def test_connection_restarts_after_it_drops(hub):
    conn = hub.conns["geo"]
    conn.restart.set()                                                          # drop the session + subprocess
    for _ in range(60):
        await asyncio.sleep(0.2)
        if conn.ready.is_set() and conn.session is not None:
            break
    out = await hub.call("climate_normals", lat=5.0, lon=6.0)
    assert out["months"] and conn.ready.is_set()
