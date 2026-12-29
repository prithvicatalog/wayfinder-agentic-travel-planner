"""MCP client layer. MCPHub keeps one long-lived session per tool server (stdio subprocess or
streamable-HTTP service), each owned by its own background task so connections can be restarted
safely, and adds caching (Supabase), timeouts, retries and a per-server circuit breaker."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import sys
import time

from . import fakes
from .config import Settings
from .db import load_seed
from .mcp_compat import result_parts, streamable_http_client

log = logging.getLogger("wayfinder.tools")

SERVERS = {
    "geo": ("wayfinder.mcp_servers.geo_weather", "mcp_http_geo"),
    "knowledge": ("wayfinder.mcp_servers.knowledge", "mcp_http_knowledge"),
    "places": ("wayfinder.mcp_servers.places", "mcp_http_places"),
}
TOOL_SERVER = {"geocode": "geo", "climate_normals": "geo", "forecast": "geo", "travel_guide": "knowledge",
               "country_info": "knowledge", "attractions": "places", "fx_rate": "places"}
H = 3600
TTL = {"climate_normals": 30 * 24 * H, "country_info": 30 * 24 * H, "travel_guide": 30 * 24 * H, "geocode": 30 * 24 * H,
       "attractions": 7 * 24 * H, "fx_rate": 12 * H, "forecast": H}


# Slow public APIs get more time than the default (WF_TOOL_TIMEOUT_S); the larger value wins.
TOOL_TIMEOUT = {"attractions": 45.0, "climate_normals": 40.0, "travel_guide": 30.0}


class ToolError(RuntimeError):
    pass


def _parse(res) -> dict:
    if not hasattr(res, "content"):          # SDK 2.x can return other result types (e.g. input-required)
        raise ToolError(f"unsupported tool result type: {type(res).__name__}")
    is_error, sc, text = result_parts(res)
    if is_error:
        raise ToolError(text[:300] or "tool error")
    if isinstance(sc, dict):
        return sc.get("result", sc) if set(sc) == {"result"} else sc
    try:
        return json.loads(text)
    except ValueError as e:
        raise ToolError(f"unparseable tool output: {text[:120]}") from e


def _server_env(s: Settings) -> dict:
    """The MCP stdio client does NOT inherit arbitrary environment variables, so pass what the servers read."""
    env = {"PYTHONPATH": os.pathsep.join(p for p in sys.path if p), "WF_USER_AGENT": s.user_agent,
           "WF_OFFLINE": "1" if s.offline else ""}
    env.update({k: os.environ[k] for k in ("WF_OVERPASS_URL", "WF_FX_URL") if os.environ.get(k)})
    return env


class _Breaker:
    def __init__(self, threshold: int = 5, cooldown: float = 30.0):
        self.threshold, self.cooldown, self.fails, self.opened = threshold, cooldown, 0, 0.0

    def allow(self) -> bool:
        return self.fails < self.threshold or time.monotonic() - self.opened > self.cooldown

    def ok(self): self.fails = 0

    def fail(self):
        self.fails += 1
        if self.fails >= self.threshold:
            self.opened = time.monotonic()


class _Conn:
    """One MCP server connection, owned by a single background task (anyio scopes must exit in the task that entered them)."""

    def __init__(self, name: str, settings: Settings):
        self.name, self.s = name, settings
        self.session = None
        self.tools: set[str] = set()
        self.ready, self.restart, self.closing = asyncio.Event(), asyncio.Event(), False
        self.error = ""
        self.task: asyncio.Task | None = None

    def start(self):
        self.task = asyncio.create_task(self._run(), name=f"mcp-{self.name}")

    def _transport(self):
        module, url_attr = SERVERS[self.name]
        if self.s.mcp_mode == "http":
            return streamable_http_client(getattr(self.s, url_attr))
        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        return stdio_client(StdioServerParameters(command=sys.executable, args=["-m", module], env=_server_env(self.s)))

    async def _run(self):
        from mcp import ClientSession

        backoff = 1.0
        while not self.closing:
            try:
                async with self._transport() as streams:
                    async with ClientSession(streams[0], streams[1]) as session:
                        await session.initialize()
                        self.tools = {t.name for t in (await session.list_tools()).tools}
                        self.session, self.error, backoff = session, "", 1.0
                        self.ready.set()
                        await self.restart.wait()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                self.error = f"{type(e).__name__}: {e}"[:200]
                log.warning("MCP %s connection failed: %s", self.name, self.error)
            finally:
                self.session = None
                self.ready.clear()
                self.restart.clear()
            if not self.closing:
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 2)

    async def stop(self):
        self.closing = True
        self.restart.set()
        if self.task:
            try:
                await asyncio.wait_for(self.task, 8)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
                self.task.cancel()


class MCPHub:
    fixture = False

    def __init__(self, settings: Settings, repo=None):
        self.s, self.repo = settings, repo
        self.conns = {n: _Conn(n, settings) for n in SERVERS}
        self.breakers = {n: _Breaker() for n in SERVERS}
        self.calls = self.cache_hits = self.errors = 0

    async def start(self, timeout: float = 25.0):
        for c in self.conns.values():
            c.start()
        await asyncio.wait([asyncio.create_task(c.ready.wait()) for c in self.conns.values()], timeout=timeout)
        down = [n for n, c in self.conns.items() if not c.ready.is_set()]
        if down:
            log.warning("MCP servers not ready (app will start degraded): %s", down)

    async def stop(self):
        await asyncio.gather(*(c.stop() for c in self.conns.values()), return_exceptions=True)

    def health(self) -> dict:
        return {n: {"up": c.ready.is_set(), "tools": sorted(c.tools), "error": c.error, "breaker_open": not self.breakers[n].allow(),
                    "mode": self.s.mcp_mode} for n, c in self.conns.items()}

    async def call(self, tool: str, **args) -> dict:
        key = "mcp:" + hashlib.sha1(f"{tool}|{json.dumps(args, sort_keys=True)}".encode()).hexdigest()
        if self.repo is not None:
            try:
                hit = await self.repo.cache_get(key)
                if hit is not None:
                    self.cache_hits += 1
                    return hit
            except Exception as e:  # noqa: BLE001  cache must never break a call
                log.warning("cache read failed: %s", e)
        server = TOOL_SERVER[tool]
        conn, br = self.conns[server], self.breakers[server]
        if not br.allow():
            raise ToolError(f"{server} tools temporarily unavailable (circuit open)")
        last: Exception | None = None
        for attempt in range(2):
            if not conn.ready.is_set():
                try:
                    await asyncio.wait_for(conn.ready.wait(), 10)
                except asyncio.TimeoutError:
                    last = ToolError(f"{server} server not connected: {conn.error}")
                    break
            try:
                self.calls += 1
                limit = max(self.s.tool_timeout_s, TOOL_TIMEOUT.get(tool, 0.0))
                res = await asyncio.wait_for(conn.session.call_tool(tool, args), limit)
                out = _parse(res)
                br.ok()
                if self.repo is not None:
                    try:
                        await self.repo.cache_set(key, out, TTL.get(tool, H))
                    except Exception as e:  # noqa: BLE001
                        log.warning("cache write failed: %s", e)
                return out
            except ToolError as e:       # the tool itself failed (bad input / upstream API down): do not reconnect
                last = e
                break
            except asyncio.TimeoutError:  # slow upstream, healthy connection: fail fast, never restart
                last = ToolError(f"{tool} timed out after {limit:.0f}s (the upstream service is slow or unreachable)")
                break
            except Exception as e:  # noqa: BLE001  transport problem: restart the connection once
                last = e
                log.warning("MCP %s call %s failed (%s); restarting connection", server, tool, type(e).__name__)
                conn.restart.set()
                await asyncio.sleep(1.0)
        self.errors += 1
        br.fail()
        raise ToolError(str(last) or f"{tool} failed")


class FixtureHub:
    """In-process stand-in with the same interface (unit tests and instant offline demos)."""
    fixture = True

    def __init__(self, repo=None):
        self.repo, self.calls, self.cache_hits, self.errors = repo, 0, 0, 0
        self.fail: set[str] = set()   # tests make tools fail on demand

    async def start(self, timeout: float = 0): ...
    async def stop(self): ...
    def health(self): return {n: {"up": True, "tools": [t for t, s in TOOL_SERVER.items() if s == n], "error": "",
                                  "breaker_open": False, "mode": "fixture"} for n in SERVERS}

    async def call(self, tool: str, **a) -> dict:
        self.calls += 1
        if tool in self.fail:
            raise ToolError(f"{tool} unavailable (test)")
        if tool == "climate_normals":
            return fakes.fx_climate(a["lat"], a["lon"])
        if tool == "country_info":
            return fakes.fx_country(a["iso2"])
        if tool == "fx_rate":
            return fakes.fx_rate(a.get("base", "USD"), a.get("quote", "EUR"))
        if tool == "attractions":
            return fakes.fx_attractions(a["lat"], a["lon"], a.get("limit", 12))
        if tool == "travel_guide":
            tags = next((d["tags"] for d in load_seed() if d["wikivoyage_title"] == a["title"]), ["travel"])
            return fakes.fx_guide(a["title"], tags)
        raise ToolError(f"unknown tool {tool}")


def make_hub(settings: Settings, repo=None):
    return MCPHub(settings, repo)
