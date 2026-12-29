"""Shared plumbing for the MCP tool servers: polite HTTP client (User-Agent, retries) and offline switch."""
from __future__ import annotations

import asyncio
import os
import random
from typing import Any

import httpx

OFFLINE = os.environ.get("WF_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")
UA = os.environ.get("WF_USER_AGENT", "Wayfinder/0.1 (+https://example.com; contact: you@example.com)")
_client: httpx.AsyncClient | None = None
_transport: httpx.AsyncBaseTransport | None = None  # tests inject a MockTransport


def set_transport(t: httpx.AsyncBaseTransport | None) -> None:
    global _client, _transport
    _transport, _client = t, None


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=8.0), headers={"User-Agent": UA},
                                    transport=_transport, follow_redirects=True)
    return _client


async def request_json(method: str, url: str, *, params: dict | None = None, data: dict | None = None,
                       headers: dict | None = None, retries: int = 3, timeout: float | None = None) -> Any:
    last = ""
    for attempt in range(retries):
        try:
            r = await client().request(method, url, params=params, data=data, headers=headers,
                                       **({"timeout": timeout} if timeout else {}))
        except httpx.TransportError as e:
            last = f"network error: {type(e).__name__}"
        else:
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"{url.split('?')[0]} -> {last}")
        await asyncio.sleep(min(8.0, 1.5 * 2**attempt + random.random()))
    raise RuntimeError(f"{url.split('?')[0]} failed after {retries} attempts ({last})")


def serve(mcp, default_port: int) -> None:
    """stdio by default; MCP_TRANSPORT=streamable-http runs it as a standalone service."""
    from ..mcp_compat import run_server

    # DNS-rebinding protection stays ON. Name the hostnames clients use to reach this service, e.g.
    # MCP_ALLOWED_HOSTS="mcp-geo:*,mcp-geo.wayfinder.svc.cluster.local:*"; otherwise only localhost is accepted.
    extra = [h.strip() for h in os.environ.get("MCP_ALLOWED_HOSTS", "").split(",") if h.strip()]
    run_server(mcp, os.environ.get("MCP_TRANSPORT", "stdio"), os.environ.get("MCP_HOST", "0.0.0.0"),
               int(os.environ.get("MCP_PORT", default_port)), extra)
