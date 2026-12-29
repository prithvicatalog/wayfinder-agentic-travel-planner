"""One place that knows the differences between MCP SDK 1.x and 2.x (supported: mcp>=1.12).

2.x renamed FastMCP to MCPServer, moved HTTP settings from server attributes to run() arguments, renamed
`streamablehttp_client` to `streamable_http_client`, and renamed result attributes to snake_case."""
from __future__ import annotations

from typing import Any

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _Server

    SDK_MAJOR = 2
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

    SDK_MAJOR = 1


def new_server(name: str):
    return _Server(name)


def run_server(server, transport: str, host: str = "0.0.0.0", port: int = 8000, allowed_hosts: list[str] | None = None) -> None:
    """stdio, or streamable-http with DNS-rebinding protection ON and an explicit host allow-list."""
    if transport == "stdio":
        server.run(transport="stdio")
        return
    from mcp.server.transport_security import TransportSecuritySettings

    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True, allowed_hosts=["localhost:*", "127.0.0.1:*", *(allowed_hosts or [])],
        allowed_origins=["http://localhost:*", "http://127.0.0.1:*"])
    if SDK_MAJOR >= 2:
        server.run(transport, host=host, port=port, transport_security=security)
    else:
        server.settings.host, server.settings.port, server.settings.transport_security = host, port, security
        server.run(transport=transport)


def streamable_http_client(url: str):
    """Async context manager yielding streams; callers use streams[0] (read) and streams[1] (write)."""
    try:
        from mcp.client.streamable_http import streamable_http_client as factory
    except ImportError:
        from mcp.client.streamable_http import streamablehttp_client as factory
    return factory(url)


def result_parts(res: Any) -> tuple[bool, Any, str]:
    """(is_error, structured_content, joined_text) for a CallToolResult from either SDK major version."""
    def pick(*names):
        for n in names:
            if hasattr(res, n):
                return getattr(res, n)
        return None

    text = " ".join(getattr(c, "text", "") for c in (pick("content") or []))
    return bool(pick("is_error", "isError")), pick("structured_content", "structuredContent"), text
