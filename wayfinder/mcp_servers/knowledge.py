"""MCP server: travel guides (Wikivoyage) and country facts (REST Countries). Free, no API key."""
from __future__ import annotations

from urllib.parse import quote

from .. import fakes
from ..mcp_compat import new_server
from ..db import load_seed
from ._common import OFFLINE, request_json, serve

mcp = new_server("wf-knowledge")


@mcp.tool()
async def travel_guide(title: str, max_chars: int = 6000) -> dict:
    """Plain-text Wikivoyage guide for a destination (CC BY-SA; cite the returned url)."""
    max_chars = max(500, min(max_chars, 20000))
    if OFFLINE:
        tags = next((d["tags"] for d in load_seed() if d["wikivoyage_title"] == title), ["travel"])
        g = fakes.fx_guide(title, tags)
        return {**g, "extract": g["extract"][:max_chars]}
    d = await request_json("GET", "https://en.wikivoyage.org/w/api.php", params={
        "action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "format": "json",
        "formatversion": 2, "titles": title})
    pages = d.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing") or not pages[0].get("extract"):
        raise RuntimeError(f"no Wikivoyage page for {title!r}")
    p = pages[0]
    return {"title": p["title"], "url": "https://en.wikivoyage.org/wiki/" + quote(p["title"].replace(" ", "_")),
            "extract": p["extract"][:max_chars], "source": "Wikivoyage (CC BY-SA 4.0)"}


@mcp.tool()
async def country_info(iso2: str) -> dict:
    """Currency, languages, capital and region for a country (REST Countries)."""
    iso2 = iso2.strip().upper()[:2]
    if OFFLINE:
        return fakes.fx_country(iso2)
    d = await request_json("GET", f"https://restcountries.com/v3.1/alpha/{iso2}",
                           params={"fields": "name,currencies,languages,capital,region,timezones"})
    c = d[0] if isinstance(d, list) else d
    cur = next(iter((c.get("currencies") or {"": {}}).items()))
    return {"iso2": iso2, "name": c.get("name", {}).get("common", ""), "currency_code": cur[0],
            "currency_name": cur[1].get("name", ""), "languages": list((c.get("languages") or {}).values()),
            "capital": (c.get("capital") or [""])[0], "region": c.get("region", ""),
            "source": "REST Countries (restcountries.com)"}


if __name__ == "__main__":
    serve(mcp, 8102)
