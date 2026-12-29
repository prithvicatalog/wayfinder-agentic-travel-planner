"""MCP server: attractions (Wikipedia nearby articles, OpenStreetMap/Overpass as fallback) and exchange rates. Free, no key."""
from __future__ import annotations

import os

from .. import fakes
from ..mcp_compat import new_server
from ._common import OFFLINE, request_json, serve

mcp = new_server("wf-places")
# Comma-separated list in WF_OVERPASS_URL overrides the defaults. The public main instance answers 406 to
# requests with a placeholder/generic User-Agent, so every endpoint is tried in turn.
OVERPASS_URLS = [u.strip() for u in os.environ.get("WF_OVERPASS_URL", "").split(",") if u.strip()] or [
    "https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter"]
WIKIPEDIA_API = os.environ.get("WF_WIKIPEDIA_API", "https://en.wikipedia.org/w/api.php")
SIGHT = ("museum", "castle", "palace", "cathedral", "church", "basilica", "monastery", "abbey", "monument", "memorial",
         "tower", "fort", "fortress", "square", "plaza", "bridge", "garden", "park", "market", "viewpoint", "temple",
         "shrine", "mosque", "synagogue", "gallery", "theatre", "theater", "opera", "ruins", "archaeological", "lighthouse",
         "aqueduct", "gate", "wall", "zoo", "aquarium", "beach", "waterfall", "cave", "lake", "mountain", "hill", "island",
         "landmark", "heritage", "monolith", "pagoda", "stupa", "mausoleum", "arch", "citadel", "bazaar", "souk")
NOT_SIGHT = ("station", "school", "university", "college", "hospital", "company", "bank", "hotel", "airport", "railway",
             "metro", "prison", "headquarters", "ministry", "embassy", "shopping centre", "shopping center", "newspaper",
             "football club", "politician", "footballer", "court", "parish", "exchange", "publisher", "academic", "club",
             "agency", "association", "commission", "municipality", "faculty", "institute", "society", "federation",
             "television", "radio", "political party", "district of", "neighbourhood")
NOT_SIGHT_TITLE = ("university", "academy", "institute", "faculty", "ministry", "school", "parish", "municipality",
                   "supreme court", "tribunal", "commission", "bank of", "stock exchange")
FRANKFURTER = os.environ.get("WF_FX_URL", "https://api.frankfurter.dev/v1/latest")


def rank_places(elements: list[dict], limit: int) -> list[dict]:
    seen, out = set(), []
    for e in elements:
        t = e.get("tags", {})
        name = t.get("name:en") or t.get("name")
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        c = e.get("center") or {}
        lat, lon = e.get("lat", c.get("lat")), e.get("lon", c.get("lon"))
        weight = 2 * ("wikidata" in t or "wikipedia" in t) + ("website" in t) + ("heritage" in t)
        out.append((weight, {"name": name, "kind": t.get("tourism") or t.get("historic") or "attraction",
                             "lat": lat, "lon": lon}))
    out.sort(key=lambda x: -x[0])
    return [p for _, p in out[:limit]]


def rank_wiki_places(pages: list[dict], limit: int) -> list[dict]:
    """Nearby Wikipedia articles -> sights. Wikidata short descriptions ('museum in Lisbon') filter out schools, banks
    and companies; article length plus recent page views rank the better-known ones."""
    matched, other = [], []
    for pg in pages:
        title = pg.get("title")
        if not title:
            continue
        desc = (pg.get("description") or "").lower()
        if any(w in desc for w in NOT_SIGHT) or any(w in title.lower() for w in NOT_SIGHT_TITLE):
            continue
        views = sum(v for v in (pg.get("pageviews") or {}).values() if isinstance(v, (int, float)))
        views += pg.get("length") or 0            # page views are patchy (often missing); article length is a steady proxy
        c = (pg.get("coordinates") or [{}])[0]
        item = {"name": title, "kind": pg.get("description") or "landmark", "lat": c.get("lat"), "lon": c.get("lon"),
                "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")}
        is_sight = any(w in desc for w in SIGHT) or any(w in title.lower() for w in SIGHT)
        (matched if is_sight else other).append((views, item))
    for group in (matched, other):
        group.sort(key=lambda x: -x[0])
    out = [i for _, i in matched]
    if len(out) < min(6, limit):                      # too few obvious sights: top up with the most-viewed other articles
        out += [i for _, i in other][: min(6, limit) - len(out)]
    return out[:limit]


@mcp.tool()
async def attractions(lat: float, lon: float, radius_m: int = 6000, limit: int = 25) -> dict:
    """Notable sights near a point from Wikipedia (OpenStreetMap as a fallback)."""
    limit = max(1, min(limit, 50))
    radius_m = max(500, min(radius_m, 20000))
    if OFFLINE:
        return fakes.fx_attractions(lat, lon, limit)
    wiki_note = ""
    try:
        base = {"action": "query", "format": "json", "formatversion": 2, "generator": "geosearch",
                "ggscoord": f"{lat}|{lon}", "ggsradius": min(radius_m, 10000), "ggslimit": 200, "ggsnamespace": 0,
                "prop": "coordinates|description|info|pageviews", "colimit": "max", "pvipdays": 30}
        merged: dict = {}
        cont: dict = {}
        for _ in range(3):                         # follow API continuation so later pages keep their descriptions
            w = await request_json("GET", WIKIPEDIA_API, params={**base, **cont}, retries=2, timeout=12.0)
            for pg in w.get("query", {}).get("pages", []):
                merged.setdefault(pg.get("pageid") or pg.get("title"), {}).update({k: v for k, v in pg.items() if v is not None})
            if "continue" not in w:
                break
            cont = w["continue"]
        found = rank_wiki_places(list(merged.values()), limit)
        if len(found) >= min(5, limit):
            return {"places": found, "source": "Wikipedia (CC BY-SA 4.0)", "source_url": "https://en.wikipedia.org"}
        wiki_note = f"Wikipedia returned only {len(found)} sights"
    except RuntimeError as e:
        wiki_note = str(e)[:110]
    q = (f'[out:json][timeout:12];(nwr["tourism"~"^(attraction|museum|viewpoint|gallery|zoo|theme_park)$"]'
         f'(around:{radius_m},{lat},{lon});nwr["historic"~"^(castle|monument|memorial|ruins|archaeological_site|fort|palace)$"]'
         f'(around:{radius_m},{lat},{lon}););out center tags {limit * 6};')
    errors: list[str] = []
    for url in OVERPASS_URLS:
        try:
            d = await request_json("POST", url, data={"data": q}, headers={"Accept": "*/*"}, retries=1, timeout=12.0)
            break
        except RuntimeError as e:
            errors.append(str(e)[:110])
    else:
        raise RuntimeError("No sights source available. Wikipedia: " + wiki_note + ". Overpass: " + "; ".join(errors) +
                           ". Check WF_USER_AGENT and your network, or point WF_OVERPASS_URL at a working mirror.")
    return {"places": rank_places(d.get("elements", []), limit), "source": "OpenStreetMap contributors (ODbL)",
            "source_url": "https://www.openstreetmap.org/copyright"}


@mcp.tool()
async def fx_rate(base: str = "USD", quote: str = "EUR") -> dict:
    """Latest reference exchange rate (European Central Bank via Frankfurter)."""
    base, quote = base.upper()[:3], quote.upper()[:3]
    if base == quote:
        return {"base": base, "quote": quote, "rate": 1.0, "date": "", "source": "identity"}
    if OFFLINE:
        return fakes.fx_rate(base, quote)
    d = await request_json("GET", FRANKFURTER, params={"base": base, "symbols": quote})
    if quote not in d.get("rates", {}):
        raise RuntimeError(f"no rate for {base}/{quote}")
    return {"base": base, "quote": quote, "rate": d["rates"][quote], "date": d.get("date", ""),
            "source": "European Central Bank via Frankfurter"}


if __name__ == "__main__":
    serve(mcp, 8103)
