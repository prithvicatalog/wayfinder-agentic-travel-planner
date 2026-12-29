"""MCP tool servers against mocked upstream APIs (response shapes follow each provider's documented format)."""
import httpx
import pytest

from wayfinder.mcp_servers import _common, geo_weather, knowledge, places


@pytest.fixture()
def upstream(monkeypatch):
    routes = {}

    def handler(req: httpx.Request) -> httpx.Response:
        for prefix, fn in routes.items():
            if str(req.url).startswith(prefix):
                return fn(req)
        return httpx.Response(404, json={"error": "no route"})

    _common.set_transport(httpx.MockTransport(handler))
    for m in (geo_weather, knowledge, places):
        monkeypatch.setattr(m, "OFFLINE", False)
    monkeypatch.setattr(_common.asyncio, "sleep", lambda *_: _noop())
    yield routes
    _common.set_transport(None)


async def _noop(): return None


async def test_climate_normals_parses_open_meteo(upstream):
    seen = {}

    def h(req):
        seen.update(dict(req.url.params))
        return httpx.Response(200, json={"daily": {"time": ["2023-07-01", "2023-07-02"], "temperature_2m_mean": [24.0, 26.0],
                                                    "temperature_2m_max": [30, 31], "precipitation_sum": [0.0, 5.0], "sunshine_duration": [36000, 18000]}})
    upstream["https://archive-api.open-meteo.com/v1/archive"] = h
    out = await geo_weather.climate_normals(38.72, -9.14, 2023, 2023)
    assert out["months"][0]["month"] == 7 and out["months"][0]["temp_mean_c"] == 25.0 and out["months"][0]["rainy_days"] == 1.0
    assert seen["start_date"] == "2023-01-01" and "temperature_2m_mean" in seen["daily"] and "open-meteo" in out["source"].lower()


async def test_upstream_failure_becomes_a_clear_tool_error(upstream):
    upstream["https://archive-api.open-meteo.com/v1/archive"] = lambda r: httpx.Response(500)
    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        await geo_weather.climate_normals(1, 2)


async def test_non_retryable_status_fails_fast(upstream):
    calls = []
    upstream["https://restcountries.com"] = lambda r: (calls.append(1), httpx.Response(404))[1]
    with pytest.raises(RuntimeError, match="HTTP 404"):
        await knowledge.country_info("ZZ")
    assert len(calls) == 1


async def test_country_info_handles_object_and_list(upstream):
    body = {"name": {"common": "Portugal"}, "currencies": {"EUR": {"name": "Euro"}}, "languages": {"por": "Portuguese"},
            "capital": ["Lisbon"], "region": "Europe"}
    for payload in (body, [body]):
        upstream["https://restcountries.com"] = lambda r, p=payload: httpx.Response(200, json=p)
        out = await knowledge.country_info("pt")
        assert out["currency_code"] == "EUR" and out["capital"] == "Lisbon" and out["languages"] == ["Portuguese"]


async def test_travel_guide_url_and_missing_page(upstream):
    upstream["https://en.wikivoyage.org/w/api.php"] = lambda r: httpx.Response(200, json={"query": {"pages": [{"title": "Cape Town", "extract": "x" * 9000}]}})
    out = await knowledge.travel_guide("Cape Town", max_chars=1000)
    assert out["url"] == "https://en.wikivoyage.org/wiki/Cape_Town" and len(out["extract"]) == 1000
    upstream["https://en.wikivoyage.org/w/api.php"] = lambda r: httpx.Response(200, json={"query": {"pages": [{"title": "Nope", "missing": True}]}})
    with pytest.raises(RuntimeError, match="no Wikivoyage page"):
        await knowledge.travel_guide("Nope")


async def test_attractions_overpass_post_and_ranking(upstream, monkeypatch):
    monkeypatch.setattr(places, "WIKIPEDIA_API", "https://wiki.test/api")
    upstream["https://wiki.test"] = lambda r: httpx.Response(503)
    def h(req):
        from urllib.parse import unquote_plus
        assert req.method == "POST" and "around:6000" in unquote_plus(req.content.decode())
        return httpx.Response(200, json={"elements": [{"tags": {"name": "A", "tourism": "museum"}, "lat": 1, "lon": 1},
                                                      {"tags": {"name": "B", "wikidata": "Q2", "historic": "castle"}, "lat": 2, "lon": 2}]})
    upstream["https://overpass-api.de"] = h
    out = await places.attractions(38.7, -9.1, 6000, 5)
    assert [p["name"] for p in out["places"]] == ["B", "A"] and "OpenStreetMap" in out["source"]


async def test_fx_rate_and_identity(upstream):
    upstream["https://api.frankfurter.dev"] = lambda r: httpx.Response(200, json={"base": "USD", "date": "2026-10-26", "rates": {"EUR": 0.91}})
    assert (await places.fx_rate("usd", "eur"))["rate"] == 0.91
    assert (await places.fx_rate("USD", "USD"))["rate"] == 1.0


async def test_user_agent_is_sent(upstream):
    got = {}
    upstream["https://geocoding-api.open-meteo.com"] = lambda r: (got.update(ua=r.headers["user-agent"]), httpx.Response(200, json={"results": []}))[1]
    await geo_weather.geocode("x")
    assert got["ua"].startswith("Wayfinder")


async def test_overpass_falls_back_across_endpoints_when_one_returns_406(upstream, monkeypatch):
    monkeypatch.setattr(places, "OVERPASS_URLS", ["https://primary.test/api", "https://mirror.test/api"])
    monkeypatch.setattr(places, "WIKIPEDIA_API", "https://wiki.test/api")
    upstream["https://wiki.test"] = lambda r: httpx.Response(503)
    hits = []
    upstream["https://primary.test"] = lambda r: (hits.append("primary"), httpx.Response(406))[1]
    upstream["https://mirror.test"] = lambda r: (hits.append("mirror"), httpx.Response(200, json={"elements": [
        {"tags": {"name": "Castle", "historic": "castle", "wikidata": "Q1"}, "lat": 1, "lon": 2}]}))[1]
    out = await places.attractions(38.7, -9.1, 6000, 5)
    assert hits == ["primary", "mirror"] and out["places"][0]["name"] == "Castle"


async def test_overpass_all_endpoints_failing_gives_actionable_error(upstream, monkeypatch):
    monkeypatch.setattr(places, "OVERPASS_URLS", ["https://a.test/api", "https://b.test/api"])
    monkeypatch.setattr(places, "WIKIPEDIA_API", "https://wiki.test/api")
    upstream["https://wiki.test"] = lambda r: httpx.Response(503)
    upstream["https://a.test"] = lambda r: httpx.Response(406)
    upstream["https://b.test"] = lambda r: httpx.Response(406)
    with pytest.raises(RuntimeError, match="WF_USER_AGENT"):
        await places.attractions(1, 2)


async def test_overpass_gives_each_endpoint_one_bounded_attempt(upstream, monkeypatch):
    monkeypatch.setattr(places, "OVERPASS_URLS", ["https://a.test/api", "https://b.test/api", "https://c.test/api"])
    monkeypatch.setattr(places, "WIKIPEDIA_API", "https://wiki.test/api")
    upstream["https://wiki.test"] = lambda r: httpx.Response(503)
    calls = []

    def slow(req):
        calls.append(str(req.url))
        raise httpx.ReadTimeout("slow", request=req)

    for h in ("https://a.test", "https://b.test", "https://c.test"):
        upstream[h] = slow
    with pytest.raises(RuntimeError, match="No sights source"):
        await places.attractions(1, 2)
    assert len(calls) == 3        # one attempt per endpoint, not 3 retries x 3 endpoints (that took minutes before)


WIKI_PAGES = [
    {"title": "Belém Tower", "description": "fortified tower in Lisbon", "coordinates": [{"lat": 38.69, "lon": -9.21}], "pageviews": {"2026-10-01": 900, "2026-10-02": 700}},
    {"title": "Jerónimos Monastery", "description": "monastery in Lisbon", "coordinates": [{"lat": 38.70, "lon": -9.20}], "pageviews": {"2026-10-01": 1500}},
    {"title": "Banco de Portugal", "description": "central bank of Portugal", "coordinates": [{"lat": 38.7, "lon": -9.1}], "pageviews": {"2026-10-01": 9999}},
    {"title": "Lisbon Oriente station", "description": "railway station in Lisbon", "pageviews": {"2026-10-01": 5000}},
    {"title": "Praça do Comércio", "description": "square in Lisbon", "coordinates": [{"lat": 38.70, "lon": -9.13}], "pageviews": {"2026-10-01": 1200, "x": None}},
    {"title": "Estrela Basilica", "description": "basilica in Lisbon", "coordinates": [{"lat": 38.71, "lon": -9.16}], "pageviews": None},
    {"title": "Lisbon Zoo", "description": "zoo in Lisbon", "coordinates": [{"lat": 38.74, "lon": -9.17}], "pageviews": {"2026-10-01": 300}},
]


def test_rank_wiki_places_filters_non_sights_and_ranks_by_views():
    out = places.rank_wiki_places(WIKI_PAGES, 10)
    names = [p["name"] for p in out]
    assert names[:3] == ["Belém Tower", "Jerónimos Monastery", "Praça do Comércio"]
    assert "Banco de Portugal" not in names and "Lisbon Oriente station" not in names
    assert out[0]["url"] == "https://en.wikipedia.org/wiki/Belém_Tower" and out[0]["lat"] == 38.69
    assert places.rank_wiki_places([], 5) == [] and len(places.rank_wiki_places(WIKI_PAGES, 2)) == 2


async def test_attractions_prefers_wikipedia_and_never_calls_overpass(upstream, monkeypatch):
    monkeypatch.setattr(places, "WIKIPEDIA_API", "https://wiki.test/api")
    seen = {}

    def wiki(req):
        seen.update(dict(req.url.params))
        return httpx.Response(200, json={"query": {"pages": WIKI_PAGES}})

    upstream["https://wiki.test"] = wiki
    upstream["https://overpass"] = lambda r: pytest.fail("Overpass must not be called when Wikipedia succeeds")
    out = await places.attractions(38.72, -9.14, 6000, 10)
    assert out["source_url"] == "https://en.wikipedia.org" and out["places"][0]["name"] == "Belém Tower"
    assert seen["generator"] == "geosearch" and seen["ggscoord"] == "38.72|-9.14" and seen["ggsradius"] == "6000"
    assert "pageviews" in seen["prop"] and seen["pvipdays"] == "30"


async def test_attractions_falls_back_to_overpass_when_wikipedia_is_down(upstream, monkeypatch):
    monkeypatch.setattr(places, "WIKIPEDIA_API", "https://wiki.test/api")
    monkeypatch.setattr(places, "OVERPASS_URLS", ["https://op.test/api"])
    upstream["https://wiki.test"] = lambda r: httpx.Response(503)
    upstream["https://op.test"] = lambda r: httpx.Response(200, json={"elements": [{"tags": {"name": "Castle", "historic": "castle"}, "lat": 1, "lon": 2}]})
    out = await places.attractions(1.0, 2.0, 6000, 5)
    assert out["places"][0]["name"] == "Castle" and out["source_url"].startswith("https://www.openstreetmap.org")


async def test_attractions_error_names_both_sources(upstream, monkeypatch):
    monkeypatch.setattr(places, "WIKIPEDIA_API", "https://wiki.test/api")
    monkeypatch.setattr(places, "OVERPASS_URLS", ["https://op.test/api"])
    upstream["https://wiki.test"] = lambda r: httpx.Response(503)
    upstream["https://op.test"] = lambda r: httpx.Response(406)
    with pytest.raises(RuntimeError) as e:
        await places.attractions(1.0, 2.0)
    assert "Wikipedia:" in str(e.value) and "Overpass:" in str(e.value)


NOISY = [  # what the live Lisbon query actually returned in the first ten results
    {"pageid": 1, "title": "Military Academy (Portugal)", "length": 30000},
    {"pageid": 2, "title": "Euronext Lisbon", "description": "Stock exchange in Lisbon, Portugal", "length": 20000},
    {"pageid": 3, "title": "Supreme Administrative Court (Portugal)", "description": "One of the supreme courts of Portugal", "length": 9000},
    {"pageid": 4, "title": "Hot Club of Portugal", "description": "Historic Portuguese jazz club & jazz school", "length": 8000},
    {"pageid": 5, "title": "Santa Justa, Lisbon", "description": "Civil parish in Lisbon, Portugal", "length": 7000},
    {"pageid": 6, "title": "Autonomous University of Lisbon", "description": "Portuguese academic publisher", "length": 15000},
    {"pageid": 7, "title": "Estaus Palace", "length": 12000},
    {"pageid": 8, "title": "D. Maria II National Theatre", "description": "Dramatic theatre in Lisbon, Portugal", "length": 14000},
    {"pageid": 9, "title": "Rossio", "description": "Town square in Lisbon, Portugal", "length": 16000, "pageviews": {"2026-10-01": None}},
    {"pageid": 10, "title": "Hospital Real de Todos-os-Santos", "description": "Hospital in Lisbon, Portugal", "length": 11000},
    {"pageid": 11, "title": "Belém Tower", "description": "Fortified tower in Lisbon", "length": 40000},
    {"pageid": 12, "title": "Jerónimos Monastery", "description": "Monastery in Lisbon", "length": 45000},
    {"pageid": 13, "title": "Lisbon Cathedral", "description": "Church in Lisbon", "length": 25000},
    {"pageid": 14, "title": "São Jorge Castle", "description": "Castle in Lisbon", "length": 35000},
    {"pageid": 15, "title": "Carmo Convent", "description": "Ruined convent and museum in Lisbon", "length": 20000},
    {"pageid": 16, "title": "Praça do Comércio", "description": "Square in Lisbon", "length": 18000},
]


def test_noise_from_the_live_lisbon_query_is_removed_and_famous_sights_lead():
    names = [p["name"] for p in places.rank_wiki_places(NOISY, 10)]
    for noise in ("Euronext Lisbon", "Supreme Administrative Court (Portugal)", "Hot Club of Portugal", "Santa Justa, Lisbon",
                  "Autonomous University of Lisbon", "Military Academy (Portugal)", "Hospital Real de Todos-os-Santos"):
        assert noise not in names, noise
    assert names[:3] == ["Jerónimos Monastery", "Belém Tower", "São Jorge Castle"]
    assert {"Rossio", "Estaus Palace", "D. Maria II National Theatre", "Lisbon Cathedral"} <= set(names)


async def test_wikipedia_continuation_is_followed_and_merged(upstream, monkeypatch):
    monkeypatch.setattr(places, "WIKIPEDIA_API", "https://wiki.test/api")
    calls = []

    def wiki(req):
        p = dict(req.url.params)
        calls.append(p)
        if "cocontinue" not in p:
            return httpx.Response(200, json={"continue": {"cocontinue": "x", "continue": "||"}, "query": {"pages": [
                {"pageid": i, "title": f"Page {i}", "coordinates": [{"lat": 1, "lon": 2}]} for i in range(1, 7)]}})
        return httpx.Response(200, json={"query": {"pages": [
            {"pageid": i, "title": f"Page {i}", "description": "museum in Testville", "length": 1000 * i} for i in range(1, 7)]}})

    upstream["https://wiki.test"] = wiki
    out = await places.attractions(1.0, 2.0, 6000, 10)
    assert len(calls) == 2 and calls[1]["cocontinue"] == "x" and calls[0]["ggslimit"] == "200"
    assert [p["name"] for p in out["places"]][:2] == ["Page 6", "Page 5"] and out["places"][0]["kind"] == "museum in Testville"
