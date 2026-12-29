"""Integration tests against a REAL Postgres + pgvector (Supabase-compatible). Skipped when none is reachable.
Set WF_TEST_DATABASE_URL (a throwaway database!) to enable; default points at a local test DB."""
import asyncio
import json
import os
import random

import httpx
import psycopg
import pytest

from tests.conftest import QUERY
from wayfinder.api import create_app
from wayfinder.config import Settings
from wayfinder.db import PgRepo, apply_migration, load_seed
from wayfinder.fakes import FakeLLM
from wayfinder.graph import Deps
from wayfinder.ingest import ingest
from wayfinder.tools import FixtureHub

URL = os.environ.get("WF_TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/wayfinder_test")


def _reachable() -> bool:
    try:
        psycopg.connect(URL, connect_timeout=2).close()
        return True
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _reachable(), reason="no test Postgres reachable")
TABLES = ["wf_events", "wf_plans", "wf_trips", "wf_tool_cache", "wf_chunks", "wf_destinations"]


@pytest.fixture()
async def repo():
    await apply_migration(URL)
    async with await psycopg.AsyncConnection.connect(URL, autocommit=True) as c:
        for t in TABLES:
            await c.execute(f"truncate {t} cascade")
    r = PgRepo(URL)
    await r.open()
    yield r
    await r.close()


async def test_migration_is_idempotent_and_all_tables_have_rls(repo):
    await apply_migration(URL)
    async with await psycopg.AsyncConnection.connect(URL, autocommit=True) as c:
        rows = await (await c.execute("select relname, relrowsecurity from pg_class where relname = any(%s)", (TABLES,))).fetchall()
    assert len(rows) == len(TABLES) and all(r[1] for r in rows)


async def test_vector_search_excludes_and_ranks(repo):
    ds = load_seed()[:6]
    await repo.upsert_destinations(ds)
    rnd = random.Random(3)
    vecs = {d["id"]: [rnd.random() for _ in range(1024)] for d in ds}
    for d in ds:
        await repo.put_chunks(d["id"], [(0, f"about {d['name']}", vecs[d["id"]], ""), (1, "other", [x * 0.4 + 0.2 for x in vecs[d["id"]]], "")])
    top = await repo.search(vecs[ds[2]["id"]], 3)
    assert top[0]["dest_id"] == ds[2]["id"] and top[0]["score"] > 0.99 and len(top) == 3 and len({t["dest_id"] for t in top}) == 3
    assert ds[2]["id"] not in [t["dest_id"] for t in await repo.search(vecs[ds[2]["id"]], 3, exclude=[ds[2]["id"]])]
    assert await repo.chunk_count() == 12
    await repo.put_chunks(ds[0]["id"], [(0, "changed", vecs[ds[0]["id"]], "")])      # upsert, not duplicate
    assert await repo.chunk_count() == 12


async def test_sql_functions_do_not_depend_on_client_search_path(repo):
    await repo.upsert_destinations(load_seed()[:1])
    async with await psycopg.AsyncConnection.connect(URL, autocommit=True, options="-c search_path=public") as c:
        v = "[" + ",".join(["0.1"] * 1024) + "]"
        await c.execute("select wf_put_chunk(%s,0,'t',%s,'')", (load_seed()[0]["id"], v))
        r = await (await c.execute("select dest_id from wf_match_destinations(%s,1)", (v,))).fetchall()
    assert r[0][0] == load_seed()[0]["id"]


async def test_cache_ttl_and_trip_plan_event_lifecycle(repo):
    await repo.cache_set("k", {"a": [1, 2]}, 1)
    assert await repo.cache_get("k") == {"a": [1, 2]}
    await asyncio.sleep(1.3)
    assert await repo.cache_get("k") is None
    tid = await repo.create_trip("owner-1", "Lisbon")
    await repo.update_trip(tid, status="completed", profile={"month": 5})
    assert [await repo.save_plan(tid, "lisbon", {"d": 1}, ["u"], False), await repo.save_plan(tid, "lisbon", {"d": 2}, [], True)] == [1, 2]
    await repo.log_event(tid, "rank", "node", 12, 30, {"x": 1})
    t = await repo.get_trip(tid)
    assert t["status"] == "completed" and t["profile"] == {"month": 5} and len(await repo.events(tid)) == 1
    assert [x["id"] for x in await repo.list_trips("owner-1")] == [tid] and await repo.list_trips("nobody") == []


async def test_pending_human_decision_survives_a_full_restart(repo):
    """Run until the shortlist interrupt, tear everything down, boot a brand-new app, and resume."""
    settings = Settings(database_url=URL)                                   # live Postgres + LangGraph PostgresSaver

    def boot():
        d = Deps(settings, PgRepo(URL), FakeLLM(), FixtureHub())
        return create_app(settings, deps_override=d), d

    app1, d1 = boot()
    await d1.repo.open()
    await ingest(d1, limit=25)
    hdr = {"X-Wayfinder-User": "durable-user-1"}
    async with app1.router.lifespan_context(app1):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app1), base_url="http://t") as c:
            tid = (await c.post("/api/trips", json={}, headers=hdr)).json()["trip_id"]
            r = await c.post(f"/api/trips/{tid}/run", json={"query": QUERY}, headers=hdr)
            snap = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")][-1]
            assert snap["pending"]["type"] == "review_shortlist"
    await d1.repo.close()

    app2, d2 = boot()                                                       # new pools, new graph, new saver
    await d2.repo.open()
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://t") as c:
            st = (await c.get(f"/api/trips/{tid}", headers=hdr)).json()
            assert st["state"]["pending"]["type"] == "review_shortlist"      # the question is still waiting for the human
            pick = st["state"]["pending"]["ranked"][0]["id"]
            for decision, expect in (({"action": "approve", "destination_id": pick}, "review_itinerary"), ({"action": "approve"}, None)):
                r = await c.post(f"/api/trips/{tid}/run", json={"resume": decision}, headers=hdr)
                last = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")][-1]
                assert (last["pending"] or {}).get("type") == expect
            assert last["status"] == "completed"
    plans = await d2.repo.list_plans(tid)
    assert len(plans) == 1 and plans[0]["approved"]
    await d2.repo.close()


async def test_metadata_roundtrip_and_filters_run_inside_sql(repo):
    from wayfinder.db import load_seed

    ds = load_seed()[:6]
    await repo.upsert_destinations(ds)
    rnd = random.Random(5)
    vec = {d["id"]: [rnd.random() for _ in range(1024)] for d in ds}
    for d in ds:
        await repo.put_chunks(d["id"], [
            {"idx": 0, "text": f"{d['name']} eat", "embedding": vec[d["id"]], "section": "Eat", "country": d["country"], "iso2": d["iso2"],
             "tags": d["tags"], "daily_usd": d["daily_usd"], "content_hash": "h", "embedding_model": "m", "license": "CC BY-SA 4.0",
             "source_url": d["source_url"], "fetched_at": "2026-11-01T10:00:00+00:00", "chunk_total": 2, "metadata": {"a": 1}},
            {"idx": 1, "text": f"{d['name']} see", "embedding": [x * .5 + .1 for x in vec[d["id"]]], "section": "See", "country": d["country"],
             "tags": d["tags"], "daily_usd": d["daily_usd"], "source_url": d["source_url"]}])
    q = vec[ds[2]["id"]]
    top = (await repo.search_chunks(q, 3))[0]
    assert top["dest_id"] == ds[2]["id"] and top["section"] == "Eat" and top["license"] == "CC BY-SA 4.0" and top["country"] == ds[2]["country"]
    assert str(top["fetched_at"]).startswith("2026-11-01") and top["score"] > 0.99
    cheap = await repo.search_chunks(q, 100, max_daily=100)
    assert cheap and all(float(h["daily_usd"]) <= 100 for h in cheap)
    assert {h["section"] for h in await repo.search_chunks(q, 100, sections=["See"])} == {"See"}
    assert all("beach" in h["tags"] for h in await repo.search_chunks(q, 100, any_tags=["beach"]))
    assert ds[2]["id"] not in {h["dest_id"] for h in await repo.search_chunks(q, 100, exclude=[ds[2]["id"]])}
    # the filter is applied BEFORE the limit: asking for 2 cheap rows still returns 2 even though pricier rows rank higher
    assert len(await repo.search_chunks(q, 2, max_daily=100)) == 2
    assert await repo.chunk_hashes(ds[0]["id"]) == {0: ("h", "m"), 1: ("", "")}
    await repo.delete_chunks_from(ds[0]["id"], 1)
    assert list(await repo.chunk_hashes(ds[0]["id"])) == [0]


async def test_incremental_ingest_and_new_retrieval_path_on_postgres(repo):
    from tests.test_retrieval import HeadedHub
    from wayfinder import retrieval as R
    from wayfinder.ingest import ingest
    from wayfinder.schemas import QueryPlan

    d = Deps(Settings(database_url=URL), repo, FakeLLM(), HeadedHub())
    first = await ingest(d, limit=5)
    assert first["embedded"] == first["chunks"] and first["skipped"] == 0
    assert await repo.chunk_count() == first["chunks"]
    second = await ingest(d, limit=5)
    assert second["embedded"] == 0 and second["skipped"] == first["chunks"]
    d.hub.guide = "Short.\n\n== See ==\nOne paragraph.\n"
    shrunk = await ingest(d, limit=5)
    assert shrunk["removed"] > 0 and await repo.chunk_count() < first["chunks"]
    cands, raw_top, labels = await R.search_fused(repo, d.llm, d.settings, QueryPlan(queries=["paragraph"], hypothetical_guide="one paragraph"),
                                                  set(), None)
    assert cands and labels == ["original", "hyde"] and raw_top > 0 and cands[0]["license"] == "CC BY-SA 4.0" and cands[0]["section"] == "See"
