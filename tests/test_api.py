import json

import httpx
import pytest

from tests.conftest import QUERY, FlakyLLM
from wayfinder.api import RateLimiter, create_app
from wayfinder.config import Settings
from wayfinder.db import MemoryRepo
from wayfinder.graph import Deps
from wayfinder.tools import FixtureHub

H = {"X-Wayfinder-User": "demo-user-0001"}


def events(resp):
    return [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]


@pytest.fixture()
async def client():
    app = create_app(Settings(offline=True))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            c.app_ = app
            yield c


async def new_trip(c, headers=H):
    return (await c.post("/api/trips", json={}, headers=headers)).json()["trip_id"]


async def test_streaming_journey_and_persistence(client):
    tid = await new_trip(client)
    r = await client.post(f"/api/trips/{tid}/run", json={"query": QUERY}, headers=H)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    evs = events(r)
    assert {"node_start", "node_end", "progress", "snapshot"} <= {e["type"] for e in evs}
    snap = evs[-1]
    assert snap["pending"]["type"] == "review_shortlist"
    r = await client.post(f"/api/trips/{tid}/run", headers=H, json={"resume": {"action": "approve", "destination_id": snap["pending"]["ranked"][0]["id"]}})
    assert events(r)[-1]["pending"]["type"] == "review_itinerary"
    r = await client.post(f"/api/trips/{tid}/run", headers=H, json={"resume": {"action": "approve"}})
    assert events(r)[-1]["status"] == "completed"
    st = (await client.get(f"/api/trips/{tid}", headers=H)).json()
    assert st["trip"]["status"] == "completed" and len(st["plans"]) == 1 and st["state"]["itinerary"]
    ev = (await client.get(f"/api/trips/{tid}/events", headers=H)).json()
    assert any(e["kind"] == "decision" for e in ev)
    assert (await client.get("/api/trips", headers=H)).json()[0]["id"] == tid


async def test_other_users_cannot_see_or_run_a_trip(client):
    tid = await new_trip(client)
    other = {"X-Wayfinder-User": "someone-else-1234"}
    assert (await client.get(f"/api/trips/{tid}", headers=other)).status_code == 404
    assert (await client.post(f"/api/trips/{tid}/run", json={"query": QUERY}, headers=other)).status_code == 404
    assert (await client.get("/api/trips", headers=other)).json() == []
    assert (await client.get("/api/trips/not-a-uuid", headers=H)).status_code == 404


async def test_state_machine_guards(client):
    tid = await new_trip(client)
    assert (await client.post(f"/api/trips/{tid}/run", json={}, headers=H)).status_code == 422
    assert (await client.post(f"/api/trips/{tid}/run", json={"resume": {"action": "approve"}}, headers=H)).status_code == 409   # nothing pending
    assert (await client.post(f"/api/trips/{tid}/run", json={"retry": True}, headers=H)).status_code == 409                       # nothing failed
    await client.post(f"/api/trips/{tid}/run", json={"query": QUERY}, headers=H)
    assert (await client.post(f"/api/trips/{tid}/run", json={"query": QUERY}, headers=H)).status_code == 409                      # already started
    assert (await client.post(f"/api/trips/{tid}/run", json={"query": "x"}, headers=H)).status_code == 422                        # too short


async def test_rate_limit(client):
    client.app_.state.limiter = RateLimiter(2)
    tid = await new_trip(client)
    codes = [(await client.post(f"/api/trips/{tid}/run", json={"retry": True}, headers=H)).status_code for _ in range(4)]
    assert codes[:2] == [409, 409] and codes[2:] == [429, 429]


async def test_ops_endpoints_and_security_headers(client):
    assert (await client.get("/healthz")).json()["status"] == "ok"
    r = (await client.get("/readyz")).json()
    assert r["ready"] and r["database"] and all(v["up"] for v in r["tools"].values())
    m = (await client.get("/metrics")).text
    assert "wf_runs_started_total" in m and "wf_tool_calls_total" in m
    resp = await client.get("/api/config")
    assert resp.json()["llm"] == "demo" and resp.headers["x-content-type-options"] == "nosniff"
    assert "frame-ancestors" in resp.headers["content-security-policy"] or resp.headers["x-frame-options"] == "DENY"
    assert len((await client.get("/api/destinations")).json()) == 46
    assert (await client.get("/")).status_code == 200                                    # SPA is served


async def test_password_protection_login_flow():
    app = create_app(Settings(offline=True, app_password="s3cret"))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            assert (await c.get("/api/trips")).status_code == 401
            assert (await c.get("/api/trips", headers={"Authorization": "Bearer forged.token"})).status_code == 401
            assert (await c.post("/api/login", json={"password": "nope"})).status_code == 401
            tok = (await c.post("/api/login", json={"password": "s3cret"})).json()["token"]
            assert (await c.get("/api/trips", headers={"Authorization": f"Bearer {tok}"})).status_code == 200
            assert (await c.get("/healthz")).status_code == 200                           # probes stay open
            assert (await c.get("/api/config")).json()["auth_required"] is True


async def test_failed_step_returns_error_event_then_retry_succeeds():
    d = Deps(Settings(offline=True), MemoryRepo(), FlakyLLM("TASK:understand", fails=1), FixtureHub())
    app = create_app(Settings(offline=True), deps_override=d)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            tid = await new_trip(c)
            evs = events(await c.post(f"/api/trips/{tid}/run", json={"query": QUERY}, headers=H))
            assert any(e["type"] == "error" for e in evs) and evs[-1]["failed"] is True
            assert "simulated" not in json.dumps([e for e in evs if e["type"] == "error"][0]["message"])   # no internals leak in the message
            evs = events(await c.post(f"/api/trips/{tid}/run", json={"retry": True}, headers=H))
            assert evs[-1]["pending"]["type"] == "review_shortlist"
            assert "wf_runs_failed_total 1" in (await c.get("/metrics")).text


async def test_invalid_owner_header_is_partitioned_to_anonymous(client):
    tid = (await client.post("/api/trips", json={}, headers={"X-Wayfinder-User": "<script>"})).json()["trip_id"]
    assert (await client.get(f"/api/trips/{tid}", headers={"X-Wayfinder-User": "<script>"})).status_code == 200
    assert (await client.get(f"/api/trips/{tid}", headers=H)).status_code == 404
