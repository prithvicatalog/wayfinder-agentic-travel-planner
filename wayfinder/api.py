"""FastAPI service: REST + Server-Sent Events over the LangGraph workflow, serving the web UI."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
import time
from collections import defaultdict, deque
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings, load_settings
from .db import load_seed, make_repo
from .fakes import FakeLLM
from .graph import Deps, build_graph
from .llm import NvidiaLLM
from .runner import config_for, stream_events, view
from .tools import FixtureHub, make_hub

log = logging.getLogger("wayfinder.api")
WEB = Path(__file__).resolve().parents[1] / "web"
OWNER_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class JsonLogFormatter(logging.Formatter):
    def format(self, r):
        d = {"ts": self.formatTime(r, "%Y-%m-%dT%H:%M:%S"), "level": r.levelname, "logger": r.name, "msg": r.getMessage()}
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)
        return json.dumps(d)


def token_for(password: str, ts: int | None = None) -> str:
    ts = ts or int(time.time())
    return f"{ts}.{hmac.new(password.encode(), f'wf:{ts}'.encode(), hashlib.sha256).hexdigest()}"


def token_ok(password: str, token: str, max_age: int = 12 * 3600) -> bool:
    try:
        ts = int(token.split(".", 1)[0])
    except ValueError:
        return False
    return time.time() - ts < max_age and hmac.compare_digest(token, token_for(password, ts))


class RateLimiter:
    def __init__(self, limit: int, window: float = 60.0):
        self.limit, self.window, self.hits = limit, window, defaultdict(deque)

    def check(self, key: str) -> bool:
        now, q = time.monotonic(), self.hits[key]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(now)
        return True


class NewTrip(BaseModel):
    title: str = Field(default="", max_length=80)


class RunBody(BaseModel):
    query: str | None = Field(default=None, min_length=3, max_length=1500)
    resume: dict | None = None
    retry: bool = False


class Login(BaseModel):
    password: str


def create_app(settings: Settings | None = None, deps_override: Deps | None = None, checkpointer=None) -> FastAPI:
    s = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=s.log_level)
        for h in logging.getLogger().handlers:
            h.setFormatter(JsonLogFormatter())
        async with AsyncExitStack() as stack:
            if deps_override:
                deps = deps_override
            else:
                repo = make_repo(s)
                await repo.open()
                stack.push_async_callback(repo.close)
                llm = FakeLLM() if s.fake_llm else NvidiaLLM(s)
                stack.push_async_callback(llm.aclose)
                hub = FixtureHub(repo) if s.offline else make_hub(s, repo)
                await hub.start()
                stack.push_async_callback(hub.stop)
                deps = Deps(s, repo, llm, hub)
            if not await deps.repo.list_destinations():          # catalog is tiny and needs no embeddings
                await deps.repo.upsert_destinations(load_seed())
            if deps.repo.kind == "memory" and not await deps.repo.chunk_count():
                from .ingest import ingest                        # dev/demo: build the knowledge base at startup
                log.info("seeding in-memory knowledge base: %s", await ingest(deps))
            saver = checkpointer
            if saver is None:
                if s.memory_db:
                    from langgraph.checkpoint.memory import InMemorySaver

                    saver = InMemorySaver()
                else:
                    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
                    from psycopg.rows import dict_row
                    from psycopg_pool import AsyncConnectionPool

                    pool = AsyncConnectionPool(s.database_url, min_size=1, max_size=6, open=False, timeout=30, check=AsyncConnectionPool.check_connection, max_idle=120,
                                               kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row})
                    await pool.open(wait=True, timeout=30)
                    stack.push_async_callback(pool.close)
                    saver = AsyncPostgresSaver(pool)
                    await saver.setup()
            app.state.deps, app.state.graph = deps, build_graph(deps, saver)
            app.state.locks = defaultdict(asyncio.Lock)
            app.state.sem = asyncio.Semaphore(s.max_concurrent_runs)
            app.state.limiter = RateLimiter(30)
            app.state.metrics = defaultdict(int)
            log.info("wayfinder %s up (llm=%s db=%s tools=%s)", __version__, "fake" if s.fake_llm else "nvidia",
                     deps.repo.kind, "fixture" if getattr(deps.hub, "fixture", False) else s.mcp_mode)
            yield

    app = FastAPI(title="Wayfinder", version=__version__, lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json")
    if s.cors_origins:
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(CORSMiddleware, allow_origins=list(s.cors_origins), allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers.update({
            "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "strict-origin-when-cross-origin",
            "Content-Security-Policy": ("default-src 'self'; script-src 'self' https://unpkg.com; "
                                        "style-src 'self' 'unsafe-inline' https://unpkg.com; "
                                        "img-src 'self' data: https://*.tile.openstreetmap.org; connect-src 'self'")})
        return resp

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error on %s", request.url.path)
        return JSONResponse({"error": "internal error"}, status_code=500)

    # ----------------------------------------------------------------- auth + helpers
    async def auth(authorization: str | None = Header(default=None)):
        if s.app_password and not (authorization and authorization.startswith("Bearer ") and token_ok(s.app_password, authorization[7:])):
            raise HTTPException(401, "authentication required")

    def owner_of(x_wayfinder_user: str | None = Header(default=None)) -> str:
        return x_wayfinder_user if x_wayfinder_user and OWNER_RE.match(x_wayfinder_user) else "anonymous"

    async def get_trip(request: Request, tid: str, owner: str):
        try:
            trip = await request.app.state.deps.repo.get_trip(tid)
        except Exception:  # noqa: BLE001  malformed id
            trip = None
        if not trip or trip["owner"] != owner:
            raise HTTPException(404, "trip not found")
        return trip

    # ----------------------------------------------------------------- ops
    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    async def readyz(request: Request):
        d: Deps = request.app.state.deps
        checks = {"database": False, "tools": d.hub.health()}
        try:
            checks["database"] = await d.repo.ping()
        except Exception as e:  # noqa: BLE001
            checks["database_error"] = str(e)[:120]
        ok = checks["database"] and all(v["up"] for v in checks["tools"].values())
        return JSONResponse({"ready": ok, **checks, "llm": "fake" if d.llm.fake else s.llm_model},
                            status_code=200 if checks["database"] else 503)

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics(request: Request):
        m, hub = request.app.state.metrics, request.app.state.deps.hub
        lines = [f"wf_runs_started_total {m['runs_started']}", f"wf_runs_failed_total {m['runs_failed']}",
                 f"wf_runs_resumed_total {m['runs_resumed']}", f"wf_tool_calls_total {hub.calls}",
                 f"wf_tool_cache_hits_total {hub.cache_hits}", f"wf_tool_errors_total {hub.errors}"]
        return "\n".join(lines) + "\n"

    @app.get("/api/config")
    async def config(request: Request):
        d: Deps = request.app.state.deps
        return {"version": __version__, "auth_required": bool(s.app_password), "llm": "demo" if d.llm.fake else s.llm_model,
                "database": d.repo.kind, "tools": "fixture" if getattr(d.hub, "fixture", False) else "live",
                "limits": {"refinements": s.max_refinements, "revisions": s.max_revisions}}

    @app.post("/api/login")
    async def login(body: Login):
        if not s.app_password:
            return {"token": ""}
        if not hmac.compare_digest(body.password.encode(), s.app_password.encode()):
            raise HTTPException(401, "wrong password")
        return {"token": token_for(s.app_password)}

    # ----------------------------------------------------------------- data
    @app.get("/api/destinations", dependencies=[Depends(auth)])
    async def destinations(request: Request):
        ds = await request.app.state.deps.dests()
        return [{k: d[k] for k in ("id", "name", "country", "lat", "lon", "tags", "daily_usd")} for d in ds.values()]

    @app.get("/api/trips", dependencies=[Depends(auth)])
    async def list_trips(request: Request, owner: str = Depends(owner_of)):
        return jsonable_encoder(await request.app.state.deps.repo.list_trips(owner))

    @app.post("/api/trips", dependencies=[Depends(auth)])
    async def new_trip(body: NewTrip, request: Request, owner: str = Depends(owner_of)):
        repo = request.app.state.deps.repo
        return {"trip_id": await repo.create_trip(owner, body.title)}

    @app.get("/api/trips/{tid}", dependencies=[Depends(auth)])
    async def trip_state(tid: str, request: Request, owner: str = Depends(owner_of)):
        trip = await get_trip(request, tid, owner)
        repo, graph = request.app.state.deps.repo, request.app.state.graph
        return jsonable_encoder({"trip": trip, "state": await view(graph, config_for(tid)), "plans": await repo.list_plans(tid)})

    @app.get("/api/trips/{tid}/events", dependencies=[Depends(auth)])
    async def trip_events(tid: str, request: Request, owner: str = Depends(owner_of)):
        await get_trip(request, tid, owner)
        return jsonable_encoder(await request.app.state.deps.repo.events(tid))

    # ----------------------------------------------------------------- run (SSE)
    def sse(obj) -> str:
        return f"data: {json.dumps(jsonable_encoder(obj), ensure_ascii=False)}\n\n"

    @app.post("/api/trips/{tid}/run", dependencies=[Depends(auth)])
    async def run(tid: str, body: RunBody, request: Request, owner: str = Depends(owner_of)):
        await get_trip(request, tid, owner)
        st_app = request.app.state
        if not st_app.limiter.check(request.client.host if request.client else "x"):
            raise HTTPException(429, "too many requests; slow down")
        lock, graph, repo = st_app.locks[tid], st_app.graph, st_app.deps.repo
        if lock.locked():
            raise HTTPException(409, "this trip is already running")
        cfg = config_for(tid)
        st = await view(graph, cfg)
        if body.resume is not None:
            if not st["pending"]:
                raise HTTPException(409, "nothing is waiting for a decision")
            payload = Command(resume=body.resume)
            st_app.metrics["runs_resumed"] += 1
        elif body.retry:
            if not st["failed"]:
                raise HTTPException(409, "nothing to retry")
            payload = None
        elif body.query:
            if st["status"] is not None or st["next"]:
                raise HTTPException(409, "trip already started; send a decision or retry")
            payload = {"trip_id": tid, "user_query": body.query}
            await repo.update_trip(tid, title=body.query[:80], status="running")
            st_app.metrics["runs_started"] += 1
        else:
            raise HTTPException(422, "send a query, a resume decision, or retry")

        queue: asyncio.Queue = asyncio.Queue()

        async def producer():
            async with lock, st_app.sem:
                try:
                    last = None
                    async for ev in stream_events(graph, cfg, payload):
                        last = ev
                        await queue.put(ev)
                    if last and last.get("type") == "snapshot":
                        status = "awaiting_you" if last["pending"] else (last["status"] or "running")
                        await repo.update_trip(tid, status=status, profile=last.get("profile"))
                except Exception as e:  # noqa: BLE001  surfaced to the client; the checkpoint remains resumable
                    log.exception("run failed for trip %s", tid)
                    st_app.metrics["runs_failed"] += 1
                    await queue.put({"type": "error", "message": "The step failed. You can retry it.", "detail": str(e)[:200]})
                    try:
                        await queue.put({"type": "snapshot", **await view(graph, cfg)})
                    except Exception:  # noqa: BLE001
                        pass
                finally:
                    await queue.put(None)

        task = asyncio.create_task(producer())

        async def gen():
            try:
                while True:
                    try:
                        ev = await asyncio.wait_for(queue.get(), 15)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if ev is None:
                        return
                    yield sse(ev)
            finally:
                if not task.done():
                    task.cancel()   # client went away; the last checkpoint stays resumable

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    if WEB.exists():
        app.mount("/", StaticFiles(directory=str(WEB), html=True), name="web")
    return app


app = None  # `uvicorn wayfinder.api:factory --factory`


def factory() -> FastAPI:
    return create_app()
