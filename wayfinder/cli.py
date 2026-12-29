"""wayfinder doctor | db-init | ingest | serve | demo"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time

from .config import load_settings
from .db import apply_migration, make_repo
from .fakes import FakeLLM
from .graph import Deps
from .llm import NvidiaLLM
from .tools import FixtureHub, make_hub

def run_async(coro):
    """asyncio.run with a loop psycopg can use on every OS (needs Python 3.12+ for loop_factory)."""
    return asyncio.run(coro, loop_factory=asyncio.SelectorEventLoop if sys.platform == "win32" else None)


RLS_TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations")


async def make_deps(s):
    repo = make_repo(s)
    await repo.open()
    llm = FakeLLM() if s.fake_llm else NvidiaLLM(s)
    hub = FixtureHub(repo) if s.offline else make_hub(s, repo)
    await hub.start()
    return Deps(s, repo, llm, hub)


async def close_deps(d: Deps):
    await d.hub.stop()
    await d.llm.aclose()
    await d.repo.close()


def _row(name, ok, detail=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    return ok


async def cmd_doctor(a, s) -> int:
    ok = True
    print(f"mode: llm={'FAKE' if s.fake_llm else s.llm_model} | db={'memory' if s.memory_db else 'postgres'} | "
          f"tools={'fixture' if s.offline else s.mcp_mode}")
    if "example.com" in s.user_agent or "YOU" in s.user_agent:
        print("  [WARN] WF_USER_AGENT still has a placeholder contact: Overpass/Wikimedia may reject requests (HTTP 406/403)")
    deps = await make_deps(s)
    try:
        print("database")
        try:
            ok &= _row("connect", await deps.repo.ping())
        except Exception as e:  # noqa: BLE001
            ok &= _row("connect", False, f"{e} (use the Supabase *session pooler* URL)")
        else:
            if not s.memory_db:
                try:
                    ok &= _row("schema + pgvector", await deps.repo.chunk_count() >= 0)
                except Exception as e:  # noqa: BLE001
                    ok &= _row("schema + pgvector", False, f"{str(e).splitlines()[0]}  -> run: python -m wayfinder.cli db-init")
        print("models")
        if s.fake_llm:
            _row("NVIDIA_API_KEY not set", True, "using offline fake LLM")
        else:
            for label, m in (("chat", s.llm_model), ("fast chat", s.fast)):
                try:
                    t = time.monotonic()
                    r = await deps.llm.chat([{"role": "user", "content": "Reply with the single word: ok"}], model=m, max_tokens=40)
                    ok &= _row(f"{label} {m}", bool(r.strip()), f"{r.strip()[:20]!r} in {time.monotonic() - t:.1f}s"
                               + ("" if r.strip() else " (EMPTY: reasoning model? pick a non-reasoning instruct model)"))
                except Exception as e:  # noqa: BLE001
                    ok &= _row(f"{label} {m}", False, str(e)[:160])
            try:
                dim = len((await deps.llm.embed(["dimension probe"], "query"))[0])
                ok &= _row(f"embeddings {s.embed_model}", dim == 1024, f"dimension {dim}" + ("" if dim == 1024 else " (schema is vector(1024): set WF_EMBED_DIMENSIONS=1024, or 0 if the model rejects that parameter)"))
            except Exception as e:  # noqa: BLE001
                ok &= _row(f"embeddings {s.embed_model}", False, str(e)[:160])
        try:
            if await deps.repo.chunk_count():
                from .retrieval import calibrate

                cal = await calibrate(deps.repo, deps.llm, s)
                print("retrieval calibration (best cosine of the top chunk)")
                for kind in ("in_domain", "off_topic"):
                    for q, sc in cal[kind]:
                        print(f"  [INFO] {kind:<9} {sc:.3f}  {q}")
                print("  [INFO] " + (f"separable: try WF_OOD_SCORE={cal['suggested_ood_score']}" if cal["separable"]
                                     else "scores overlap: do not enable WF_OOD_SCORE with this embedding model"))
        except Exception as e:  # noqa: BLE001
            print(f"  [WARN] calibration skipped: {str(e)[:100]}")
        print("tools (live calls)")
        probes = [("geocode", {"query": "Lisbon", "count": 1}), ("climate_normals", {"lat": 38.72, "lon": -9.14, "start_year": 2023, "end_year": 2023}),
                  ("country_info", {"iso2": "PT"}), ("fx_rate", {"base": "USD", "quote": "EUR"}),
                  ("travel_guide", {"title": "Lisbon", "max_chars": 800}), ("attractions", {"lat": 38.72, "lon": -9.14, "limit": 3})]
        for tool, args in probes:
            try:
                t = time.monotonic()
                out = await deps.hub.call(tool, **args) if tool != "geocode" or not isinstance(deps.hub, FixtureHub) else {"results": []}
                ok &= _row(tool, True, f"{time.monotonic() - t:.1f}s, keys={sorted(out)[:4]}")
            except Exception as e:  # noqa: BLE001
                ok &= _row(tool, False, str(e)[:160])
    finally:
        await close_deps(deps)
    print("\nall checks passed" if ok else "\nsome checks failed")
    return 0 if ok else 1


async def cmd_db_init(a, s) -> int:
    if s.memory_db:
        print("DATABASE_URL is not set")
        return 1
    import psycopg

    await apply_migration(s.database_url)
    print("schema applied")
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    except ImportError:
        print('missing package: run  pip install "langgraph-checkpoint-postgres>=3.0,<4"  then repeat db-init')
        return 1
    async with AsyncPostgresSaver.from_conn_string(s.database_url) as saver:
        await saver.setup()
    async with await psycopg.AsyncConnection.connect(s.database_url, autocommit=True) as c:
        for t in RLS_TABLES:  # LangGraph's tables land in public: lock them from PostgREST/anon
            await c.execute(f'alter table if exists public."{t}" enable row level security')
    print("schema applied; LangGraph checkpoint tables created and locked with RLS")
    return 0


async def cmd_ingest(a, s) -> int:
    from .ingest import ingest

    deps = await make_deps(s)
    try:
        print(await ingest(deps, a.limit, print, force=a.force))
    finally:
        await close_deps(deps)
    return 0


async def cmd_eval(a, s) -> int:
    from .evalrag import load_golden, run_eval

    deps = await make_deps(s)
    try:
        if not await deps.repo.chunk_count():
            print("knowledge base is empty: run `python -m wayfinder.cli ingest` first")
            return 1
        res = await run_eval(deps, load_golden(a.golden), k=a.k)
    finally:
        await close_deps(deps)
    cols = [c for c in next(iter(res.values())) if c != "queries"]
    print(f"{'mode':<10}" + "".join(f"{c:>10}" for c in cols) + f"  ({next(iter(res.values()))['queries']} queries)")
    for mode, m in res.items():
        print(f"{mode:<10}" + "".join(f"{m[c]:>10.3f}" for c in cols))
    if a.json:
        import json as _json
        open(a.json, "w").write(_json.dumps(res, indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="wayfinder")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    sub.add_parser("db-init")
    i = sub.add_parser("ingest")
    i.add_argument("--limit", type=int)
    i.add_argument("--force", action="store_true", help="re-embed everything, ignoring stored content hashes")
    sv = sub.add_parser("serve")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ev = sub.add_parser("eval", help="ablation: baseline vs query expansion vs HyDE on a golden query set")
    ev.add_argument("--golden", help="JSON file (default: the bundled starter set)")
    ev.add_argument("--k", type=int, default=5)
    ev.add_argument("--json", help="also write the metrics to this file")
    sub.add_parser("demo")
    a = p.parse_args(argv)
    if a.cmd == "demo":
        os.environ["WF_OFFLINE"] = "1"
        a.cmd, a.host, a.port = "serve", "127.0.0.1", int(os.environ.get("PORT", 8000))
    s = load_settings()
    logging.basicConfig(level=s.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if a.cmd == "serve":
        import uvicorn

        server = uvicorn.Server(uvicorn.Config("wayfinder.api:factory", factory=True, host=a.host, port=a.port, log_level="info"))
        run_async(server.serve())      # not uvicorn.run(): it would pick ProactorEventLoop on Windows
        return 0
    return run_async({"doctor": cmd_doctor, "db-init": cmd_db_init, "ingest": cmd_ingest, "eval": cmd_eval}[a.cmd](a, s))


if __name__ == "__main__":
    sys.exit(main())
