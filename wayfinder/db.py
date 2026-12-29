"""Persistence. PgRepo targets Supabase Postgres (pgvector); MemoryRepo is for offline/dev/tests.
Both implement the same async interface."""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

MIGRATIONS = Path(__file__).resolve().parents[1] / "supabase" / "migrations"
MIGRATION = MIGRATIONS / "001_wayfinder.sql"   # kept for older imports
SEED = Path(__file__).with_name("data") / "destinations.json"


def load_seed() -> list[dict]:
    return json.loads(SEED.read_text(encoding="utf-8"))["destinations"]


def vec_text(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


CHUNK_FIELDS = ("section", "country", "iso2", "tags", "daily_usd", "content_hash", "embedding_model", "fetched_at",
                "license", "chunk_total", "metadata", "source_url")


def chunk_record(dest_id: str, row) -> dict:
    """Normalise a chunk row: (idx, text, emb, src) tuples (legacy) or dicts with metadata."""
    if isinstance(row, dict):
        r = dict(row)
    else:
        idx, text, emb, src = row
        r = {"idx": idx, "text": text, "embedding": emb, "source_url": src}
    r["dest_id"] = dest_id
    r.setdefault("tags", [])
    r.setdefault("metadata", {})
    return r


def _clean(r: dict | None) -> dict | None:
    if r is None:
        return None
    return {k: (str(v) if isinstance(v, uuid.UUID) else v.isoformat() if isinstance(v, datetime) else
               float(v) if k == "daily_usd" else v) for k, v in r.items()}


class MemoryRepo:
    kind = "memory"

    def __init__(self):
        self.dests: dict[str, dict] = {}
        self.chunks: dict[tuple[str, int], dict] = {}
        self.cache: dict[str, tuple[Any, float]] = {}
        self.trips: dict[str, dict] = {}
        self.plans: dict[str, list[dict]] = {}
        self._events: list[dict] = []

    async def open(self): ...
    async def close(self): ...
    async def ping(self) -> bool: return True

    async def upsert_destinations(self, ds):
        for d in ds:
            self.dests[d["id"]] = dict(d)

    async def list_destinations(self): return list(self.dests.values())
    async def chunk_count(self): return len(self.chunks)

    async def put_chunks(self, dest_id, rows):
        for row in rows:
            r = chunk_record(dest_id, row)
            r["emb"] = np.array(r.pop("embedding"), dtype=float)
            self.chunks[(dest_id, r["idx"])] = r

    @staticmethod
    def _cos(a, b) -> float:
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    async def search(self, qvec, k, exclude=()):
        q = np.array(qvec, dtype=float)
        best: dict[str, tuple[float, str]] = {}
        for (did, _), r in self.chunks.items():
            if did in exclude:
                continue
            s = self._cos(r["emb"], q)
            if did not in best or s > best[did][0]:
                best[did] = (s, r["text"])
        top = sorted(best.items(), key=lambda kv: -kv[1][0])[:k]
        return [{"dest_id": d, "score": s, "snippet": t} for d, (s, t) in top]

    async def search_chunks(self, qvec, k, exclude=(), max_daily=None, any_tags=None, sections=None):
        q = np.array(qvec, dtype=float)
        hits = []
        for (did, idx), r in self.chunks.items():
            if did in exclude or (max_daily is not None and r.get("daily_usd") is not None and r["daily_usd"] > max_daily):
                continue
            if any_tags and not set(any_tags) & set(r.get("tags") or []):
                continue
            if sections and r.get("section") not in sections:
                continue
            hits.append({"dest_id": did, "chunk_idx": idx, "score": self._cos(r["emb"], q), "text": r["text"],
                         **{f: r.get(f) for f in ("section", "source_url", "fetched_at", "license", "country", "tags", "daily_usd")}})
        return sorted(hits, key=lambda h: -h["score"])[:k]

    async def chunk_hashes(self, dest_id):
        return {i: (r.get("content_hash", ""), r.get("embedding_model", "")) for (d, i), r in self.chunks.items() if d == dest_id}

    async def delete_chunks_from(self, dest_id, idx):
        for key in [k for k in self.chunks if k[0] == dest_id and k[1] >= idx]:
            del self.chunks[key]

    async def cache_get(self, key):
        v = self.cache.get(key)
        return v[0] if v and v[1] > time.time() else None

    async def cache_set(self, key, value, ttl_s):
        self.cache[key] = (value, time.time() + ttl_s)

    async def create_trip(self, owner, title=""):
        tid = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()
        self.trips[tid] = {"id": tid, "owner": owner, "title": title, "status": "created", "profile": {},
                           "created_at": now, "updated_at": now}
        return tid

    async def get_trip(self, tid): return self.trips.get(tid)

    async def list_trips(self, owner):
        return sorted((t for t in self.trips.values() if t["owner"] == owner), key=lambda t: t["updated_at"], reverse=True)

    async def update_trip(self, tid, **f):
        self.trips[tid].update({k: v for k, v in f.items() if v is not None}, updated_at=datetime.utcnow().isoformat())

    async def save_plan(self, tid, dest_id, itinerary, sources, approved):
        lst = self.plans.setdefault(tid, [])
        lst.append({"trip_id": tid, "version": len(lst) + 1, "destination_id": dest_id, "itinerary": itinerary,
                    "sources": sources, "approved": approved, "created_at": datetime.utcnow().isoformat()})
        return len(lst)

    async def list_plans(self, tid): return list(self.plans.get(tid, []))

    async def log_event(self, tid, node, kind, duration_ms=None, tokens=None, payload=None):
        self._events.append({"trip_id": tid, "node": node, "kind": kind, "duration_ms": duration_ms,
                             "tokens": tokens, "payload": payload or {}, "ts": datetime.utcnow().isoformat()})

    async def events(self, tid): return [e for e in self._events if e["trip_id"] == tid]


class PgRepo:
    kind = "postgres"

    def __init__(self, url: str, max_size: int = 10):
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        # prepare_threshold=None: required behind Supabase's transaction pooler (PgBouncer-style).
        self.pool = AsyncConnectionPool(url, min_size=1, max_size=max_size, open=False, timeout=30, check=AsyncConnectionPool.check_connection, max_idle=120,
                                        kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row})

    async def open(self): await self.pool.open(wait=True, timeout=30)
    async def close(self): await self.pool.close()

    async def _q(self, sql, params=None, one=False, many=False):
        async with self.pool.connection() as c:
            cur = await c.execute(sql, params)
            if one:
                return _clean(await cur.fetchone())
            if many:
                return [_clean(r) for r in await cur.fetchall()]

    async def ping(self) -> bool:
        return bool(await self._q("select 1 as ok", one=True))

    async def upsert_destinations(self, ds):
        async with self.pool.connection() as c:
            for d in ds:
                await c.execute(
                    """insert into wf_destinations (id,name,country,iso2,lat,lon,tags,daily_usd,blurb,wikivoyage_title,source_url)
                       values (%(id)s,%(name)s,%(country)s,%(iso2)s,%(lat)s,%(lon)s,%(tags)s,%(daily_usd)s,%(blurb)s,%(wikivoyage_title)s,%(source_url)s)
                       on conflict (id) do update set name=excluded.name,country=excluded.country,iso2=excluded.iso2,lat=excluded.lat,
                       lon=excluded.lon,tags=excluded.tags,daily_usd=excluded.daily_usd,blurb=excluded.blurb,
                       wikivoyage_title=excluded.wikivoyage_title,source_url=excluded.source_url,updated_at=now()""", d)

    async def list_destinations(self): return await self._q("select * from wf_destinations order by name", many=True)
    async def chunk_count(self): return (await self._q("select count(*) as n from wf_chunks", one=True))["n"]

    async def put_chunks(self, dest_id, rows):
        from psycopg.types.json import Jsonb

        async with self.pool.connection() as c:
            for row in rows:
                r = chunk_record(dest_id, row)
                doc = {"dest_id": dest_id, "chunk_idx": r["idx"], "text": r["text"], "embedding": vec_text(r["embedding"]),
                       **{f: r.get(f) for f in CHUNK_FIELDS}}
                if doc.get("fetched_at") is not None and not isinstance(doc["fetched_at"], str):
                    doc["fetched_at"] = doc["fetched_at"].isoformat()
                await c.execute("select wf_put_chunk_v2(%s)", (Jsonb(doc),))

    async def search(self, qvec, k, exclude=()):
        return await self._q("select * from wf_match_destinations(%s,%s,%s)", (vec_text(qvec), k, list(exclude)), many=True)

    async def search_chunks(self, qvec, k, exclude=(), max_daily=None, any_tags=None, sections=None):
        return await self._q("select * from wf_search_chunks(%s, %s, %s::text[], %s::numeric, %s::text[], %s::text[])",
                             (vec_text(qvec), k, list(exclude), max_daily, list(any_tags) if any_tags else None,
                              list(sections) if sections else None), many=True)

    async def chunk_hashes(self, dest_id):
        rows = await self._q("select chunk_idx, content_hash, embedding_model from wf_chunks where dest_id=%s", (dest_id,), many=True)
        return {r["chunk_idx"]: (r["content_hash"], r["embedding_model"]) for r in rows}

    async def delete_chunks_from(self, dest_id, idx):
        await self._q("delete from wf_chunks where dest_id=%s and chunk_idx>=%s", (dest_id, idx))

    async def cache_get(self, key):
        r = await self._q("select value from wf_tool_cache where key=%s and expires_at>now()", (key,), one=True)
        return r["value"] if r else None

    async def cache_set(self, key, value, ttl_s):
        from psycopg.types.json import Jsonb

        await self._q("""insert into wf_tool_cache (key,value,expires_at) values (%s,%s, now()+make_interval(secs=>%s))
                         on conflict (key) do update set value=excluded.value, expires_at=excluded.expires_at""",
                      (key, Jsonb(value), ttl_s))

    async def create_trip(self, owner, title=""):
        r = await self._q("insert into wf_trips (owner,title) values (%s,%s) returning id", (owner, title), one=True)
        return r["id"]

    async def get_trip(self, tid): return await self._q("select * from wf_trips where id=%s", (tid,), one=True)

    async def list_trips(self, owner):
        return await self._q("select * from wf_trips where owner=%s order by updated_at desc limit 50", (owner,), many=True)

    async def update_trip(self, tid, status=None, profile=None, title=None):
        from psycopg.types.json import Jsonb

        await self._q("""update wf_trips set status=coalesce(%s,status), profile=coalesce(%s,profile),
                         title=coalesce(%s,title), updated_at=now() where id=%s""",
                      (status, Jsonb(profile) if profile is not None else None, title, tid))

    async def save_plan(self, tid, dest_id, itinerary, sources, approved):
        from psycopg.types.json import Jsonb

        r = await self._q("""insert into wf_plans (trip_id,version,destination_id,itinerary,sources,approved)
                             values (%s,(select coalesce(max(version),0)+1 from wf_plans where trip_id=%s),%s,%s,%s,%s)
                             returning version""", (tid, tid, dest_id, Jsonb(itinerary), Jsonb(sources), approved), one=True)
        return r["version"]

    async def list_plans(self, tid): return await self._q("select * from wf_plans where trip_id=%s order by version", (tid,), many=True)

    async def log_event(self, tid, node, kind, duration_ms=None, tokens=None, payload=None):
        from psycopg.types.json import Jsonb

        await self._q("insert into wf_events (trip_id,node,kind,duration_ms,tokens,payload) values (%s,%s,%s,%s,%s,%s)",
                      (tid, node, kind, duration_ms, tokens, Jsonb(payload or {})))

    async def events(self, tid): return await self._q("select * from wf_events where trip_id=%s order by id", (tid,), many=True)


def make_repo(settings):
    return MemoryRepo() if settings.memory_db else PgRepo(settings.database_url)


async def apply_migration(url: str) -> None:
    """Apply the schema (idempotent) using a one-off connection."""
    import psycopg

    async with await psycopg.AsyncConnection.connect(url, autocommit=True) as c:
        for f in sorted(MIGRATIONS.glob("*.sql")):          # 001_..., 002_...: applied in order, each idempotent
            await c.execute(f.read_text(encoding="utf-8"))
