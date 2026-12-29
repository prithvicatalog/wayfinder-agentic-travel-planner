# Wayfinder

An AI **destination finder**. You describe a trip in plain language; Wayfinder researches real destinations
(climate for your month, cost fit, interests), ranks them with a **transparent score**, explains each pick with
cited sources, and lets you **steer every step** (re-weight, exclude, refine, revise) before anything is saved.

Built on **LangGraph** (workflow + human-in-the-loop), **MCP** (tool layer), **NVIDIA NIM** (LLM + embeddings),
**Supabase Postgres + pgvector** (knowledge base, checkpoints, plans, audit trail) and free no-key data sources.
Served by **FastAPI** (REST + Server-Sent Events) with a dependency-free **web UI**.

> See [`docs/COMPARISON.md`](docs/COMPARISON.md) for how this differs from the reference repo that inspired it.

## Tested and not tested (read this first)

**Tested here (offline fakes + real local infrastructure):** 116 automated tests (one of them a 27-check browser simulation):
unit tests for scoring/guardrails/parsers; the full LangGraph journey (clarify, shortlist, reweight, exclude,
refine, itinerary, revise, back, approve) with loop limits, invalid decisions, degraded tools, model outages,
failed-step resume and parallel trips; the real MCP protocol (on both SDK 1.30 and 2.3.0) against the three real server processes (stdio,
reconnect, circuit breaker; HTTP transport and host allow-list checked manually); the API (SSE streaming,
auth, ownership isolation, rate limit, 409/422 guards); **a real Postgres 16 + pgvector** (migration, vector
search, RLS, SQL independent of client `search_path`, and a pending human decision surviving a full app restart);
and the real SPA driven in jsdom against a live server, including XSS checks.

**Not tested:** live NVIDIA calls; a live Supabase project (only a local Postgres 16 with pgvector 0.6); the live
upstream APIs (Open-Meteo, Wikivoyage, Overpass, REST Countries, Frankfurter: parsers are tested against mocked
responses written from each provider's documented format, so real responses may differ slightly); real browsers
(layout, CSS and the Leaflet map were never rendered); the Docker images and compose stack were never built or
run. **Run `python -m wayfinder.cli doctor` first: it makes one live call to each model and tool and tells you
exactly what fails.**

## Quick start (no keys needed)

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m wayfinder.cli demo                              # http://127.0.0.1:8000
```
Demo mode uses a fake LLM, fixture tool data and an in-memory database: it shows the full flow but the
destinations, climate and itineraries are synthetic. It is for trying the UX and for tests.

## Real setup

1. **Supabase:** create a project. Dashboard > *Connect* > **Session pooler** connection string (IPv4-friendly;
   the *direct* string is IPv6-only on the free tier and fails on many networks). Put it in `DATABASE_URL`.
2. **NVIDIA:** create a key at build.nvidia.com, set `NVIDIA_API_KEY`. The `/v1/models` list includes models your key
   cannot actually call, so rely on `doctor`, which sends a real request. Prefer a **non-reasoning instruct model**
   for `WF_LLM_MODEL` (reasoning models can spend short token limits thinking and return empty text).
3. `cp .env.example .env` and fill it in (plain `KEY=value` lines).
4. `python -m wayfinder.cli db-init` creates the schema, the LangGraph checkpoint tables, and enables Row Level
   Security on **every** table (LangGraph's tables land in `public`, so this matters).
5. `python -m wayfinder.cli doctor` (database, both models and embedding dimension (must be 1024), and all 6 tools).
6. `python -m wayfinder.cli ingest` builds the knowledge base: Wikivoyage guide for each of 46 destinations,
   chunked and embedded (about 100 chunks, a handful of embedding calls).
7. `python -m wayfinder.cli serve`.

### Docker
```bash
docker compose up --build                                  # db + 3 MCP services + app on :8000
docker compose run --rm app python -m wayfinder.cli ingest
```
(`env_file` with `required: false` needs Docker Compose 2.24+.) The same image runs on any container host
(Render, Fly.io, Railway, Cloud Run, a Hugging Face Docker Space): set the env vars, expose `PORT`, and use
`/healthz` (liveness) and `/readyz` (database + tool servers) as probes. Run **one worker per container**.

## Windows notes
Requires **Python 3.12+**. psycopg's async mode cannot use Windows' default event loop, so Wayfinder switches to the
selector loop itself (package import, CLI and `serve`). If you run it some other way, for example
`uvicorn wayfinder.api:factory --factory`, import `wayfinder` first or use the CLI, because newer uvicorn versions
force the incompatible loop. Use a virtual environment: other packages in a global Python (for example an older `mcp`
next to `fastmcp`) can break imports.

## How it works

```
 guardrail ─► understand ─► [clarify*] ─► retrieve ─► enrich_one ×N (parallel, via MCP) ─► rank ─► explain
                                                                                              │
        ┌──── reweight / exclude (no new research) ◄─────────────────────────────────── review_shortlist*
        │     refine ► understand ► retrieve                                                  │ approve
        └────────────────────────────────────────────────────────────────────────────────────┘
                                   draft ─► review_itinerary* ─► finalize (saved + audited)
                                              │ revise ► revise ► review_itinerary     (* = human decision)
```
- **LLM for language, code for decisions.** The model extracts your profile, writes explanations and drafts
  itineraries. *Ranking is deterministic* (`scoring.py`): climate fit for your month, budget fit, interest match,
  with missing data scored neutral and reported as a gap. Reweighting therefore re-ranks instantly with **zero new
  tool calls** (asserted in the tests).
- **Three human checkpoints**, each a validated schema (`schemas.py`), each bounded (`WF_MAX_REFINEMENTS`,
  `WF_MAX_REVISIONS`, `WF_MAX_CLARIFICATIONS`), each written to an audit trail (`wf_events`).
- **Durable.** State lives in Postgres (LangGraph `AsyncPostgresSaver`); close the tab, restart the server, come back
  next week and the question is still waiting (tested). A failed step can be retried from its checkpoint.
- **Grounded.** Explanations may only use numbers in the supplied facts; itinerary place names must come from
  OpenStreetMap results (others are removed and counted); cited sources must be URLs a tool actually returned;
  fetched web text is clipped and defanged before entering a prompt.

### Data sources (all free, no key)
Open-Meteo (climate normals from 2015-2024 daily data; free tier is for non-commercial use), Wikivoyage (CC BY-SA:
attribution is shown as source chips), OpenStreetMap via Overpass (ODbL), REST Countries, Frankfurter (ECB rates).
Map tiles come from the public OSM tile server: fine for a demo, switch provider for real traffic.
**Costs** in `destinations.json` are editorial mid-range estimates per person per day (excluding flights);
replace them with data you trust. There is no flight or hotel pricing (no reliable free API exists).

## Retrieval quality and trust

Query expansion and HyDE (hypothetical-document embeddings) feed several search vectors that are fused by rank; node
post-processing applies metadata filters, a similarity floor, section boosts, optional reranking and a per-country
diversity cap; out-of-domain checks flag places outside the catalog and unsupported requests; every chunk is stored with
metadata (section, country, tags, price, source, licence, fetch time, content hash, embedding model); and every
shortlist explanation carries numbered citations that are **verified** against the evidence (unverifiable text is
replaced by a cited template). The UI shows the citations, an evidence panel, a "How I searched" explainer and a
verification badge. Details, the evaluation command and an honest GraphRAG / Self-RAG assessment are in
[`docs/RAG_QUALITY.md`](docs/RAG_QUALITY.md).

```bash
python -m wayfinder.cli db-init            # applies migrations 001 and 002 (chunk metadata)
python -m wayfinder.cli ingest             # section-aware chunks + metadata; unchanged chunks are skipped; --force re-embeds
python -m wayfinder.cli eval               # does each retrieval feature help on your data? (baseline | expansion | HyDE | both)
python -m wayfinder.cli doctor             # also prints similarity calibration for WF_MIN_SCORE / WF_OOD_SCORE
```

## System design

| Concern | Decision |
|---|---|
| Tool layer | 3 MCP servers (geo/weather, knowledge, places). stdio for dev, streamable-HTTP for production; DNS-rebinding protection stays on with an explicit `MCP_ALLOWED_HOSTS` |
| Tool resilience | one background task owns each MCP connection (so it can restart safely), per-call timeout, one reconnect, per-server circuit breaker, results cached in Postgres with per-tool TTLs (climate 30 days, FX 12 h) |
| Parallelism | LangGraph `Send` fan-out researches all candidates concurrently; one failing tool degrades that destination, not the run |
| LLM calls | single client with rate limiter, retry with `Retry-After`, token accounting per node; `structured()` = parse, validate with Pydantic, one repair attempt, then typed failure |
| Failure modes | explanation outage falls back to deterministic templates; attraction outage still yields an itinerary; failed node is resumable via `retry` |
| Concurrency | async everywhere; per-trip lock, global run semaphore, per-IP rate limit, SSE keep-alives for proxies |
| Persistence | psycopg pool, `prepare_threshold=None` (safe behind Supabase's pooler), SQL functions cast vectors server-side so clients never depend on `search_path` |
| Security | RLS on every table, server-side connection only, optional password gate (HMAC tokens, 12 h), owner partitioning, CSP and security headers, no `innerHTML` anywhere in the UI (XSS-tested) |
| Observability | JSON logs, `/metrics` (Prometheus text), per-node duration and token events per trip |

Single-instance caveats: the per-trip lock and rate limiter are process-local. Several containers are safe for
data (state is in Postgres) but two instances could run the same trip simultaneously; add sticky routing or a
Postgres advisory lock before scaling horizontally. Owner partitioning (`X-Wayfinder-User`) is **not
authentication**: for real users, add Supabase Auth and verify its JWT.

## Layout
```
wayfinder/graph.py        LangGraph workflow         wayfinder/tools.py     MCP client hub
wayfinder/scoring.py      deterministic ranking      wayfinder/mcp_servers/ 3 MCP tool servers
wayfinder/guardrails.py   layered safety checks      wayfinder/db.py        Postgres + in-memory repos
wayfinder/llm.py          NVIDIA client              wayfinder/api.py       FastAPI + SSE + auth
wayfinder/ingest.py       knowledge base builder     web/                   single-page UI
supabase/migrations/      schema, vector search, RLS tests/                 116 tests (incl. 27 browser checks)
```

## Tests
```bash
pip install -r requirements-dev.txt
python -m pytest -q                                  # Postgres tests need WF_TEST_DATABASE_URL (a throwaway DB); they skip otherwise
npm install --prefix tests/ui                        # enables the browser-simulation test
```

## Known limitations
- 46 curated destinations (cities and regions), not the whole world; add rows to `wayfinder/data/destinations.json`.
- No flights or live hotel prices; costs are indicative.
- Not a multi-agent debate system: it is a deterministic workflow whose nodes call an LLM or MCP tools.
- Climate uses 2015-2024 averages, not forecasts; seasonality is monthly.
- English only; one currency view (USD plus the ECB rate to the local currency).
