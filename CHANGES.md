# Update: MCP 2.x support + retrieval quality and trust

This archive contains **only the files that changed**. Extract it over your project folder (your `.env` is untouched).

## Apply

```powershell
python -m pip install -r requirements.txt            # requirements now allow mcp 1.x AND 2.x
python -m wayfinder.cli db-init                       # applies the new migration 002 (chunk metadata)
python -m wayfinder.cli ingest                        # re-embeds once, now with metadata; later runs skip unchanged chunks
python -m wayfinder.cli doctor                        # now also prints similarity calibration
python -m wayfinder.cli eval                          # measure baseline vs expansion vs HyDE on your data
```
Hard-refresh the browser (Ctrl+Shift+R) once so the new UI script loads.

## 1. MCP SDK 2.x compatibility (works on 1.12+ and 2.x)
| File | Change |
|---|---|
| `wayfinder/mcp_compat.py` (new) | the only place that knows 1.x vs 2.x differences: `MCPServer`/`FastMCP`, HTTP run arguments, client factory name, result attribute names |
| `wayfinder/mcp_servers/*.py` | use `new_server()` and `serve()` from the compat layer (no direct `FastMCP` import) |
| `wayfinder/tools.py` | uses the compat client factory and result accessor; rejects unexpected 2.x result types cleanly |
| `requirements.txt` | `mcp>=1.12` (no upper pin) |

Verified on **mcp 1.30.0 and 2.3.0**: stdio servers, reconnect, circuit breaker, streamable-HTTP transport, and the
host allow-list (service names accepted, unknown hosts rejected with 421).

## 2. Retrieval quality and trust (details: `docs/RAG_QUALITY.md`)
| Area | Files |
|---|---|
| Query expansion, HyDE, rank fusion, post-processing, out-of-domain checks, evidence + citation verification | `wayfinder/retrieval.py` (new), `wayfinder/graph.py`, `wayfinder/prompts.py`, `wayfinder/schemas.py`, `wayfinder/config.py` |
| Metadata stored with embeddings, SQL-side filters, incremental ingest, section-aware chunking | `supabase/migrations/002_chunk_metadata.sql` (new), `wayfinder/db.py`, `wayfinder/ingest.py` |
| Optional reranker, offline fakes | `wayfinder/llm.py`, `wayfinder/fakes.py` |
| Evaluation harness | `wayfinder/evalrag.py` (new), `wayfinder/data/golden_queries.json` (new), `wayfinder/cli.py` |
| UI: citation chips, evidence panel, "How I searched", verification badge | `web/app.js`, `web/styles.css` |
| Docs and settings | `README.md`, `docs/RAG_QUALITY.md` (new), `docs/COMPARISON.md`, `.env.example` |
| Tests | `tests/test_retrieval.py` (new), `tests/test_postgres.py`, `tests/test_graph.py`, `tests/test_tools_http.py`, `tests/ui/ui_e2e.mjs` |

## Also included (already applied by hand earlier, shipped for consistency)
Wikipedia-first sights lookup with Overpass fallback (`wayfinder/mcp_servers/places.py`, `wayfinder/graph.py` source chip).

## New settings (all optional, in `.env`)
`WF_HYDE`, `WF_QUERY_EXPANSION`, `WF_RETRIEVE_K`, `WF_MAX_PER_COUNTRY`, `WF_MIN_SCORE`, `WF_OOD_SCORE`, `WF_RERANK_MODEL`,
`WF_RERANK_URL`. The out-of-domain thresholds are **off** until you calibrate them with `doctor`.

## Behaviour changes to expect
- Shortlist explanations now carry `[1]`-style citation chips; text that fails verification is replaced by a cited template.
- Requests naming a place outside the 46-destination catalog get a notice instead of a silent substitute.
- `ingest` is idempotent and reports `embedded`, `skipped`, `removed` and `unsectioned` guides.

## Tested vs not
Tested: 116 automated tests on both SDK versions, real Postgres 16 + pgvector (migration, filters, incremental ingest,
restart durability), a 27-check browser simulation, and a mutation check (20 deliberate breakages of the retrieval, citation and ingest logic; the tests catch all 20). **Not tested:** live
NVIDIA models (so the *value* of HyDE/expansion is unmeasured: run `eval`), live Supabase, live Wikivoyage section
formatting (`ingest` reports guides where no headings were found), real browsers.
