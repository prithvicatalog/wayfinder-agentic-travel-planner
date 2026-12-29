# Wayfinder vs `codewithaarohi/Multi_agent_system_part_3`

**What I actually read:** the repo's README, `graph.py` and `agents.py`. I did **not** read `mcp_client.py`,
`state.py`, `frontend.py`, `config.py` or `weather_mcp_server.py`, so statements about those parts are inferred
from the README and are marked "(inferred)". The repo is a good tutorial for the supervisor pattern;
this comparison is about design choices, not quality of the author's teaching. Check its license before reusing code.
Wayfinder was written from scratch and copies none of it.

| | Reference repo | Wayfinder |
|---|---|---|
| **Problem** | Plans a trip you have already framed (flights, hotel, weather, budget, itinerary) | **Finds** where to go: ranks real destinations for your month, budget and interests, then plans the one you pick |
| **Orchestration** | An LLM supervisor chooses which agents to run; they then run in a fixed sequential order | A deterministic graph: parallel fan-out (`Send`) for research, bounded loops, LLM used only for language tasks |
| **Ranking / budget** | LLM-written (the budget agent asks the model whether the plan is realistic) | Deterministic and explainable score (climate, budget, interests); the model only explains it; weights adjustable by the user |
| **Human-in-the-loop** | One approve/feedback gate after the itinerary; "not approved" triggers a single LLM rewrite | Three checkpoints (clarify, shortlist, itinerary) with validated actions: approve, reweight, exclude, refine, revise, back; each loop bounded; every decision audited |
| **Cheap iteration** | Feedback re-runs the text generation | Reweight/exclude re-rank from cached research with **zero new tool calls** |
| **MCP** | Local MCP servers for aviation and weather, called from agents (client details inferred) | Three MCP servers over free APIs; stdio and streamable-HTTP; long-lived sessions that reconnect; circuit breaker; Postgres result cache; host allow-list |
| **Data sources** | Groq LLM; Tavily, AviationStack and OpenWeatherMap (API keys; free tiers are small) | NVIDIA NIM; Open-Meteo, Wikivoyage, OpenStreetMap, REST Countries, ECB rates (no keys) + a pgvector knowledge base |
| **LLM output handling** | JSON located by slicing between the first and last brace, then parsed | Pydantic-validated structured output with one repair retry and typed failure; templates as fallback |
| **State** | Postgres checkpointer on a single connection created at import; without `DATABASE_URL` it runs without checkpointing, where an interrupt cannot resume | Pooled async checkpointer; per-trip thread; resumes after a full restart (tested); plan versions; audit events; RLS |
| **Guardrails** | An LLM input check | Layered: rules (injection, card numbers), LLM scope check, untrusted-text clipping, source whitelist, place verification (limits stated; not bulletproof) |
| **Serving** | Streamlit front end calling the graph in-process | FastAPI + SSE streaming, auth gate, rate limiting, health/readiness/metrics, JSON logs, SPA |
| **Quality evidence** | No tests visible in the file listing | 116 automated tests (real Postgres, real MCP subprocesses on SDK 1.x and 2.x) including a 27-check browser simulation |

## Where the reference is stronger, or Wayfinder deliberately does less
- It covers **flights and live hotel results**; Wayfinder has none (no reliable free flight/hotel API exists), so
  its costs are editorial estimates and exclude flights.
- Its supervisor routing is a clear, teachable **multi-agent** pattern. Wayfinder is intentionally **not** a
  society of agents: for ranking and money, a deterministic function you can unit-test beats a model's opinion.
- It is smaller and easier to read end to end.

## Honest caveats on Wayfinder
Live NVIDIA, live Supabase and live upstream APIs were not exercised in my environment (see the README's testing
section). Its destination set is 46 curated places, and owner partitioning is not real authentication.
