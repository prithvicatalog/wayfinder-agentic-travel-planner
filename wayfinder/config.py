"""Settings from environment variables (python-dotenv loads a local .env; real env vars win)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _b(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    return default if v in (None, "") else v.strip().lower() in ("1", "true", "yes", "on")


def _i(name: str, default: int) -> int:
    v = os.environ.get(name)
    return default if v in (None, "") else int(v)


@dataclass(frozen=True)
class Settings:
    # --- NVIDIA NIM (OpenAI-compatible) -----------------------------------------
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    llm_model: str = "nvidia/nemotron-3-super-120b-a12b"   # verify with `wayfinder doctor`
    fast_model: str = ""                                    # optional cheaper model for guardrail/extraction
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B"   # "Qwen/..." models run in-process
    embed_dimensions: int = 1024                            # sent as `dimensions`; 0 = omit it (models that reject it)
    rpm: int = 40                                           # NVIDIA requests/minute (per process)
    llm_timeout_s: float = 90.0
    # --- Supabase Postgres -----------------------------------------------------
    database_url: str = ""                                  # use the *session pooler* string (IPv4, port 5432)
    # --- MCP tool layer --------------------------------------------------------
    mcp_mode: str = "stdio"                                 # stdio (spawn locally) | http (separate services)
    mcp_http_geo: str = "http://localhost:8101/mcp"
    mcp_http_knowledge: str = "http://localhost:8102/mcp"
    mcp_http_places: str = "http://localhost:8103/mcp"
    tool_timeout_s: float = 25.0
    user_agent: str = "Wayfinder/0.1 (+https://github.com/YOUR_USER/wayfinder; contact: you@example.com)"
    # --- App -------------------------------------------------------------------
    offline: bool = False                                   # fake LLM + fixture tools + in-memory DB
    app_password: str = ""
    max_concurrent_runs: int = 4
    max_refinements: int = 4
    max_revisions: int = 3
    max_clarifications: int = 3
    # --- retrieval quality ------------------------------------------------------------------------
    hyde: bool = True                  # hypothetical-document embedding (one extra passage-style search vector)
    query_expansion: bool = True       # LLM-written alternative queries, fused with reciprocal rank fusion
    retrieve_k: int = 30               # chunks fetched per search vector
    rrf_k: int = 60
    max_per_country: int = 2           # diversity cap applied to the final shortlist
    min_score: float = 0.0             # cosine floor for the best chunk (0 = off); calibrate with `doctor`
    ood_score: float = 0.0             # below this the request is treated as out of domain (0 = off)
    rerank_model: str = ""             # optional NVIDIA reranker; empty = off
    rerank_url: str = ""
    cors_origins: tuple = field(default_factory=tuple)
    log_level: str = "INFO"

    @property
    def fake_llm(self) -> bool:
        return self.offline or not self.nvidia_api_key

    @property
    def memory_db(self) -> bool:
        return self.offline or not self.database_url

    @property
    def fast(self) -> str:
        return self.fast_model or self.llm_model


def load_settings() -> Settings:
    d = Settings()
    g = lambda k, default="": os.environ.get(k, default) or default  # noqa: E731
    return Settings(
        nvidia_api_key=g("NVIDIA_API_KEY"),
        nvidia_base_url=g("NVIDIA_BASE_URL", d.nvidia_base_url).rstrip("/"),
        llm_model=g("WF_LLM_MODEL", d.llm_model),
        fast_model=g("WF_FAST_MODEL"),
        embed_model=g("WF_EMBED_MODEL", d.embed_model),
        embed_dimensions=_i("WF_EMBED_DIMENSIONS", d.embed_dimensions),
        rpm=_i("NVIDIA_RPM", d.rpm),
        llm_timeout_s=float(g("WF_LLM_TIMEOUT_S", str(d.llm_timeout_s))),
        database_url=g("DATABASE_URL"),
        mcp_mode=g("WF_MCP_MODE", d.mcp_mode),
        mcp_http_geo=g("WF_MCP_HTTP_GEO", d.mcp_http_geo),
        mcp_http_knowledge=g("WF_MCP_HTTP_KNOWLEDGE", d.mcp_http_knowledge),
        mcp_http_places=g("WF_MCP_HTTP_PLACES", d.mcp_http_places),
        tool_timeout_s=float(g("WF_TOOL_TIMEOUT_S", str(d.tool_timeout_s))),
        user_agent=g("WF_USER_AGENT", d.user_agent),
        offline=_b("WF_OFFLINE"),
        app_password=g("WF_APP_PASSWORD"),
        max_concurrent_runs=_i("WF_MAX_RUNS", d.max_concurrent_runs),
        max_refinements=_i("WF_MAX_REFINEMENTS", d.max_refinements),
        max_revisions=_i("WF_MAX_REVISIONS", d.max_revisions),
        hyde=_b("WF_HYDE", d.hyde),
        query_expansion=_b("WF_QUERY_EXPANSION", d.query_expansion),
        retrieve_k=_i("WF_RETRIEVE_K", d.retrieve_k),
        max_per_country=_i("WF_MAX_PER_COUNTRY", d.max_per_country),
        min_score=float(g("WF_MIN_SCORE", str(d.min_score))),
        ood_score=float(g("WF_OOD_SCORE", str(d.ood_score))),
        rerank_model=g("WF_RERANK_MODEL"),
        rerank_url=g("WF_RERANK_URL"),
        cors_origins=tuple(x for x in g("WF_CORS_ORIGINS").split(",") if x),
        log_level=g("WF_LOG_LEVEL", d.log_level),
    )
