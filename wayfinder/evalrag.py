"""Retrieval evaluation: does each retrieval feature actually help? Runs a golden query set under feature ablations
(baseline, +expansion, +HyDE, both) and reports hit@1, recall@k and MRR. Needs the knowledge base to be ingested."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from . import retrieval as R
from .schemas import TripProfile

GOLDEN = Path(__file__).with_name("data") / "golden_queries.json"
MODES = {"baseline": {"query_expansion": False, "hyde": False}, "expansion": {"query_expansion": True, "hyde": False},
         "hyde": {"query_expansion": False, "hyde": True}, "both": {"query_expansion": True, "hyde": True}}


def load_golden(path: Path | str | None = None) -> list[dict]:
    return json.loads(Path(path or GOLDEN).read_text(encoding="utf-8"))["queries"]


def score_query(ranked: list[str], relevant: list[str], k: int = 5) -> dict:
    rel, top = set(relevant), ranked[:k]
    first = next((i for i, d in enumerate(ranked, 1) if d in rel), None)
    return {"hit@1": float(bool(ranked) and ranked[0] in rel), f"recall@{k}": len(rel & set(top)) / max(1, min(len(rel), k)),
            "mrr": 1.0 / first if first else 0.0}


async def rank_ids(deps, query: dict, settings, dests: dict) -> list[str]:
    p = TripProfile(vibe=query["query"], interests=query.get("interests", []))
    plan, _ = await R.build_query_plan(deps.llm, p, settings, settings.fast)
    cands, _, _ = await R.search_fused(deps.repo, deps.llm, settings, plan, set(), None)
    cands, _ = R.post_process(cands, p, dests, settings, None)
    return [c["id"] for c in cands]


async def run_eval(deps, golden: list[dict] | None = None, modes: dict | None = None, k: int = 5) -> dict:
    golden, modes, dests = golden or load_golden(), modes or MODES, await deps.dests()
    out: dict = {}
    for name, overrides in modes.items():
        settings = dataclasses.replace(deps.settings, **overrides)
        rows = [score_query(await rank_ids(deps, q, settings, dests), q["relevant"], k) for q in golden]
        out[name] = {m: round(sum(r[m] for r in rows) / len(rows), 3) for m in rows[0]} | {"queries": len(rows)}
    return out
