"""The Wayfinder workflow (LangGraph).

  guardrail -> understand -> [clarify*] -> retrieve -> enrich_one x N (parallel, via MCP) -> rank -> explain
            -> review_shortlist* -> draft -> review_itinerary* -> finalize
  (* = human-in-the-loop interrupt; the run is checkpointed and resumable days later)

Loops: reweight/exclude -> rank (cheap, no re-research); refine -> understand -> retrieve;
revise -> review_itinerary. Every loop is bounded by a counter."""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt
from pydantic import ValidationError

from . import prompts as P
from . import retrieval as R
from .config import Settings
from .guardrails import check_sources, rule_check, sanitize
from .llm import LLMError, usage_ctx
from .schemas import (Explanations, GuardrailResult, Itinerary, ItineraryDecision, ShortlistDecision, TripProfile)
from .scoring import DEFAULT_WEIGHTS, normalize_weights, score_destination

log = logging.getLogger("wayfinder.graph")
QUESTIONS = {"month": "Which month do you want to travel?", "duration_days": "How many days will the trip last?",
             "budget_total_usd": "What is your total budget for everyone, in USD (excluding international flights)?"}
CLARIFY_FIELDS = {"month", "duration_days", "budget_total_usd", "travelers", "origin"}


def merge_dicts(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class State(TypedDict, total=False):
    trip_id: str
    user_query: str
    blocked: dict | None
    profile: dict
    missing: list[str]
    clarifications: int
    refinements: int
    revisions: int
    feedback: str
    weights: dict
    excluded: list[str]
    candidates: list[dict]
    enriched: Annotated[dict, merge_dicts]
    ranked: list[dict]
    explanations: dict
    explanation_meta: dict
    retrieval: dict
    decision: dict
    selected_id: str | None
    itinerary: dict | None
    sources: list[str]
    plan_version: int | None
    status: str
    notice: str | None


@dataclass
class Deps:
    settings: Settings
    repo: Any
    llm: Any
    hub: Any
    _dests: dict | None = None

    async def dests(self) -> dict[str, dict]:
        if self._dests is None:
            self._dests = {d["id"]: d for d in await self.repo.list_destinations()}
        return self._dests


def _emit(msg: dict) -> None:
    try:
        get_stream_writer()(msg)
    except Exception:  # noqa: BLE001  (no writer outside a streaming run)
        pass


def instrumented(name: str, deps: Deps, fn):
    async def run(state):
        t0, tok = time.monotonic(), {"prompt": 0, "completion": 0, "calls": 0}
        token = usage_ctx.set(tok)
        _emit({"type": "node_start", "node": name})
        try:
            out = await fn(state)
        except GraphInterrupt:
            raise
        except Exception as e:  # noqa: BLE001
            log.exception("node %s failed", name)
            await _log(deps, state, name, "error", t0, tok, {"error": str(e)[:300]})
            raise
        finally:
            usage_ctx.reset(token)
        await _log(deps, state, name, "node", t0, tok, {})
        _emit({"type": "node_end", "node": name, "ms": int((time.monotonic() - t0) * 1000)})
        return out

    return run


async def _log(deps, state, node, kind, t0, tok, payload):
    try:
        if state.get("trip_id"):
            await deps.repo.log_event(state["trip_id"], node, kind, int((time.monotonic() - t0) * 1000),
                                      tok["prompt"] + tok["completion"], payload)
    except Exception as e:  # noqa: BLE001  telemetry must never break a run
        log.warning("event log failed: %s", e)


async def _decision(deps, state, node: str, raw) -> None:
    """Audit every human decision (what was asked of the user and what they chose)."""
    try:
        if state.get("trip_id"):
            safe = {k: (v[:200] if isinstance(v, str) else v) for k, v in (raw if isinstance(raw, dict) else {}).items()}
            await deps.repo.log_event(state["trip_id"], node, "decision", None, None, safe)
    except Exception as e:  # noqa: BLE001
        log.warning("decision log failed: %s", e)


def _profile(state) -> TripProfile:
    return TripProfile.model_validate(state.get("profile") or {})


def _with_defaults(p: TripProfile) -> tuple[TripProfile, list[str]]:
    notes, d = [], p.model_dump()
    if not d["duration_days"]:
        d["duration_days"], _ = 7, notes.append("assumed a 7-day trip")
    if not d["month"]:
        d["month"], _ = (time.gmtime().tm_mon % 12) + 1, notes.append("assumed next month")
    return TripProfile.model_validate(d), notes


def build_graph(deps: Deps, checkpointer):
    s, llm, hub, repo = deps.settings, deps.llm, deps.hub, deps.repo

    # ---------------------------------------------------------------- guardrail
    async def guardrail(state: State):
        q = sanitize(state.get("user_query", ""))
        ok, cat, reason = rule_check(q)
        if ok:
            r = await llm.structured(P.GUARD, P.block("MESSAGE", q), GuardrailResult, model=s.fast, max_tokens=150)
            ok, cat, reason = r.allowed, r.category, r.reason
        if not ok:
            return {"blocked": {"category": cat, "reason": reason}, "status": "blocked"}
        return {"user_query": q, "blocked": None, "status": "understanding"}

    # ---------------------------------------------------------------- understand / clarify
    async def understand(state: State):
        prompt = P.block("MESSAGE", state["user_query"]) + "\n" + P.block("EXISTING_PROFILE", state.get("profile") or {})
        if state.get("feedback"):
            prompt += "\n" + P.block("FEEDBACK", state["feedback"])
        p = await llm.structured(P.UNDERSTAND, prompt, TripProfile, model=s.fast, max_tokens=600)
        return {"profile": p.model_dump(), "missing": p.missing(), "feedback": "", "status": "understanding"}

    async def clarify(state: State):
        missing = state.get("missing", [])
        ans = interrupt({"type": "clarify", "missing": missing, "profile": state.get("profile"),
                         "questions": [{"field": m, "question": QUESTIONS[m]} for m in missing]})
        ans = ans if isinstance(ans, dict) else {}
        upd = {**(state.get("profile") or {}), **{k: v for k, v in ans.items() if k in CLARIFY_FIELDS and v not in (None, "")}}
        notice = None
        try:
            prof = TripProfile.model_validate(upd).model_dump()
        except ValidationError:
            prof, notice = state.get("profile"), "Some answers were out of range (month 1-12, days 1-60, positive budget)."
        return {"profile": prof, "missing": TripProfile.model_validate(prof).missing(), "notice": notice,
                "feedback": str(ans.get("text", ""))[:500], "clarifications": state.get("clarifications", 0) + 1}

    def after_understand(state: State):
        if state.get("missing") and state.get("clarifications", 0) < s.max_clarifications:
            return "clarify"
        return "retrieve"

    # ---------------------------------------------------------------- retrieve + parallel enrichment
    async def retrieve(state: State):
        p, notes = _with_defaults(_profile(state))
        excluded = set(state.get("excluded", []))
        dests = await deps.dests()
        avoid = set(p.avoid)
        for d in dests.values():
            if avoid & {d["name"].lower(), d["country"].lower(), *d["tags"]}:
                excluded.add(d["id"])
        max_daily = round(p.daily_budget_per_person * 2.5) if p.daily_budget_per_person else None   # hard budget ceiling
        has_kb = bool(await repo.chunk_count())
        _emit({"type": "progress", "node": "retrieve", "msg": "Expanding your request into search queries"})
        plan, plan_diag = await R.build_query_plan(llm, p, s, s.fast)
        _emit({"type": "progress", "node": "retrieve", "msg": "Searching the destination knowledge base"})
        cands, raw_top, labels = [], 0.0, []
        if has_kb:
            cands, raw_top, labels = await R.search_fused(repo, llm, s, plan, excluded, max_daily)
        cands, dropped = R.post_process(cands, p, dests, s, max_daily)
        cands, reranked = await R.rerank_candidates(llm, p.search_text(), cands, 10)
        if not has_kb:                                   # empty knowledge base: tag-only ranking (budget filter still applies)
            tagged = R.tag_candidates(dests, p, excluded, set())
            tagged, dropped = R.post_process(tagged, p, dests, dataclasses.replace(s, min_score=0.0), max_daily)
            overlap = [c for c in tagged if set(dests[c["id"]]["tags"]) & set(p.interests)]
            cands = (overlap + [c for c in tagged if c not in overlap])[: max(4, len(overlap))]
        verdict = R.assess(cands, raw_top if has_kb else 1.0, p, dests, s, state.get("user_query", ""))
        if verdict["level"] == "out_of_domain":
            cands = []
        notice_parts = [*notes, *verdict["notes"]]
        if not has_kb:
            notice_parts.append("knowledge base empty: ranking on tags only (run the ingest command)")
        diag = {"queries": plan.queries, "hyde": bool(plan.hypothetical_guide), "plan_source": plan_diag["source"],
                "search_lists": labels, "reranked": reranked, "kb": "ok" if has_kb else "empty",
                "filters": {"max_daily_usd": max_daily, "min_score": s.min_score, "excluded": len(excluded)},
                "dropped": dropped[:8],
                "ood": {k: verdict[k] for k in ("level", "top_score", "unknown_places", "unsupported")}}
        return {"candidates": cands[:10], "retrieval": diag, "status": "researching",
                "notice": "; ".join(notice_parts) or None, "profile": p.model_dump() if notes else state.get("profile")}

    def fan_out(state: State):
        have = state.get("enriched", {})
        todo = [Send("enrich_one", {"cand": c, "trip_id": state.get("trip_id")}) for c in state.get("candidates", []) if c["id"] not in have]
        return todo or "rank"

    async def enrich_one(payload: dict):
        c = payload["cand"]
        d = (await deps.dests())[c["id"]]
        errors: dict[str, str] = {}

        async def safe(name, coro):
            try:
                return await coro
            except Exception as e:  # noqa: BLE001  one failing tool must not sink the destination
                errors[name] = str(e)[:140]
                return None

        _emit({"type": "progress", "node": "enrich", "msg": f"Researching {d['name']}"})
        clim, ctry = await asyncio.gather(
            safe("climate", hub.call("climate_normals", lat=round(d["lat"], 2), lon=round(d["lon"], 2))),
            safe("country", hub.call("country_info", iso2=d["iso2"])))
        fx = None
        if ctry and ctry.get("currency_code") not in (None, "", "USD"):
            fx = await safe("fx", hub.call("fx_rate", base="USD", quote=ctry["currency_code"]))
        sources = [x for x in (d.get("source_url"), "https://open-meteo.com" if clim else None,
                               "https://restcountries.com" if ctry else None,
                               "https://www.ecb.europa.eu" if fx else None) if x]
        return {"enriched": {c["id"]: {"climate": clim, "country": ctry, "fx": fx, "errors": errors, "sources": sources}}}

    # ---------------------------------------------------------------- rank (deterministic) + explain (LLM)
    async def rank(state: State):
        p, _ = _with_defaults(_profile(state))
        weights = normalize_weights(state.get("weights"))
        excluded, dests = set(state.get("excluded", [])), await deps.dests()
        cands = [c for c in state.get("candidates", []) if c["id"] not in excluded]
        sems = [c["semantic"] for c in cands]
        lo, hi = (min(sems), max(sems)) if sems else (0, 0)
        rows = []
        for c in cands:
            d, f = dests[c["id"]], state.get("enriched", {}).get(c["id"], {})
            sem = (c["semantic"] - lo) / (hi - lo) if hi > lo else 0.5
            sc = score_destination(d, f, p, sem, weights)
            fx = f.get("fx") or {}
            row = {"id": d["id"], "name": d["name"], "country": d["country"], "iso2": d["iso2"], "lat": d["lat"],
                   "lon": d["lon"], "tags": d["tags"], "daily_usd": d["daily_usd"], "score": sc["total"],
                   "parts": sc["parts"], "gaps": sc["gaps"] + [f"{k} lookup failed" for k in f.get("errors", {})],
                   "month_stats": sc["month_stats"], "est_trip_cost_usd": sc["est_trip_cost_usd"],
                   "climate_monthly": [m["temp_mean_c"] for m in (f.get("climate") or {}).get("months", [])],
                   "currency": (f.get("country") or {}).get("currency_code"), "fx_rate": fx.get("rate"),
                   "snippet": c["snippet"], "section": c.get("section", ""), "source_url": c.get("source_url", ""),
                   "fetched_at": c.get("fetched_at", ""), "license": c.get("license", ""),
                   "sources": f.get("sources", [d.get("source_url", "")])}
            row["evidence"] = R.build_evidence(row, f, p, d)
            rows.append(row)
        rows.sort(key=lambda r: -r["score"])
        rows = R.diversify(rows, s.max_per_country, 5)
        return {"ranked": rows[:5], "weights": weights, "status": "ranked"}

    async def explain(state: State):
        have, meta = state.get("explanations") or {}, dict(state.get("explanation_meta") or {})
        todo = [r for r in state.get("ranked", []) if r["id"] not in have]
        out = dict(have)
        if todo:
            p, _ = _with_defaults(_profile(state))
            facts = [{"id": r["id"], "name": r["name"], "score": r["score"], "tags": r["tags"], "gaps": r["gaps"],
                      "evidence": [{"id": e["id"], "kind": e["kind"], "text": e["text"]} for e in r["evidence"]]} for r in todo]
            texts: dict = {}
            try:
                res = await llm.structured(P.EXPLAIN, P.block("PROFILE", p.model_dump(exclude={"named_places"})) + "\n" + P.block("FACTS", facts),
                                           Explanations, model=s.llm_model, max_tokens=1200)
                texts = res.explanations
            except LLMError as e:
                log.warning("explain fell back to templates: %s", e)
            for r in todo:
                issues = ["no model output"]
                if texts.get(r["id"]):
                    clean, ok, issues = R.verify_explanation(texts[r["id"]], r["evidence"], p)
                    if ok:
                        out[r["id"]], meta[r["id"]] = clean, {"mode": "llm", "verified": True, "issues": []}
                        continue
                    log.info("explanation for %s failed verification (%s); using the cited template", r["id"], issues)
                out[r["id"]], meta[r["id"]] = R.template_explanation(r, r["evidence"]), {"mode": "template", "verified": True, "issues": issues}
        return {"explanations": out, "explanation_meta": meta, "status": "awaiting_shortlist_review"}

    # ---------------------------------------------------------------- HITL 1: shortlist
    async def review_shortlist(state: State):
        ranked = state.get("ranked", [])
        raw = interrupt({"type": "review_shortlist", "ranked": [{**r, "explanation": (state.get("explanations") or {}).get(r["id"], "")} for r in ranked],
                         "weights": state.get("weights") or DEFAULT_WEIGHTS, "profile": state.get("profile"),
                         "excluded": state.get("excluded", []), "refinements_left": max(0, s.max_refinements - state.get("refinements", 0)),
                         "notice": state.get("notice"), "retrieval": state.get("retrieval"),
                         "explanation_meta": state.get("explanation_meta") or {}})
        await _decision(deps, state, "review_shortlist", raw)
        try:
            dec = ShortlistDecision.model_validate(raw)
        except ValidationError as e:
            return {"decision": {"action": "invalid"}, "notice": f"That decision was not understood: {str(e)[:120]}"}
        ids = {r["id"] for r in ranked}
        if dec.action == "approve":
            if dec.destination_id not in ids:
                return {"decision": {"action": "invalid"}, "notice": "Pick one of the destinations shown."}
            return {"decision": {"action": "approve"}, "selected_id": dec.destination_id, "notice": None}
        if dec.action == "reweight":
            if not dec.weights:
                return {"decision": {"action": "invalid"}, "notice": "Provide weights for climate, budget and interests."}
            return {"decision": {"action": "reweight"}, "weights": normalize_weights(dec.weights), "notice": None}
        if dec.action == "exclude":
            ex = sorted(set(state.get("excluded", [])) | set(dec.destination_ids))
            left = [c for c in state.get("candidates", []) if c["id"] not in ex]
            return {"decision": {"action": "exclude", "need_more": len(left) < 3}, "excluded": ex, "notice": None}
        n = state.get("refinements", 0) + 1                      # refine
        if n > s.max_refinements or not dec.feedback.strip():
            return {"decision": {"action": "invalid"}, "notice": "Refinement limit reached or no feedback given."}
        return {"decision": {"action": "refine"}, "feedback": dec.feedback, "refinements": n, "explanations": {}, "explanation_meta": {}, "notice": None}

    def after_shortlist(state: State):
        a = state.get("decision", {}).get("action")
        if a == "approve":
            return "draft"
        if a == "reweight":
            return "rank"
        if a == "exclude":
            return "retrieve" if state["decision"].get("need_more") else "rank"
        if a == "refine":
            return "understand"
        return "review_shortlist"

    # ---------------------------------------------------------------- itinerary
    def _enforce(it: Itinerary, places: list[str], days: int) -> dict:
        allowed, dropped = set(places), 0
        out_days = []
        for d in sorted(it.days, key=lambda x: x.day)[:days]:
            keep = [p for p in d.places_used if p in allowed]
            dropped += len(d.places_used) - len(keep)
            out_days.append({**d.model_dump(), "places_used": keep})
        return {**it.model_dump(), "days": out_days, "unverified_places_removed": dropped}

    async def draft(state: State):
        p, _ = _with_defaults(_profile(state))
        r = next(x for x in state["ranked"] if x["id"] == state["selected_id"])
        _emit({"type": "progress", "node": "draft", "msg": f"Finding sights in {r['name']}"})
        try:
            at = await hub.call("attractions", lat=round(r["lat"], 2), lon=round(r["lon"], 2), radius_m=6000, limit=25)
            places = [x["name"] for x in at.get("places", [])]
            links = {x["name"]: x["url"] for x in at.get("places", []) if x.get("url")}
            osm = (at.get("source_url") or "https://www.openstreetmap.org/copyright") if places else None
        except Exception as e:  # noqa: BLE001
            log.warning("attractions failed: %s", e)
            places, osm, links = [], None, {}
        days = min(p.duration_days or 5, 14)
        prompt = "\n".join([P.block("PROFILE", p.model_dump()), P.block("DESTINATION", {"name": r["name"], "country": r["country"],
                            "tags": r["tags"], "month_stats": r["month_stats"], "guide_excerpt": r["snippet"]}),
                            P.block("ATTRACTIONS", places), P.block("DAYS", days)])
        it = await llm.structured(P.ITINERARY, prompt, Itinerary, model=s.llm_model, max_tokens=3000)
        data = _enforce(it, places, days)
        cost = round(r["daily_usd"] * (p.duration_days or days) * p.travelers)
        allowed = {*r["sources"], *([osm] if osm else [])}
        sources, _ = check_sources(sorted(allowed), allowed)
        data.update({"destination_id": r["id"], "destination_name": r["name"], "country": r["country"],
                     "estimated_cost_usd": cost, "currency": r.get("currency"), "fx_rate": r.get("fx_rate"),
                     "cost_note": "Indicative mid-range lodging, food and local transport; excludes international flights.",
                     "attractions": places, "attraction_links": links})
        return {"itinerary": data, "sources": sources, "status": "awaiting_itinerary_review", "notice": None}

    async def review_itinerary(state: State):
        raw = interrupt({"type": "review_itinerary", "itinerary": state.get("itinerary"), "sources": state.get("sources", []),
                         "revisions_left": max(0, s.max_revisions - state.get("revisions", 0)), "notice": state.get("notice")})
        await _decision(deps, state, "review_itinerary", raw)
        try:
            dec = ItineraryDecision.model_validate(raw)
        except ValidationError as e:
            return {"decision": {"action": "invalid"}, "notice": f"That decision was not understood: {str(e)[:120]}"}
        if dec.action == "revise":
            n = state.get("revisions", 0) + 1
            if n > s.max_revisions or not dec.feedback.strip():
                return {"decision": {"action": "invalid"}, "notice": "Revision limit reached or no feedback given."}
            return {"decision": {"action": "revise"}, "feedback": dec.feedback, "revisions": n, "notice": None}
        if dec.action == "back":
            return {"decision": {"action": "back"}, "selected_id": None, "itinerary": None, "notice": None}
        return {"decision": {"action": "approve"}, "notice": None}

    def after_itinerary(state: State):
        return {"approve": "finalize", "revise": "revise", "back": "review_shortlist"}.get(state.get("decision", {}).get("action"), "review_itinerary")

    async def revise(state: State):
        it = state["itinerary"]
        prompt = "\n".join([P.block("CURRENT_ITINERARY", {k: it[k] for k in ("summary", "days", "packing", "tips")}),
                            P.block("FEEDBACK", state.get("feedback", "")), P.block("ATTRACTIONS", it.get("attractions", [])),
                            P.block("DAYS", len(it["days"]))])
        new = await llm.structured(P.REVISE, prompt, Itinerary, model=s.llm_model, max_tokens=3000)
        data = _enforce(new, it.get("attractions", []), len(it["days"]))
        keep = {k: v for k, v in it.items() if k not in data}
        return {"itinerary": {**keep, **data}, "feedback": "", "status": "awaiting_itinerary_review"}

    async def finalize(state: State):
        it = state["itinerary"]
        v = await repo.save_plan(state["trip_id"], it["destination_id"], it, state.get("sources", []), True)
        await repo.update_trip(state["trip_id"], status="completed", profile=state.get("profile"),
                               title=f"{it['destination_name']}, {it.get('country', '')}".strip(", "))
        await repo.log_event(state["trip_id"], "human", "decision", None, None,
                             {"approved_plan_version": v, "destination": it["destination_id"],
                              "refinements": state.get("refinements", 0), "revisions": state.get("revisions", 0)})
        return {"plan_version": v, "status": "completed"}

    g = StateGraph(State)
    for name, fn in [("guardrail", guardrail), ("understand", understand), ("clarify", clarify), ("retrieve", retrieve),
                     ("enrich_one", enrich_one), ("rank", rank), ("explain", explain), ("review_shortlist", review_shortlist),
                     ("draft", draft), ("review_itinerary", review_itinerary), ("revise", revise), ("finalize", finalize)]:
        g.add_node(name, instrumented(name, deps, fn))
    g.add_edge(START, "guardrail")
    g.add_conditional_edges("guardrail", lambda st: END if st.get("blocked") else "understand", ["understand", END])
    g.add_conditional_edges("understand", after_understand, ["clarify", "retrieve"])
    g.add_edge("clarify", "understand")
    g.add_conditional_edges("retrieve", fan_out, ["enrich_one", "rank"])
    g.add_edge("enrich_one", "rank")
    g.add_edge("rank", "explain")
    g.add_edge("explain", "review_shortlist")
    g.add_conditional_edges("review_shortlist", after_shortlist, ["draft", "rank", "retrieve", "understand", "review_shortlist"])
    g.add_edge("draft", "review_itinerary")
    g.add_conditional_edges("review_itinerary", after_itinerary, ["finalize", "revise", "review_shortlist", "review_itinerary"])
    g.add_edge("revise", "review_itinerary")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
