"""Retrieval quality and answer trust, as small testable pieces.

  query plan   -> LLM query expansion + HyDE (hypothetical guide excerpt), with rule-based fallback
  search       -> one chunk search per vector (original, expansions, HyDE), fused with reciprocal rank fusion
  post-process -> metadata filters, similarity floor, section boost, optional reranker, per-country diversity
  OOD checks   -> unknown named places, unsupported asks, weak / out-of-domain similarity
  citations    -> evidence items per destination; LLM explanations are verified against them (or replaced)
"""
from __future__ import annotations

import logging
import re
import unicodedata

from . import prompts as P
from .guardrails import clip_untrusted
from .schemas import QueryPlan, TripProfile

log = logging.getLogger("wayfinder.retrieval")
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]

SYNONYMS = {
    "beach": "coast sea sand island swimming", "food": "cuisine restaurants local dishes street food seafood",
    "culture": "museums heritage traditions art local life", "history": "ancient ruins old town monuments heritage",
    "nature": "landscapes national parks scenery wildlife", "adventure": "outdoor activities trekking diving climbing",
    "nightlife": "bars clubs live music evening scene", "relax": "slow pace spa calm unwind", "romance": "couples sunset scenic quiet",
    "luxury": "upscale resorts fine dining", "budget": "cheap affordable hostels street food", "family": "kid friendly safe easy",
    "wine": "vineyards tasting cellars", "hiking": "trails mountains viewpoints walking", "scenic": "views panoramas landscapes",
    "temples": "shrines pagodas sacred sites", "shopping": "markets bazaars boutiques",
}
# Which Wikivoyage section is most likely to hold the answer for an interest (used as a mild ranking boost).
SECTION_BOOST = {
    "food": {"Eat"}, "wine": {"Drink", "Eat"}, "nightlife": {"Drink", "Do"}, "culture": {"See", "Understand"},
    "history": {"See", "Understand"}, "temples": {"See"}, "nature": {"Do", "See"}, "hiking": {"Do", "See"},
    "adventure": {"Do"}, "beach": {"See", "Do"}, "shopping": {"Buy"}, "relax": {"Do"}, "scenic": {"See"},
}
UNSUPPORTED = [(re.compile(r"\b(flights?|airfare|airline|plane tickets?)\b", re.I), "flight search or booking"),
               (re.compile(r"\b(book(ing)?|reserve|reservation)\b.{0,25}\b(hotel|hostel|room|stay|accommodation)\b", re.I), "hotel booking"),
               (re.compile(r"\bvisas?\b", re.I), "visa advice")]
CITE = re.compile(r"\[(E\d+)\]")
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _norm(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c)).strip()


# --------------------------------------------------------------------------- query plan (expansion + HyDE)
def rule_queries(p: TripProfile) -> list[str]:
    """Deterministic expansion: used when the LLM is unavailable or off-schema."""
    out = [p.search_text()]
    out += [f"{SYNONYMS.get(i, i)} destination" for i in p.interests[:4]]
    if len(p.interests) > 1:
        out.append(" ".join(SYNONYMS.get(i, i).split()[0] for i in p.interests[:3]) + " trip")
    return QueryPlan(queries=out).queries


async def build_query_plan(llm, p: TripProfile, settings, model: str | None = None) -> tuple[QueryPlan, dict]:
    """Returns (plan, diagnostics). Never raises: query expansion and HyDE are enhancements, not dependencies."""
    base = p.search_text()
    if not (settings.query_expansion or settings.hyde):
        return QueryPlan(queries=[base]), {"source": "off", "queries": [base], "hyde": False}
    try:
        raw = await llm.structured(P.EXPAND, P.block("PROFILE", p.model_dump(exclude={"named_places"})), QueryPlan,
                                   model=model, max_tokens=600)
        source = "llm"
    except Exception as e:  # noqa: BLE001
        log.warning("query expansion fell back to rules: %s", e)
        raw, source = QueryPlan(queries=rule_queries(p)), "rules"
    queries = QueryPlan(queries=[base, *raw.queries]).queries if settings.query_expansion else [base]
    hyde = raw.hypothetical_guide if settings.hyde else ""
    return QueryPlan(queries=queries, hypothetical_guide=hyde), {"source": source, "queries": queries, "hyde": bool(hyde)}


# --------------------------------------------------------------------------- search + fusion
def rrf_fuse(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal rank fusion: score = sum over lists of 1 / (k + rank). Robust to different score scales."""
    out: dict[str, float] = {}
    for ranking in rankings:
        for rank, did in enumerate(ranking, 1):
            out[did] = out.get(did, 0.0) + 1.0 / (k + rank)
    return out


async def search_fused(repo, llm, settings, plan: QueryPlan, excluded, max_daily) -> tuple[list[dict], float, list[str]]:
    """One chunk search per vector, fused per destination. Returns (candidates, best raw cosine of a *query* vector, labels)."""
    specs: list[tuple[str, list[float]]] = []
    for i, v in enumerate(await llm.embed(plan.queries, "query")):
        specs.append((f"query{i}" if i else "original", v))
    if plan.hypothetical_guide:                      # HyDE: embed the imaginary guide as a *passage*, document-to-document
        specs.append(("hyde", (await llm.embed([plan.hypothetical_guide], "passage"))[0]))
    rankings, best, labels, raw_top = [], {}, [], 0.0
    for label, vec in specs:
        hits = await repo.search_chunks(vec, settings.retrieve_k, list(excluded), max_daily)
        per: dict[str, dict] = {}
        for h in hits:
            if h["dest_id"] not in per or h["score"] > per[h["dest_id"]]["score"]:
                per[h["dest_id"]] = h
        ranked = sorted(per.values(), key=lambda h: -h["score"])
        rankings.append([h["dest_id"] for h in ranked])
        labels.append(label)
        for h in ranked:
            if h["dest_id"] not in best or h["score"] > best[h["dest_id"]]["score"]:
                best[h["dest_id"]] = h
        if label != "hyde" and ranked:
            raw_top = max(raw_top, ranked[0]["score"])
    fused = rrf_fuse(rankings, settings.rrf_k)
    cands = [{"id": d, "rrf": fused[d], "semantic": fused[d], "raw": float(h["score"]),
              "snippet": clip_untrusted(h["text"], 400), "section": h.get("section") or "", "source_url": h.get("source_url") or "",
              "fetched_at": str(h.get("fetched_at") or ""), "license": h.get("license") or "",
              "lists": sum(d in r for r in rankings)} for d, h in best.items()]
    cands.sort(key=lambda c: -c["rrf"])
    return cands, raw_top, labels


def tag_candidates(dests: dict, p: TripProfile, excluded, have: set[str], n: int = 10) -> list[dict]:
    """Fallback when the knowledge base is empty: rank the catalog by tag overlap only."""
    pool = sorted((d for d in dests.values() if d["id"] not in excluded and d["id"] not in have),
                  key=lambda d: -len(set(d["tags"]) & set(p.interests)))
    return [{"id": d["id"], "rrf": 0.0, "semantic": 0.0, "raw": 0.0, "snippet": d.get("blurb", ""), "section": "",
             "source_url": d.get("source_url", ""), "fetched_at": "", "license": "catalog", "lists": 0} for d in pool[:n]]


# --------------------------------------------------------------------------- node post-processing
def post_process(cands: list[dict], p: TripProfile, dests: dict, settings, max_daily: float | None) -> tuple[list[dict], list[dict]]:
    """Metadata filter -> similarity floor -> section boost. Returns (kept, dropped-with-reasons)."""
    boost = set().union(*(SECTION_BOOST.get(i, set()) for i in p.interests)) if p.interests else set()
    kept, dropped = [], []
    for c in cands:
        d = dests.get(c["id"])
        if d is None:
            dropped.append({"id": c["id"], "reason": "not in catalog"})
        elif max_daily and d["daily_usd"] > max_daily:
            dropped.append({"id": c["id"], "reason": f"over budget (${d['daily_usd']:.0f}/day vs ${max_daily:.0f} ceiling)"})
        elif settings.min_score and c["raw"] < settings.min_score:
            dropped.append({"id": c["id"], "reason": f"similarity {c['raw']:.2f} below floor {settings.min_score:.2f}"})
        else:
            if c["section"] in boost:
                c = {**c, "rrf": c["rrf"] * 1.15, "semantic": c["semantic"] * 1.15, "boosted": True}
            kept.append(c)
    kept.sort(key=lambda c: -c["rrf"])
    return kept, dropped


async def rerank_candidates(llm, query: str, cands: list[dict], top_n: int) -> tuple[list[dict], bool]:
    """Optional cross-encoder reranking (WF_RERANK_*). Any failure keeps the fused order."""
    if len(cands) < 2 or not getattr(llm, "has_reranker", False):
        return cands[:top_n], False
    try:
        scores = await llm.rerank(query, [c["snippet"] for c in cands])
    except Exception as e:  # noqa: BLE001
        log.warning("reranker failed, keeping fused order: %s", e)
        return cands[:top_n], False
    ranked = sorted(({**c, "rerank": s} for c, s in zip(cands, scores)), key=lambda c: -c["rerank"])
    return ranked[:top_n], True


def diversify(rows: list[dict], max_per_country: int, top_n: int) -> list[dict]:
    """Keep the shortlist varied: at most `max_per_country` per country in the top-N; extras slide down, never vanish."""
    if max_per_country <= 0:
        return rows
    head, tail, seen = [], [], {}
    for r in rows:
        if len(head) < top_n and seen.get(r["iso2"], 0) < max_per_country:
            head.append(r)
            seen[r["iso2"]] = seen.get(r["iso2"], 0) + 1
        else:
            tail.append(r)
    return head + tail


# --------------------------------------------------------------------------- out-of-domain checks
def known_place(name: str, dests: dict) -> bool:
    n = _norm(name)
    for d in dests.values():
        for ref in (d["name"], d["country"], d["id"].replace("-", " ")):
            r = _norm(ref)
            if n == r or (len(n) > 3 and (n in r or r in n)):
                return True
    return False


def detect_unsupported(query: str) -> list[str]:
    return [label for rx, label in UNSUPPORTED if rx.search(query or "")]


def assess(cands: list[dict], raw_top: float, p: TripProfile, dests: dict, settings, user_query: str = "") -> dict:
    """Is this request inside what the knowledge base can answer? Never raises; returns level + user-facing notes."""
    unknown = [n for n in p.named_places if not known_place(n, dests)]
    unsupported = detect_unsupported(user_query)
    level = "ok"
    if not cands:
        level = "out_of_domain"
    elif settings.ood_score and raw_top < settings.ood_score:
        level = "out_of_domain"
    elif settings.min_score and raw_top < settings.min_score:
        level = "weak"
    notes = []
    if unknown:
        notes.append(f"{', '.join(unknown)} {'is' if len(unknown) == 1 else 'are'} not in my catalog of 46 destinations, "
                     "so these are the closest matches to what you described.")
    if unsupported:
        notes.append(f"I can't do {', '.join(unsupported)}; costs shown exclude flights.")
    if level == "weak":
        notes.append("My knowledge base has only weak matches for this request; treat the ranking with caution.")
    if level == "out_of_domain":
        notes.append("Nothing in my catalog matches this well. Try describing the climate, activities or budget you want.")
    return {"level": level, "top_score": round(raw_top, 3), "unknown_places": unknown, "unsupported": unsupported, "notes": notes}


async def calibrate(repo, llm, settings) -> dict:
    """Best raw cosine for in-domain vs clearly off-topic probes: lets you choose WF_MIN_SCORE / WF_OOD_SCORE."""
    inside = ["beach holiday with great seafood", "historic city with museums and old streets", "mountain hiking and scenic views"]
    outside = ["how to bake sourdough bread", "stock market prediction for next quarter", "python function to sort a list"]
    out = {"in_domain": [], "off_topic": []}
    for kind, qs in (("in_domain", inside), ("off_topic", outside)):
        for q, v in zip(qs, await llm.embed(qs, "query")):
            hits = await repo.search_chunks(v, 1)
            out[kind].append((q, round(hits[0]["score"], 3) if hits else 0.0))
    lo_in, hi_out = min(s for _, s in out["in_domain"]), max(s for _, s in out["off_topic"])
    out["separable"] = lo_in > hi_out
    out["suggested_ood_score"] = round((lo_in + hi_out) / 2, 3) if out["separable"] else None
    return out


# --------------------------------------------------------------------------- evidence and citations
def anchor_url(url: str, section: str) -> str:
    return f"{url}#{section.replace(' ', '_')}" if url and section and "#" not in url else url


def build_evidence(row: dict, facts: dict, p: TripProfile, dest: dict) -> list[dict]:
    """Every claim the explanation may make, each with a stable id, text and (where one exists) a source URL."""
    ev: list[dict] = []

    def add(kind, label, text, url="", **extra):
        ev.append({"id": f"E{len(ev) + 1}", "kind": kind, "label": label, "text": text, "url": url, **extra})

    if row.get("snippet"):
        sec = row.get("section") or ""
        add("guide", f"Wikivoyage: {dest['name']}" + (f" ({sec})" if sec else ""), row["snippet"][:300],
            anchor_url(row.get("source_url") or dest.get("source_url", ""), sec),
            fetched_at=row.get("fetched_at", ""), license=row.get("license", ""))
    ms = row.get("month_stats")
    if ms and p.month:
        years = (facts.get("climate") or {}).get("years", "2015-2024")
        add("climate", f"Open-Meteo climate normals {years}",
            f"In {MONTHS[p.month - 1]}, {dest['name']} averages {ms['temp_mean_c']}°C with about {ms['rainy_days']} rainy days "
            f"and {ms['rain_mm']} mm of rain", "https://open-meteo.com")
    est = row.get("est_trip_cost_usd")
    add("cost", "Catalog cost estimate",
        f"Mid-range cost is about ${dest['daily_usd']:.0f} per person per day (catalog estimate, flights excluded)"
        + (f", roughly ${est:,} for your trip" if est else ""))
    if row.get("fx_rate") and row.get("currency"):
        add("fx", "ECB reference rate", f"1 USD = {row['fx_rate']} {row['currency']}", "https://www.ecb.europa.eu")
    if p.interests:
        hit = sorted(set(dest["tags"]) & set(p.interests))
        add("match", "Catalog tags", f"Catalog tags: {', '.join(dest['tags'])}; you asked for {', '.join(p.interests)}"
            + (f" (matches: {', '.join(hit)})" if hit else " (no direct tag match)"))
    return ev


def template_explanation(row: dict, evidence: list[dict]) -> str:
    """Deterministic, fully cited explanation: used when the model is down or its answer fails verification."""
    by = {e["kind"]: e for e in evidence}
    parts = [f"{by[k]['text']} [{by[k]['id']}]." for k in ("climate", "cost", "match") if k in by][:3]
    return " ".join(parts) or f"{row['name']} matches your description [{evidence[0]['id']}]."


def _allowed_numbers(evidence: list[dict], p: TripProfile) -> list[float]:
    nums = [float(n.replace(",", "")) for e in evidence for n in NUM.findall(e["text"])]
    nums += [float(x) for x in (p.duration_days, p.budget_total_usd, p.travelers, p.month) if x]
    return nums


def verify_explanation(text: str, evidence: list[dict], p: TripProfile) -> tuple[str, bool, list[str]]:
    """Check an LLM explanation: citations must exist, every sentence must be cited, every number must come from the
    evidence (or the profile). Returns (clean_text, ok, issues); callers replace failures with the template."""
    ids = {e["id"] for e in evidence}
    issues: list[str] = []
    cited = CITE.findall(text)
    if any(c not in ids for c in cited):
        issues.append("unknown citation id")
    clean = CITE.sub(lambda m: m.group(0) if m.group(1) in ids else "", text).strip()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", clean) if s]
    if not sentences or any(not CITE.search(s) for s in sentences):
        issues.append("uncited sentence")
    allowed = _allowed_numbers(evidence, p)
    bad = [n for n in NUM.findall(CITE.sub("", clean))
           if not any(abs(float(n.replace(",", "")) - a) <= 0.51 for a in allowed)]
    if bad:
        issues.append(f"ungrounded numbers: {', '.join(bad[:4])}")
    return clean, not issues, issues
