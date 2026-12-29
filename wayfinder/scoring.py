"""Deterministic, explainable scoring. No LLM is involved in ranking: the model only explains it."""
from __future__ import annotations

from .schemas import TripProfile

DEFAULT_WEIGHTS = {"climate": 0.35, "budget": 0.30, "interests": 0.35}


def normalize_weights(w: dict[str, float] | None) -> dict[str, float]:
    w = {k: float((w or {}).get(k, DEFAULT_WEIGHTS[k])) for k in DEFAULT_WEIGHTS}
    s = sum(w.values())
    return {k: v / s for k, v in w.items()} if s > 0 else dict(DEFAULT_WEIGHTS)


def month_stats(normals: dict | None, month: int) -> dict | None:
    for m in (normals or {}).get("months", []):
        if m.get("month") == month:
            return m
    return None


def climate_score(stats: dict | None, p: TripProfile) -> float | None:
    if not stats:
        return None
    t = stats["temp_mean_c"]
    dist = max(p.temp_min_c - t, t - p.temp_max_c, 0.0)
    temp = max(0.0, 1.0 - dist / 12.0)
    rainy = stats.get("rainy_days", 10)
    tolerated = {"low": 6, "medium": 11, "high": 17}[p.rain_tolerance]
    rain = 1.0 if rainy <= tolerated else max(0.0, 1.0 - (rainy - tolerated) / 12.0)
    return round(0.7 * temp + 0.3 * rain, 4)


def budget_score(daily_cost: float, daily_budget: float | None) -> float | None:
    if not daily_budget:
        return None
    if daily_cost <= daily_budget * 0.8:
        return 1.0
    return round(max(0.0, 1.0 - (daily_cost - daily_budget * 0.8) / (daily_budget * 0.8)), 4)


def interest_score(tags: list[str], interests: list[str], semantic: float) -> float:
    sem = max(0.0, min(1.0, semantic))
    if not interests:
        return round(sem, 4)
    overlap = len(set(tags) & set(interests)) / len(set(interests))
    return round(0.6 * overlap + 0.4 * sem, 4)


def score_destination(dest: dict, facts: dict, p: TripProfile, semantic: float, weights: dict[str, float]) -> dict:
    """Missing data scores neutral (0.5) and is reported in `gaps`, never silently ignored."""
    w, gaps = normalize_weights(weights), []
    stats = month_stats(facts.get("climate"), p.month) if p.month else None
    c = climate_score(stats, p)
    b = budget_score(dest["daily_usd"], p.daily_budget_per_person)
    i = interest_score(dest.get("tags", []), p.interests, semantic)
    if c is None:
        gaps.append("climate data unavailable")
    if b is None:
        gaps.append("budget not set")
    parts = {"climate": 0.5 if c is None else c, "budget": 0.5 if b is None else b, "interests": i}
    total = sum(w[k] * parts[k] for k in parts)
    days, n = p.duration_days or 0, p.travelers
    return {"total": round(total, 4), "parts": parts, "weights": w, "gaps": gaps, "month_stats": stats,
            "est_trip_cost_usd": round(dest["daily_usd"] * days * n) if days else None}
