"""Deterministic offline stand-ins for the LLM and the tool servers (demo mode and tests).
They prove the plumbing works; they say nothing about real model quality."""
from __future__ import annotations

import json
import math
import re
import zlib

from pydantic import BaseModel

from .prompts import get_block
from .schemas import INTERESTS

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
TRAVEL_WORDS = ("trip", "travel", "visit", "holiday", "vacation", "destination", "beach", "go to", "plan", "where",
                "weekend", "honeymoon", "getaway", "tour", "explore", "budget", "days", "week")


def _toks(t: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", t.lower())


class FakeLLM:
    fake = True

    has_reranker = False

    def __init__(self, dim: int = 1024):
        self.dim = dim

    async def rerank(self, query, passages):
        q = set(_toks(query))
        return [len(q & set(_toks(p))) / (len(set(_toks(p))) ** 0.5 + 1) for p in passages]

    async def aclose(self): ...

    async def embed(self, texts, input_type="passage"):
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in _toks(t):
                v[zlib.crc32(tok.encode()) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out

    async def chat(self, messages, model=None, max_tokens=900, temperature=0.2) -> str:
        return json.dumps(self._answer(messages[0]["content"], messages[-1]["content"]))

    async def structured(self, system, user, model_cls: type[BaseModel], *, model=None, max_tokens=1200):
        return model_cls.model_validate(self._answer(system, user))

    # -- task handlers -------------------------------------------------------------
    def _answer(self, system: str, user: str) -> dict:
        if "TASK:guardrail" in system:
            msg = (get_block(user, "MESSAGE") or "").lower()
            ok = any(w in msg for w in TRAVEL_WORDS)
            return {"allowed": ok, "category": "ok" if ok else "off_topic",
                    "reason": "" if ok else "I can only help with choosing and planning trips."}
        if "TASK:understand" in system:
            return self._understand(user)
        if "TASK:expand" in system:
            prof = get_block(user, "PROFILE") or {}
            words = prof.get("interests") or ["travel"]
            return {"queries": [f"{w} destination with local character" for w in words[:3]] + ["relaxed atmosphere and good food"],
                    "hypothetical_guide": "A place known for " + ", ".join(words) + ". Visitors come for the " + " and the ".join(words)
                    + ", wander the old streets, eat well and stay a few days."}
        if "TASK:explain" in system:
            out = {}
            for f in get_block(user, "FACTS") or []:
                ev = {e["kind"]: e for e in f.get("evidence", [])}
                parts = [f"{ev[k]['text']} [{ev[k]['id']}]." for k in ("climate", "cost") if k in ev]
                out[f["id"]] = " ".join(parts) or f"{f['name']} matches your description [{f['evidence'][0]['id']}]."
            return {"explanations": out}
        if "TASK:itinerary" in system or "TASK:revise" in system:
            return self._itinerary(user)
        raise ValueError("FakeLLM: unknown task")

    def _understand(self, user: str) -> dict:
        msg = (get_block(user, "MESSAGE") or "")
        prev = get_block(user, "EXISTING_PROFILE") or {}
        fb = get_block(user, "FEEDBACK") or ""
        text = f"{msg} {fb}".lower()
        p = {"named_places": [], "origin": None, "month": None, "duration_days": None, "budget_total_usd": None, "travelers": 1,
             "interests": [], "vibe": msg[:200], "temp_min_c": 18.0, "temp_max_c": 28.0, "rain_tolerance": "medium",
             "avoid": []}
        p.update({k: v for k, v in prev.items() if v not in (None, [], "")})
        for i, m in enumerate(MONTHS, 1):
            if re.search(rf"\b{m}\b", text) or re.search(rf"\b{m[:3]}\b", text):
                p["month"] = i
        if (m := re.search(r"(\d+)\s*(?:days?|nights?)", text)):
            p["duration_days"] = int(m.group(1))
        elif (m := re.search(r"(\d+)\s*weeks?", text)):
            p["duration_days"] = int(m.group(1)) * 7
        elif "week" in text:
            p["duration_days"] = 7
        if (m := re.search(r"(?:\$|usd|under|budget(?: of)?|about|around)\s*\$?\s*(\d[\d,]{2,})", text)):
            p["budget_total_usd"] = float(m.group(1).replace(",", ""))
        if (m := re.search(r"(\d+)\s*(?:people|travell?ers|adults)", text)):
            p["travelers"] = int(m.group(1))
        if (m := re.search(r"\bfrom ([a-z ]{3,20}?)(?: in | for | with |,|\.|$)", text)):
            p["origin"] = m.group(1).strip().title()
        places = re.findall(r"(?:visit|to|in|see|explore)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)", msg)
        skip = {m.capitalize() for m in MONTHS} | {"I", "The", "A"}
        places = [x for x in places if x.split()[0] not in skip and x.lower() not in {m[:3] for m in MONTHS}]
        if places:
            p["named_places"] = sorted(set(p.get("named_places") or []) | set(places))
        found = [i for i in INTERESTS if i in text]
        p["interests"] = sorted(set(p["interests"]) | set(found))
        if any(w in text for w in ("warm", "hot", "sunny")):
            p["temp_min_c"], p["temp_max_c"] = 24.0, 33.0
        if any(w in text for w in ("cool", "mild", "cold")):
            p["temp_min_c"], p["temp_max_c"] = 8.0, 20.0
        if "dry" in text or "no rain" in text:
            p["rain_tolerance"] = "low"
        return p

    def _itinerary(self, user: str) -> dict:
        attractions = get_block(user, "ATTRACTIONS") or []
        days = int((get_block(user, "DAYS") or 3))
        names = [a["name"] if isinstance(a, dict) else a for a in attractions] or ["the old town"]
        out = []
        for d in range(1, days + 1):
            a, b = names[(d * 2 - 2) % len(names)], names[(d * 2 - 1) % len(names)]
            out.append({"day": d, "title": f"Day {d}: {a}", "morning": f"Visit {a}.", "afternoon": f"Explore around {b}.",
                        "evening": "Dinner at a local restaurant.", "places_used": [a, b] if a != b else [a]})
        prior = get_block(user, "CURRENT_ITINERARY")
        fb = get_block(user, "FEEDBACK")
        summary = f"{days}-day plan." + (f" Revised for: {fb}" if fb else "")
        if prior and fb:
            out = prior["days"]
        return {"summary": summary, "days": out, "packing": ["Comfortable shoes", "Light layers"],
                "tips": ["Book popular sights ahead."]}


# ---------------------------------------------------------------- fixture tool data
def fx_climate(lat: float, lon: float) -> dict:
    h = zlib.crc32(f"{lat:.1f},{lon:.1f}".encode())
    mean_year = 27.0 - 0.45 * abs(lat) + (h % 5) * 0.4
    amp = min(13.0, abs(lat) * 0.28)
    peak = 7 if lat >= 0 else 1
    months = []
    for m in range(1, 13):
        t = mean_year + amp * math.cos(2 * math.pi * (m - peak) / 12)
        wet = 0.5 + 0.5 * math.sin(2 * math.pi * (m + (h % 12)) / 12)
        months.append({"month": m, "temp_mean_c": round(t, 1), "temp_max_c": round(t + 5, 1),
                       "rain_mm": round(30 + 90 * wet), "rainy_days": round(4 + 11 * wet, 1),
                       "sunshine_h": round(5 + 4 * (1 - wet), 1)})
    return {"lat": lat, "lon": lon, "years": "2015-2024", "months": months, "source": "fixture"}


_COUNTRY = {"PT": ("EUR", "Euro", ["Portuguese"]), "ES": ("EUR", "Euro", ["Spanish"]), "IT": ("EUR", "Euro", ["Italian"]),
            "JP": ("JPY", "Japanese yen", ["Japanese"]), "TH": ("THB", "Thai baht", ["Thai"]),
            "ID": ("IDR", "Indonesian rupiah", ["Indonesian"]), "IN": ("INR", "Indian rupee", ["Hindi", "English"]),
            "US": ("USD", "United States dollar", ["English"]), "GB": ("GBP", "Pound sterling", ["English"])}


def fx_country(iso2: str) -> dict:
    c, n, langs = _COUNTRY.get(iso2.upper(), ("USD", "US dollar", ["English"]))
    return {"iso2": iso2.upper(), "currency_code": c, "currency_name": n, "languages": langs, "capital": "", "region": "",
            "source": "fixture"}


def fx_rate(base: str, quote: str) -> dict:
    r = {"USD": 1.0, "EUR": 0.92, "JPY": 150.0, "THB": 35.0, "IDR": 15600.0, "INR": 83.0, "GBP": 0.79}
    return {"base": base, "quote": quote, "rate": round(r.get(quote, 1.0) / r.get(base, 1.0), 4), "date": "fixture", "source": "fixture"}


_PLACES = ["Old Town Square", "Central Market", "Cathedral", "City Museum", "Riverside Promenade", "Botanical Garden",
           "Harbour Viewpoint", "Night Market", "Fortress Hill", "Art Gallery", "Spice Bazaar", "Lighthouse Point"]


def fx_attractions(lat: float, lon: float, limit: int = 12) -> dict:
    h = zlib.crc32(f"{lat:.1f},{lon:.1f}".encode()) % len(_PLACES)
    rot = _PLACES[h:] + _PLACES[:h]
    return {"places": [{"name": n, "kind": "attraction", "lat": lat, "lon": lon} for n in rot[:limit]], "source": "fixture"}


def fx_guide(title: str, tags: list[str]) -> dict:
    body = (f"{title} is a travel destination known for {', '.join(tags)}. " + " ".join(
        f"Visitors come for {t} and the local {t} scene." for t in tags))
    return {"title": title, "url": "https://en.wikivoyage.org/wiki/" + title.replace(" ", "_"),
            "extract": body * 6, "source": "fixture"}
