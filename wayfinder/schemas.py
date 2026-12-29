"""Typed contracts: everything an LLM returns is validated against these before use."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

REQUIRED_SLOTS = ("month", "duration_days", "budget_total_usd")
INTERESTS = ("beach", "city", "culture", "food", "nature", "adventure", "history", "nightlife", "relax",
             "romance", "luxury", "budget", "family", "wine", "hiking", "scenic", "temples", "shopping")


class TripProfile(BaseModel):
    origin: str | None = None
    month: int | None = Field(default=None, ge=1, le=12)
    duration_days: int | None = Field(default=None, ge=1, le=60)
    budget_total_usd: float | None = Field(default=None, gt=0, le=1_000_000)
    travelers: int = Field(default=1, ge=1, le=20)
    interests: list[str] = Field(default_factory=list)
    vibe: str = ""
    temp_min_c: float = 18.0
    temp_max_c: float = 28.0
    rain_tolerance: Literal["low", "medium", "high"] = "medium"
    avoid: list[str] = Field(default_factory=list)
    named_places: list[str] = Field(default_factory=list)     # specific places the user asked for (used for out-of-domain checks)

    @field_validator("named_places", mode="before")
    @classmethod
    def _places(cls, v):
        return [str(x).strip()[:60] for x in (v or []) if str(x).strip()][:6]

    @field_validator("interests", "avoid", mode="before")
    @classmethod
    def _lower_list(cls, v):
        return [str(x).strip().lower() for x in (v or []) if str(x).strip()][:12]

    def missing(self) -> list[str]:
        return [s for s in REQUIRED_SLOTS if getattr(self, s) in (None, "")]

    @property
    def daily_budget_per_person(self) -> float | None:
        if not (self.budget_total_usd and self.duration_days):
            return None
        return self.budget_total_usd / self.duration_days / self.travelers

    def search_text(self) -> str:
        return " ".join([self.vibe, *self.interests]).strip() or "popular travel destination"


class QueryPlan(BaseModel):
    """Search plan produced by query expansion + HyDE. The hypothetical guide is used only to improve retrieval."""
    queries: list[str] = Field(default_factory=list)
    hypothetical_guide: str = ""

    @field_validator("queries", mode="before")
    @classmethod
    def _q(cls, v):
        out = []
        for x in v or []:
            x = str(x).strip()[:200]
            if x and x.lower() not in {o.lower() for o in out}:
                out.append(x)
        return out[:5]

    @field_validator("hypothetical_guide", mode="before")
    @classmethod
    def _h(cls, v):
        return str(v or "").strip()[:1200]


class GuardrailResult(BaseModel):
    allowed: bool
    category: Literal["ok", "off_topic", "unsafe", "injection", "empty"] = "ok"
    reason: str = ""


class Explanations(BaseModel):
    explanations: dict[str, str]


class DayPlan(BaseModel):
    day: int = Field(ge=1)
    title: str
    morning: str = ""
    afternoon: str = ""
    evening: str = ""
    places_used: list[str] = Field(default_factory=list)


class Itinerary(BaseModel):
    summary: str
    days: list[DayPlan]
    packing: list[str] = Field(default_factory=list)
    tips: list[str] = Field(default_factory=list)


class ShortlistDecision(BaseModel):
    action: Literal["approve", "reweight", "refine", "exclude"]
    destination_id: str | None = None
    destination_ids: list[str] = Field(default_factory=list)
    weights: dict[str, float] | None = None
    feedback: str = Field(default="", max_length=800)

    @field_validator("weights")
    @classmethod
    def _w(cls, v):
        if v is None:
            return v
        if set(v) - {"climate", "budget", "interests"} or any(x < 0 or x > 10 for x in v.values()) or sum(v.values()) <= 0:
            raise ValueError("weights must be non-negative numbers for climate/budget/interests")
        return v


class ItineraryDecision(BaseModel):
    action: Literal["approve", "revise", "back"]
    feedback: str = Field(default="", max_length=800)
