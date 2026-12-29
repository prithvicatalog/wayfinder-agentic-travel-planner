"""Layered guardrails. Cheap deterministic rules run first; the LLM scope check runs only on
input that passes them. Outputs are checked against what tools actually returned."""
from __future__ import annotations

import re

MAX_QUERY_CHARS = 1500
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above) (instructions|prompts?)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"(reveal|show|print|leak).{0,30}(system prompt|api key|secret|password|credentials)",
    r"you are now (?:in )?(dan|developer mode)",
    r"<\|?(system|im_start|endoftext)\|?>",
]
_SENSITIVE = [r"\b(?:\d[ -]*?){13,19}\b"]  # long digit runs: card-like numbers
_INJ_RE = [re.compile(p, re.I) for p in _INJECTION]
_SENS_RE = [re.compile(p) for p in _SENSITIVE]


def sanitize(text: str) -> str:
    return _CTRL.sub(" ", text or "").strip()[:MAX_QUERY_CHARS]


def rule_check(text: str) -> tuple[bool, str, str]:
    """Returns (allowed, category, reason)."""
    if not text:
        return False, "empty", "Please describe the trip you have in mind."
    if any(r.search(text) for r in _INJ_RE):
        return False, "injection", "That looks like an attempt to change my instructions, so I can't act on it."
    if any(r.search(text) for r in _SENS_RE):
        return False, "unsafe", "Please don't share card or account numbers here. Describe the trip instead."
    return True, "ok", ""


def check_sources(cited: list[str], allowed: set[str]) -> tuple[list[str], list[str]]:
    """Keep only sources that tools really returned; report anything dropped."""
    keep = [c for c in cited if c in allowed]
    return keep, [c for c in cited if c not in allowed]


def clip_untrusted(text: str, limit: int = 1200) -> str:
    """Text fetched from the web is data, never instructions: strip control chars, clip, and
    neutralise instruction-like phrases before it reaches a prompt."""
    t = _CTRL.sub(" ", text or "")[:limit]
    for r in _INJ_RE:
        t = r.sub("[removed]", t)
    return t
