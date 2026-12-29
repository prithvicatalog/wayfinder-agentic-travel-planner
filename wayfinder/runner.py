"""Glue between the graph and any front end: streamed events plus a compact state snapshot."""
from __future__ import annotations

from typing import Any, AsyncIterator

VIEW_KEYS = ("status", "blocked", "profile", "weights", "excluded", "selected_id", "itinerary", "sources",
             "plan_version", "notice", "refinements", "revisions", "clarifications")


def config_for(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 80}


async def view(graph, cfg) -> dict:
    snap = await graph.aget_state(cfg)
    vals = snap.values or {}
    pending = next((i.value for t in snap.tasks for i in t.interrupts), None)
    out = {k: vals.get(k) for k in VIEW_KEYS}
    out.update(pending=pending, next=list(snap.next), failed=bool(snap.next and pending is None))
    return out


async def stream_events(graph, cfg, payload: Any) -> AsyncIterator[dict]:
    """payload: an input dict (first run), Command(resume=...) (human decision) or None (retry from checkpoint)."""
    async for mode, data in graph.astream(payload, cfg, stream_mode=["updates", "custom"]):
        if mode == "custom":
            yield data
    yield {"type": "snapshot", **await view(graph, cfg)}
