"""Streamlit front end for Wayfinder. It drives the same LangGraph graph as the FastAPI app."""
import asyncio
import logging
import os
import sys
import threading
import time
import uuid

import streamlit as st

# Streamlit secrets become environment variables before Wayfinder reads its settings.
try:
    for k, v in st.secrets.items():
        os.environ[k] = str(v)
except FileNotFoundError:
    pass  # local run: .env is used

from langgraph.types import Command  # noqa: E402

from wayfinder.cli import make_deps  # noqa: E402
from wayfinder.config import load_settings  # noqa: E402
from wayfinder.graph import build_graph  # noqa: E402
from wayfinder.runner import config_for, view  # noqa: E402

st.set_page_config(page_title="Wayfinder", page_icon="🧭")


@st.cache_resource(show_spinner="Starting Wayfinder...")
def backend():
    """One event loop in a background thread, shared by all sessions, so database connections stay usable."""
    loop = asyncio.SelectorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()

    async def start():
        s = load_settings()
        deps = await make_deps(s)
        if s.memory_db:
            raise RuntimeError("Set DATABASE_URL in the app's secrets.")
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        pool = AsyncConnectionPool(s.database_url, min_size=1, max_size=4, open=False, timeout=30,
                                   check=AsyncConnectionPool.check_connection, max_idle=120,
                                   kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row})
        await pool.open(wait=True, timeout=30)
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
        await deps.llm.embed(["warm up"], "query")  # load the model now, not during the first search
        return deps, build_graph(deps, saver)

    deps, graph = asyncio.run_coroutine_threadsafe(start(), loop).result(900)  # first start downloads the model
    return loop, deps, graph


def wait(coro):
    return asyncio.run_coroutine_threadsafe(coro, loop).result(600)


def run(payload):
    """Start a step in the background. A page rerun cannot cancel it or start it twice."""
    if "job" not in st.session_state:
        step = asyncio.wait_for(graph.ainvoke(payload, config_for(st.session_state.tid)), 600)
        st.session_state.job = asyncio.run_coroutine_threadsafe(step, loop)
        st.session_state.started = time.time()
    st.rerun()


def finish_job():
    """Wait for the running step, then redraw with its result."""
    job = st.session_state.get("job")
    if job is None:
        return
    status = st.empty()
    while not job.done():
        status.info(f"Working on it... {int(time.time() - st.session_state.started)}s. Please wait, no need to click again.")
        time.sleep(1)
    del st.session_state.job
    if e := job.exception():
        logging.getLogger("wayfinder.streamlit").error("step failed", exc_info=e)
        st.session_state.error = f"{type(e).__name__}: {e}"[:300]
    st.rerun()


def decide(**decision):
    run(Command(resume=decision))


loop, deps, graph = backend()  # also loads .env for local runs
password = os.environ.get("WF_APP_PASSWORD", "")
if not password:
    st.error("Set WF_APP_PASSWORD in the app's secrets (or .env).")
    st.stop()
if not st.session_state.get("ok"):
    if st.text_input("Password", type="password") != password:
        st.stop()
    st.session_state.ok = True
    st.rerun()

st.title("🧭 Wayfinder")
st.session_state.setdefault("tid", None)
finish_job()
if st.session_state.tid and st.button("New trip"):
    st.session_state.tid = None
    st.rerun()
if err := st.session_state.pop("error", None):
    st.error(f"The step failed: {err}")

if not st.session_state.tid:
    query = st.text_area("Describe your trip", max_chars=1500)
    if st.button("Find places", type="primary") and len(query.strip()) >= 3:
        st.session_state.tid = wait(deps.repo.create_trip(f"streamlit-{uuid.uuid4().hex}", query[:80]))
        run({"trip_id": st.session_state.tid, "user_query": query})
    st.stop()

state = wait(view(graph, config_for(st.session_state.tid)))
pending = state["pending"]
if state.get("blocked"):
    st.warning(state.get("notice") or "I can only help with trip planning.")
if not pending:
    if state["failed"] and st.button("Retry"):
        run(None)
    if not state["failed"]:
        if state.get("notice"):
            st.info(state["notice"])
        if state.get("itinerary"):
            st.json(state["itinerary"])
    st.stop()

if pending.get("notice"):
    st.info(pending["notice"])
kind = pending["type"]
if kind == "clarify":
    with st.form("clarify"):
        months = ["January", "February", "March", "April", "May", "June", "July", "August",
                  "September", "October", "November", "December"]
        answers = {}
        for q in pending["questions"]:
            field, label = q["field"], q["question"]
            if field == "month":  # the graph needs numbers, not words like "March"
                picked = st.selectbox(label, months, index=None)
                answers[field] = months.index(picked) + 1 if picked else None
            elif field == "duration_days":
                answers[field] = st.number_input(label, min_value=1, max_value=60, value=None, step=1)
            else:
                answers[field] = st.number_input(label, min_value=1, value=None, step=50)
        extra = st.text_input("Anything else?")
        if st.form_submit_button("Continue"):
            decide(**answers, text=extra)
elif kind == "review_shortlist":
    if not pending["ranked"]:
        st.warning("No matching places. Change your request below.")
    for r in pending["ranked"]:
        with st.container(border=True):
            st.subheader(f"{r.get('name', r['id'])}, {r.get('country', '')}")
            st.write(r["explanation"])
            if st.button("Plan this trip", key=r["id"]):
                decide(action="approve", destination_id=r["id"])
    change = st.text_input("Adjust the search", placeholder="cooler weather, fewer crowds")
    if st.button("Search again") and change:
        decide(action="refine", feedback=change)
elif kind == "review_itinerary":
    plan = pending["itinerary"] or {}
    st.write(plan.get("summary", ""))
    for d in plan.get("days", []):
        with st.expander(f"Day {d['day']}: {d['title']}", expanded=d["day"] == 1):
            for part in ("morning", "afternoon", "evening"):
                if d.get(part):
                    st.markdown(f"**{part.title()}:** {d[part]}")
    if plan.get("estimated_cost_usd"):
        st.metric("Estimated cost (USD)", plan["estimated_cost_usd"])
        st.caption(plan.get("cost_note", ""))
    change = st.text_input("Change something")
    a, b, c = st.columns(3)
    if a.button("Approve", type="primary"):
        decide(action="approve")
    if b.button("Revise") and change:
        decide(action="revise", feedback=change)
    if c.button("Back to places"):
        decide(action="back")
