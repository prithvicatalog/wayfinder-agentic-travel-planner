import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from wayfinder.config import Settings  # noqa: E402
from wayfinder.db import MemoryRepo  # noqa: E402
from wayfinder.fakes import FakeLLM  # noqa: E402
from wayfinder.graph import Deps, build_graph  # noqa: E402
from wayfinder.ingest import ingest  # noqa: E402
from wayfinder.llm import LLMError  # noqa: E402
from wayfinder.runner import config_for, stream_events  # noqa: E402
from wayfinder.tools import FixtureHub  # noqa: E402


class FlakyLLM(FakeLLM):
    """Fails the first N structured calls whose system prompt contains `task`."""

    def __init__(self, task: str = "", fails: int = 0, always: bool = False):
        super().__init__()
        self.task, self.fails, self.always = task, fails, always

    async def structured(self, system, user, model_cls, **kw):
        if self.task and self.task in system and (self.always or self.fails > 0):
            self.fails -= 1
            raise LLMError("simulated model outage")
        return await super().structured(system, user, model_cls, **kw)


@pytest.fixture()
async def deps():
    d = Deps(Settings(offline=True), MemoryRepo(), FakeLLM(), FixtureHub())
    await ingest(d)
    return d


@pytest.fixture()
def make_graph():
    def _make(d, saver=None):
        return build_graph(d, saver or InMemorySaver())
    return _make


async def last(graph, cfg, payload):
    return [e async for e in stream_events(graph, cfg, payload)][-1]


async def start(d, graph, query, owner="u-test-0001"):
    tid = await d.repo.create_trip(owner)
    cfg = config_for(tid)
    return tid, cfg, await last(graph, cfg, {"trip_id": tid, "user_query": query})

QUERY = "Plan a week in October from Mumbai, budget $3000, I love beaches and food"
