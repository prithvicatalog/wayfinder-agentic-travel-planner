"""NVIDIA NIM client (chat + embeddings) with rate limiting, retries, usage metering and
validated structured output (parse -> validate -> one repair attempt)."""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import random
import re
import threading
import time
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .config import Settings

log = logging.getLogger("wayfinder.llm")
T = TypeVar("T", bound=BaseModel)
usage_ctx: contextvars.ContextVar = contextvars.ContextVar("wf_usage", default=None)
_THINK = re.compile(r"<think>.*?</think>", re.S)


class LLMError(RuntimeError):
    pass


class LLMOutputError(LLMError):
    pass


def track(prompt: int = 0, completion: int = 0, calls: int = 1) -> None:
    u = usage_ctx.get()
    if u is not None:
        u["prompt"] += prompt
        u["completion"] += completion
        u["calls"] += calls


def extract_json(text: str) -> dict:
    text = _THINK.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        raise ValueError("no JSON object found")
    return json.loads(text[s : e + 1])


class _Limiter:
    def __init__(self, rpm: int):
        self.interval, self._next, self._lock = (60.0 / rpm if rpm > 0 else 0.0), 0.0, asyncio.Lock()

    async def acquire(self):
        if not self.interval:
            return
        async with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        if wait:
            await asyncio.sleep(wait)


class NvidiaLLM:
    fake = False

    def __init__(self, s: Settings):
        self.s = s
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(s.llm_timeout_s, connect=10.0),
                                      headers={"Authorization": f"Bearer {s.nvidia_api_key}"})
        self.limiter = _Limiter(s.rpm)
        self._local = None                      # in-process embedding model, loaded on first use
        self._local_lock = threading.Lock()

    async def aclose(self):
        await self.http.aclose()

    async def _post(self, path: str, payload: dict, retries: int = 5) -> dict:
        return await self._post_url(f"{self.s.nvidia_base_url}{path}", payload, retries)

    async def _post_url(self, url: str, payload: dict, retries: int = 5) -> dict:
        last = ""
        for attempt in range(retries):
            await self.limiter.acquire()
            delay = min(30.0, 2.0**attempt + random.random())
            try:
                r = await self.http.post(url, json=payload)
            except httpx.TransportError as e:
                last = f"transport: {e}"
            else:
                if r.status_code == 200:
                    return r.json()
                last = f"{r.status_code}: {r.text[:300]}"
                if r.status_code not in (408, 429, 500, 502, 503, 504):
                    raise LLMError(last)
                ra = r.headers.get("retry-after")
                if ra and ra.replace(".", "", 1).isdigit():
                    delay = max(delay, float(ra))
            log.warning("NVIDIA retry %d/%d (%s)", attempt + 1, retries, last)
            await asyncio.sleep(delay)
        raise LLMError(f"giving up: {last}")

    async def chat(self, messages: list[dict], model: str | None = None, max_tokens: int = 900,
                   temperature: float = 0.2) -> str:
        d = await self._post("/chat/completions", {"model": model or self.s.llm_model, "messages": messages,
                                                   "temperature": temperature, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}})
        u = d.get("usage", {})
        track(u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
        return _THINK.sub("", d["choices"][0]["message"].get("content") or "").strip()

    def _embed_local(self, texts: list[str], input_type: str) -> list[list[float]]:
        with self._local_lock:
            if self._local is None:
                from sentence_transformers import SentenceTransformer

                log.info("loading %s (first run downloads it)", self.s.embed_model)
                self._local = SentenceTransformer(self.s.embed_model, truncate_dim=self.s.embed_dimensions or None, model_kwargs={"dtype": "float32"})
            # Qwen uses an instruction prompt for queries only; passages are embedded as they are.
            kwargs = ({"prompt": "Represent this sentence for searching relevant passages: "} if "mxbai" in self.s.embed_model else {"prompt_name": "query"}) if input_type == "query" else {}
            return self._local.encode(texts, batch_size=8, normalize_embeddings=True, **kwargs).tolist()

    async def embed(self, texts: list[str], input_type: str = "passage") -> list[list[float]]:
        if self.s.embed_model.startswith(("Qwen/", "mixedbread-ai/")):
            try:
                return await asyncio.to_thread(self._embed_local, texts, input_type)
            except Exception as e:
                raise LLMError(f"local embedding failed: {type(e).__name__}: {e}") from e
        out: list[list[float]] = []
        for i in range(0, len(texts), 32):
            payload = {"model": self.s.embed_model, "input": texts[i : i + 32], "input_type": input_type,
                       "encoding_format": "float", "truncate": "END"}
            if self.s.embed_dimensions:
                payload["dimensions"] = self.s.embed_dimensions
            d = await self._post("/embeddings", payload)
            track(d.get("usage", {}).get("total_tokens", 0), 0)
            out += [r["embedding"] for r in sorted(d["data"], key=lambda r: r["index"])]
        return out

    @property
    def has_reranker(self) -> bool:
        return bool(self.s.rerank_url and self.s.rerank_model)

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        """Relevance score per passage (input order). Needs WF_RERANK_URL + WF_RERANK_MODEL."""
        d = await self._post_url(self.s.rerank_url, {"model": self.s.rerank_model, "query": {"text": query},
                                                      "passages": [{"text": x} for x in passages], "truncate": "END"})
        scores = [float("-inf")] * len(passages)
        for r in d["rankings"]:
            scores[r["index"]] = float(r["logit"])
        return scores

    async def structured(self, system: str, user: str, model_cls: type[T], *, model: str | None = None,
                         max_tokens: int = 1200) -> T:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = await self.chat(msgs, model=model, max_tokens=max_tokens, temperature=0.1)
        for attempt in (0, 1):
            try:
                return model_cls.model_validate(extract_json(text))
            except (ValueError, ValidationError) as e:
                if attempt:
                    raise LLMOutputError(f"invalid {model_cls.__name__}: {str(e)[:300]}") from e
                msgs += [{"role": "assistant", "content": text},
                         {"role": "user", "content": f"Your reply was invalid ({str(e)[:400]}). Reply again with ONLY the "
                                                     "corrected JSON object, no commentary."}]
                text = await self.chat(msgs, model=model, max_tokens=max_tokens, temperature=0.0)
        raise LLMOutputError("unreachable")
