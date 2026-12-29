"""Build the destination knowledge base: Wikivoyage guide -> section-aware chunks -> metadata -> NVIDIA embeddings -> pgvector.

Every chunk is stored with its section, country, tags, price tier, source URL, licence, fetch time, content hash and the
embedding model used. That metadata powers filtered search, citations, and incremental re-ingest (unchanged chunks are
skipped, so re-running ingest is cheap and never re-embeds text it already holds)."""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timezone

from .db import load_seed
from .guardrails import clip_untrusted

log = logging.getLogger("wayfinder.ingest")
HEADING = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")
# Wikivoyage sections that rarely help match a traveller's *preferences* (logistics, safety boilerplate).
SKIP_SECTIONS = {"get in", "get around", "stay safe", "stay healthy", "cope", "go next", "connect", "respect", "learn", "work",
                 "contact", "talk", "sleep", "see also", "references", "external links"}


def split_sections(text: str) -> list[tuple[str, str]]:
    """Plain-text Wikivoyage ('== See ==' headings) -> [(section, text)]. Level-2 headings open a section."""
    cur, buf, out = "Overview", [], []
    for line in text.replace("\r", "").split("\n"):
        m = HEADING.match(line.strip())
        if m and len(m.group(1)) == 2:
            if buf:
                out.append((cur, "\n".join(buf)))
            cur, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    if buf:
        out.append((cur, "\n".join(buf)))
    return [(s, t) for s, t in out if t.strip()]


def chunk_text(text: str, size: int = 900, overlap: int = 120, max_chunks: int = 8) -> list[str]:
    paras = [p.strip() for p in text.replace("\r", "").split("\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 1 > size and cur:
            chunks.append(cur)
            cur = cur[-overlap:] + " " + p
        else:
            cur = (cur + " " + p).strip()
        while len(cur) > size * 1.5:          # very long paragraph: hard split
            chunks.append(cur[:size])
            cur = cur[size - overlap:]
    if cur:
        chunks.append(cur)
    return chunks[:max_chunks]


def chunk_sections(text: str, size: int = 900, overlap: int = 120, max_chunks: int = 12, per_section: int = 3) -> list[tuple[str, str]]:
    """Chunks never cross a section boundary; logistics sections are skipped; each section is capped for variety."""
    sections = split_sections(text)
    if len(sections) == 1:                       # no headings found (format differs): behave like plain chunking, full budget
        per_section = max_chunks
    out: list[tuple[str, str]] = []
    for section, body in sections:
        if section.lower() in SKIP_SECTIONS:
            continue
        out += [(section, c) for c in chunk_text(body, size, overlap, per_section)]
    return out[:max_chunks]


async def ingest(deps, limit: int | None = None, progress=lambda msg: None, force: bool = False) -> dict:
    seed = load_seed()[:limit] if limit else load_seed()
    await deps.repo.upsert_destinations(seed)
    model = "fake" if getattr(deps.llm, "fake", False) else deps.settings.embed_model
    stats = {"destinations": len(seed), "chunks": 0, "embedded": 0, "skipped": 0, "removed": 0, "guide_fallbacks": [], "unsectioned": []}
    for i, d in enumerate(seed, 1):
        try:
            g = await deps.hub.call("travel_guide", title=d["wikivoyage_title"], max_chars=12000)
            text, url, lic = g["extract"], g.get("url", d["source_url"]), "CC BY-SA 4.0"
        except Exception as e:  # noqa: BLE001  keep going: one missing guide must not stop the batch
            log.warning("no guide for %s (%s); using catalog blurb", d["name"], e)
            stats["guide_fallbacks"].append(d["id"])
            text, url, lic = f"{d['name']}, {d['country']}. Known for {', '.join(d['tags'])}.", d["source_url"], "catalog"
        if len(split_sections(text)) <= 1 and lic != "catalog":
            stats["unsectioned"].append(d["id"])       # guide had no '== Heading ==' lines: section metadata is just 'Overview'
        pieces = chunk_sections(text) or [("Overview", f"{d['name']}, {d['country']}. Known for {', '.join(d['tags'])}.")]
        existing = {} if force else await deps.repo.chunk_hashes(d["id"])
        now = datetime.now(timezone.utc).isoformat()
        records, to_embed = [], []
        for j, (section, chunk) in enumerate(pieces):
            clean = clip_untrusted(chunk, 1500)
            embed_text = f"{d['name']}, {d['country']} - {section}: {clean}"     # contextual header improves retrieval
            h = hashlib.sha256("|".join([embed_text, model, ",".join(d["tags"]), str(d["daily_usd"])]).encode()).hexdigest()
            if existing.get(j) == (h, model):
                stats["skipped"] += 1
                continue
            records.append({"idx": j, "text": clean, "source_url": url, "section": section, "country": d["country"],
                            "iso2": d["iso2"], "tags": d["tags"], "daily_usd": d["daily_usd"], "content_hash": h,
                            "embedding_model": model, "fetched_at": now, "license": lic, "chunk_total": len(pieces),
                            "metadata": {"title": d["wikivoyage_title"], "lang": "en", "chars": len(clean)}})
            to_embed.append(embed_text)
        if records:
            for r, e in zip(records, await deps.llm.embed(to_embed, "passage")):
                r["embedding"] = e
            await deps.repo.put_chunks(d["id"], records)
            stats["embedded"] += len(records)
        stale = [k for k in existing if k >= len(pieces)]
        if stale:
            await deps.repo.delete_chunks_from(d["id"], len(pieces))
            stats["removed"] += len(stale)
        stats["chunks"] += len(pieces)
        progress(f"[{i}/{len(seed)}] {d['name']}: {len(records)} embedded, {len(pieces) - len(records)} unchanged")
    return stats
