# Retrieval quality and answer trust

This document explains what each retrieval/trust feature does, how it is tested, how to measure it, and where
GraphRAG and Self-RAG would (and would not) help. **Nothing here has been measured against real NVIDIA models yet**:
the tests prove the mechanics (with fake models and real Postgres); `python -m wayfinder.cli eval` is how you prove
the value on your own data. Do not quote an improvement until you have run it.

## What was added

| Feature | Problem it solves | How it works | Switch |
|---|---|---|---|
| **Query expansion** | One phrasing misses relevant chunks | One LLM call writes 3-4 alternative queries (activities, atmosphere, food, scenery). Each is searched; the result lists are fused with reciprocal rank fusion (RRF). Falls back to rule-based synonyms if the model fails | `WF_QUERY_EXPANSION` |
| **HyDE** (hypothetical document embeddings) | Short wishes ("somewhere peaceful") share no words with guide text | The same LLM call writes a 90-130 word imaginary guide excerpt that names no places; it is embedded **as a passage** and searched document-to-document. It is never shown to anyone and never used as evidence | `WF_HYDE` |
| **Node post-processing** | Raw nearest neighbours are noisy and repetitive | Metadata filter (budget ceiling, excluded places) → similarity floor → section boost (food interest boosts "Eat" chunks) → optional reranker → per-country diversity cap on the final five. Every drop is recorded with a reason and shown in the UI | `WF_MAX_PER_COUNTRY`, `WF_MIN_SCORE`, `WF_RERANK_*` |
| **Out-of-domain checks** | Systems that answer everything confidently | (1) named places not in the catalog are called out instead of silently substituted; (2) flight/hotel/visa requests are flagged as unsupported; (3) optional similarity thresholds mark requests *weak* or *out of domain* (empty shortlist plus guidance); (4) generation is checked (below) | `WF_MIN_SCORE`, `WF_OOD_SCORE` |
| **Metadata at embedding time** | Can't filter, cite or refresh what you can't describe | Every chunk stores section, country, iso2, tags, price, source URL, licence, fetch time, content hash and embedding model. Filters run **inside** the SQL query (before the LIMIT), and unchanged chunks are never re-embedded | `ingest --force` to re-embed all |
| **Citations** | Fluent text with no accountability | Each destination gets numbered evidence (guide excerpt with section anchor, climate, cost, FX, tag match). The model must cite `[E#]` after every sentence. Output is **verified**: unknown ids are stripped, every sentence must cite, every number must appear in the evidence or profile. Failures are replaced by a deterministic cited template, and the UI shows which one you are reading | always on |

### Calibrating the out-of-domain thresholds
Cosine scores differ per embedding model, so the thresholds ship **off**. Run `python -m wayfinder.cli doctor`: after
ingest it prints the best score for three in-domain and three off-topic probe queries and, if they separate,
suggests a `WF_OOD_SCORE`. If the scores overlap, leave it off: a threshold there would reject real requests.

### Measuring the features
```bash
python -m wayfinder.cli ingest          # needs the knowledge base
python -m wayfinder.cli eval            # hit@1, recall@5, MRR for baseline | +expansion | +HyDE | both
```
The bundled golden set (`wayfinder/data/golden_queries.json`, 14 queries) has **editorial** relevance labels written by
the author of this code. Replace them with your own judgements, and add queries that matter to your users, before
drawing conclusions. A feature that does not improve these numbers on your data should be switched off: each one
costs an LLM call or an extra embedding call per search.

## What the verification does and does not guarantee
It guarantees structure and numbers: every sentence cites real evidence, and no figure appears that is not in the
evidence. It does **not** prove a cited sentence is a faithful reading of its evidence (a model can cite correctly
and still overstate). Closing that gap needs an LLM judge or human review; see Self-RAG below.

## Would GraphRAG help?
GraphRAG extracts entities and relations from a corpus, builds a graph, and summarises communities so the system can
answer multi-hop and corpus-wide questions ("which regions combine X and Y?").

- **Today's workload is mostly single-hop:** match a preference description to one destination's profile, then
  rank with structured scores. Hybrid retrieval plus metadata filters covers this; a graph adds cost (LLM extraction
  and community summaries over every guide) without an obvious gain.
- **Where a graph would genuinely help:** multi-city trips ("Lisbon then Porto, 3 hours apart"), "places like X",
  and region-level questions. The relations needed (nearby, same country, shared tags) are already computable from
  coordinates and the catalog.
- **Recommendation:** do not adopt GraphRAG now. If multi-city planning becomes a goal, add a *light relational
  graph* in Postgres (an edges table: `nearby_to` with distance, `same_country`, `shares_tag`) and measure it on
  multi-hop golden queries first. Full GraphRAG only pays off with far larger, more relational corpora.

## Would Self-RAG help?
Self-RAG (the paper) trains a model to emit reflection tokens that decide *when* to retrieve and to critique its
own relevance, support and usefulness. That needs a fine-tuned model, which hosted NIM endpoints do not offer. The
*pattern* is available as agentic loops: a retrieval grader, a hallucination grader, an answer grader, with retries.

- **Already covered deterministically:** retrieval is always needed here; relevance is gated by similarity and
  metadata; faithfulness of numbers and citations is checked in code; failures degrade to a safe template. These
  are cheaper, repeatable and unit-testable, unlike an LLM grader that has its own error rate.
- **Where an LLM grader would add value:** semantic faithfulness (the gap above) and relevance of borderline
  chunks. Each grader adds latency and a call per destination, and graders can be wrong in both directions.
- **Recommendation:** keep the deterministic checks in the request path. Add an **offline** LLM-judge faithfulness
  score over a sample of generated explanations (a quality dashboard, not a gate). Consider one *corrective retry*
  (rewrite the query once) only when the out-of-domain check reports "weak"; the query expansion already does most of
  that work.

## Known limits
- Query expansion and HyDE depend on the model's quality; with a weak model they can add noise, which is why they
  are switchable and measurable.
- Section metadata assumes Wikivoyage plain text with `== Heading ==` lines. `ingest` reports any guide where no
  headings were found (`unsectioned`); those are chunked without section labels.
- Wikipedia/Wikivoyage text is CC BY-SA: citations link to the source and show the licence.
- The numeric check allows numbers from the evidence and the trip profile; a coincidentally matching number passes.
