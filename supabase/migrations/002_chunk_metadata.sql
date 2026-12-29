-- Chunk metadata for filtered retrieval, citations and incremental re-embedding. Idempotent: safe to re-run.
-- `python -m wayfinder.cli db-init` applies every migration in this folder, in order.

alter table wf_chunks add column if not exists section text not null default '';          -- e.g. 'See', 'Eat'
alter table wf_chunks add column if not exists country text not null default '';
alter table wf_chunks add column if not exists iso2 text not null default '';
alter table wf_chunks add column if not exists tags text[] not null default '{}';
alter table wf_chunks add column if not exists daily_usd numeric;                          -- denormalised for SQL-side budget filters
alter table wf_chunks add column if not exists content_hash text not null default '';      -- skip re-embedding unchanged text
alter table wf_chunks add column if not exists embedding_model text not null default '';
alter table wf_chunks add column if not exists fetched_at timestamptz;
alter table wf_chunks add column if not exists license text not null default '';
alter table wf_chunks add column if not exists chunk_total int;
alter table wf_chunks add column if not exists metadata jsonb not null default '{}'::jsonb;
create index if not exists wf_chunks_tags_gin on wf_chunks using gin (tags);
create index if not exists wf_chunks_iso2 on wf_chunks (iso2);

-- Upsert with all metadata. The vector crosses the wire as text and is cast here (no client search_path dependency).
create or replace function wf_put_chunk_v2(p jsonb) returns void
language sql set search_path = public, extensions as $$
  insert into wf_chunks (dest_id, chunk_idx, text, embedding, source_url, section, country, iso2, tags, daily_usd,
                         content_hash, embedding_model, fetched_at, license, chunk_total, metadata)
  values (p->>'dest_id', (p->>'chunk_idx')::int, p->>'text', (p->>'embedding')::vector,
          coalesce(p->>'source_url', ''), coalesce(p->>'section', ''), coalesce(p->>'country', ''), coalesce(p->>'iso2', ''),
          coalesce(array(select jsonb_array_elements_text(p->'tags')), '{}'),
          nullif(p->>'daily_usd', '')::numeric, coalesce(p->>'content_hash', ''), coalesce(p->>'embedding_model', ''),
          nullif(p->>'fetched_at', '')::timestamptz, coalesce(p->>'license', ''), nullif(p->>'chunk_total', '')::int,
          coalesce(p->'metadata', '{}'::jsonb))
  on conflict (dest_id, chunk_idx) do update set
    text = excluded.text, embedding = excluded.embedding, source_url = excluded.source_url, section = excluded.section,
    country = excluded.country, iso2 = excluded.iso2, tags = excluded.tags, daily_usd = excluded.daily_usd,
    content_hash = excluded.content_hash, embedding_model = excluded.embedding_model, fetched_at = excluded.fetched_at,
    license = excluded.license, chunk_total = excluded.chunk_total, metadata = excluded.metadata;
$$;

-- Chunk-level similarity search with metadata filters applied INSIDE the query (before the LIMIT), so filtered
-- searches never come back short. Returns the metadata needed for citations.
create or replace function wf_search_chunks(
  p_query text, p_k int, p_exclude text[] default '{}', p_max_daily numeric default null,
  p_any_tags text[] default null, p_sections text[] default null)
returns table (dest_id text, chunk_idx int, score double precision, text text, section text, source_url text,
               fetched_at timestamptz, license text, country text, tags text[], daily_usd numeric)
language sql stable set search_path = public, extensions as $$
  select c.dest_id, c.chunk_idx, (1 - (c.embedding <=> p_query::vector))::double precision, c.text, c.section,
         c.source_url, c.fetched_at, c.license, c.country, c.tags, c.daily_usd
  from wf_chunks c
  where not (c.dest_id = any(p_exclude))
    and (p_max_daily is null or c.daily_usd is null or c.daily_usd <= p_max_daily)
    and (p_any_tags is null or c.tags && p_any_tags)
    and (p_sections is null or c.section = any(p_sections))
  order by c.embedding <=> p_query::vector
  limit p_k;
$$;
