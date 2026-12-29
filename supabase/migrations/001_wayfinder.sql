-- Wayfinder schema. Run with `python -m wayfinder.cli db-init` or paste into the Supabase SQL editor.
-- Embedding dimension 1024 must match the embedding model (`wayfinder doctor` checks this).

create schema if not exists extensions;
create extension if not exists vector with schema extensions;

create table if not exists wf_destinations (
  id text primary key,
  name text not null,
  country text not null,
  iso2 text not null,
  lat double precision not null,
  lon double precision not null,
  tags text[] not null default '{}',
  daily_usd numeric not null,           -- editorial mid-range cost per person per day (lodging+food+local transport)
  blurb text not null default '',
  wikivoyage_title text not null,
  source_url text not null default '',
  updated_at timestamptz not null default now()
);

create table if not exists wf_chunks (
  dest_id text not null references wf_destinations(id) on delete cascade,
  chunk_idx int not null,
  text text not null,
  embedding extensions.vector(1024) not null,
  source_url text not null default '',
  primary key (dest_id, chunk_idx)
);
create index if not exists wf_chunks_hnsw on wf_chunks using hnsw (embedding extensions.vector_cosine_ops);

create table if not exists wf_tool_cache (
  key text primary key,
  value jsonb not null,
  expires_at timestamptz not null
);
create index if not exists wf_tool_cache_exp on wf_tool_cache (expires_at);

create table if not exists wf_trips (
  id uuid primary key default gen_random_uuid(),
  owner text not null,
  title text not null default '',
  status text not null default 'created',
  profile jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists wf_trips_owner on wf_trips (owner, updated_at desc);

create table if not exists wf_plans (
  trip_id uuid not null references wf_trips(id) on delete cascade,
  version int not null,
  destination_id text not null,
  itinerary jsonb not null,
  sources jsonb not null default '[]'::jsonb,
  approved boolean not null default false,
  created_at timestamptz not null default now(),
  primary key (trip_id, version)
);

-- Audit trail: every node run and every human decision (HITL) is recorded.
create table if not exists wf_events (
  id bigint generated always as identity primary key,
  trip_id uuid references wf_trips(id) on delete cascade,
  ts timestamptz not null default now(),
  node text not null,
  kind text not null,                    -- node | decision | error
  duration_ms int,
  tokens int,
  payload jsonb not null default '{}'::jsonb
);
create index if not exists wf_events_trip on wf_events (trip_id, ts);

-- Vectors cross the wire as text and are cast here, so clients never depend on search_path.
create or replace function wf_put_chunk(p_dest text, p_idx int, p_text text, p_emb text, p_src text)
returns void language sql set search_path = public, extensions as $$
  insert into wf_chunks (dest_id, chunk_idx, text, embedding, source_url)
  values (p_dest, p_idx, p_text, p_emb::vector, p_src)
  on conflict (dest_id, chunk_idx) do update
    set text = excluded.text, embedding = excluded.embedding, source_url = excluded.source_url;
$$;

-- Best-matching chunk per destination, ranked by similarity.
create or replace function wf_match_destinations(p_query text, p_k int, p_exclude text[] default '{}')
returns table (dest_id text, score double precision, snippet text)
language sql stable set search_path = public, extensions as $$
  select * from (
    select distinct on (c.dest_id) c.dest_id, (1 - (c.embedding <=> p_query::vector))::double precision as score, c.text as snippet
    from wf_chunks c
    where not (c.dest_id = any(p_exclude))
    order by c.dest_id, c.embedding <=> p_query::vector
  ) t order by score desc limit p_k;
$$;

-- Security: the API uses a server-side connection only. RLS on, no policies: PostgREST/anon cannot read anything.
alter table wf_destinations enable row level security;
alter table wf_chunks       enable row level security;
alter table wf_tool_cache   enable row level security;
alter table wf_trips        enable row level security;
alter table wf_plans        enable row level security;
alter table wf_events       enable row level security;
