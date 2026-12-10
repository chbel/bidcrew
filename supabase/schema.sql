-- BidCrew: company document chunks in Supabase (Postgres + pgvector).
-- Run once in the Supabase SQL editor (Dashboard > SQL Editor > New query > Run).

create extension if not exists vector;

create table if not exists public.doc_chunks (
  id           text primary key,          -- "<doc>#c<n>", used as the citation id
  doc          text not null,
  title        text,
  content      text not null,
  embedder     text not null,             -- embedding model name; one table can hold several
  embedding    vector(384) not null,
  content_hash text,
  updated_at   timestamptz not null default now()
);

create index if not exists doc_chunks_embedding_idx
  on public.doc_chunks using hnsw (embedding vector_cosine_ops);

-- Only the server (service role key) reads and writes this table.
alter table public.doc_chunks enable row level security;

create or replace function public.match_doc_chunks(
  query_embedding vector(384),
  match_count int default 8,
  filter_embedder text default null
)
returns table (id text, doc text, title text, content text, similarity float)
language sql stable
as $$
  select c.id, c.doc, c.title, c.content, 1 - (c.embedding <=> query_embedding) as similarity
  from public.doc_chunks c
  where filter_embedder is null or c.embedder = filter_embedder
  order by c.embedding <=> query_embedding
  limit match_count;
$$;
