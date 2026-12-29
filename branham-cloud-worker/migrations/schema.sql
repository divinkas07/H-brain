-- Branham Cloud Ingestion Worker - Supabase PostgreSQL + pgvector Schema
-- Compatible with Supabase Postgres 15+ and pgvector

-- 1. Extensions
create extension if not exists vector with schema extensions;

-- 2. Updated-at trigger helper
create or replace function public.set_updated_at()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

-- 3. Sermons table
create table if not exists public.sermons (
  id bigint generated always as identity primary key,
  sermon_code text not null unique,
  title text,
  preaching_date date,
  preaching_location text,
  pdf_filename text,
  source_url text,
  source_pdf_url text,
  content_hash text,
  language text not null default 'en',
  ingestion_status text not null default 'discovered'
    check (ingestion_status in (
      'discovered',
      'pending',
      'processing',
      'completed',
      'failed',
      'requires_ocr',
      'permission_required'
    )),
  total_pages integer not null default 0 check (total_pages >= 0),
  total_paragraphs integer not null default 0 check (total_paragraphs >= 0),
  retry_count integer not null default 0 check (retry_count >= 0),
  last_error text,
  processing_time_ms integer check (processing_time_ms is null or processing_time_ms >= 0),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists sermons_ingestion_status_idx
  on public.sermons (ingestion_status);

create index if not exists sermons_language_idx
  on public.sermons (language);

drop trigger if exists sermons_set_updated_at on public.sermons;
create trigger sermons_set_updated_at
  before update on public.sermons
  for each row
  execute function public.set_updated_at();

-- 4. Sermon paragraphs table (768 dimensions for gemini-embedding-001)
create table if not exists public.sermon_paragraphs (
  id bigint generated always as identity primary key,
  sermon_id bigint not null references public.sermons(id) on delete cascade,
  page_number integer not null check (page_number >= 1),
  paragraph_number integer not null check (paragraph_number >= 1),
  paragraph_text text not null,
  embedding extensions.vector(768),
  embedding_768 extensions.vector(768) not null,
  embedding_model text not null default '@cf/baai/bge-base-en-v1.5',
  created_at timestamptz not null default now(),
  unique (sermon_id, page_number, paragraph_number)
);

-- Foreign key index (Postgres does not auto-index FKs)
create index if not exists sermon_paragraphs_sermon_id_idx
  on public.sermon_paragraphs (sermon_id);

-- HNSW index for cosine similarity search
create index if not exists sermon_paragraphs_embedding_768_hnsw_idx
  on public.sermon_paragraphs
  using hnsw (embedding_768 extensions.vector_cosine_ops);

-- 5. Row Level Security (RLS)
-- Note: service_role bypasses RLS. Frontend clients using anon/authenticated
-- can read indexed sermons & paragraphs, never write.
alter table public.sermons enable row level security;
alter table public.sermon_paragraphs enable row level security;

drop policy if exists "Allow public read access on sermons" on public.sermons;
create policy "Allow public read access on sermons"
  on public.sermons
  for select
  to anon, authenticated
  using (true);

drop policy if exists "Allow public read access on sermon_paragraphs" on public.sermon_paragraphs;
create policy "Allow public read access on sermon_paragraphs"
  on public.sermon_paragraphs
  for select
  to anon, authenticated
  using (true);

-- 6. Semantic search RPC
create or replace function public.match_sermon_paragraphs_768(
  query_embedding extensions.vector(768),
  match_threshold float default 0.5,
  match_count int default 10,
  filter_language text default null,
  filter_sermon_code text default null,
  filter_embedding_model text default null
)
returns table (
  id bigint,
  sermon_id bigint,
  sermon_code text,
  title text,
  preaching_date date,
  preaching_location text,
  page_number integer,
  paragraph_number integer,
  paragraph_text text,
  language text,
  similarity float
)
language plpgsql
stable
set search_path = public, extensions
as $$
begin
  perform set_config('hnsw.ef_search', '64', true);

  return query
  select
    sp.id,
    sp.sermon_id,
    s.sermon_code,
    s.title,
    s.preaching_date,
    s.preaching_location,
    sp.page_number,
    sp.paragraph_number,
    sp.paragraph_text,
    s.language,
    1 - (sp.embedding_768 <=> query_embedding) as similarity
  from public.sermon_paragraphs sp
  inner join public.sermons s on s.id = sp.sermon_id
  where (filter_language is null or s.language = filter_language)
    and (filter_sermon_code is null or s.sermon_code = filter_sermon_code)
    and (filter_embedding_model is null or sp.embedding_model = filter_embedding_model)
    and sp.embedding_768 is not null
    and 1 - (sp.embedding_768 <=> query_embedding) > match_threshold
  order by sp.embedding_768 <=> query_embedding
  limit greatest(1, least(match_count, 100));
end;
$$;
