-- Idempotent alignment / repair migration for Branham Cloud Ingestion Worker
-- Safe to run on an existing Supabase database where `public.sermons` or
-- `public.sermon_paragraphs` may already exist with an older/partial schema.

-- 1. Extensions & search_path (supports pgvector installed in either `public` or `extensions`)
create extension if not exists vector with schema extensions;
set search_path = public, extensions;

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

-- 3. Ensure `public.sermons` exists and has every column required by SermonRepository
create table if not exists public.sermons (
  id bigint generated always as identity primary key,
  sermon_code text not null unique
);

alter table public.sermons
  add column if not exists id bigint generated always as identity,
  add column if not exists sermon_code text,
  add column if not exists title text,
  add column if not exists preaching_date date,
  add column if not exists preaching_location text,
  add column if not exists pdf_filename text,
  add column if not exists source_url text,
  add column if not exists source_pdf_url text,
  add column if not exists content_hash text,
  add column if not exists language text not null default 'en',
  add column if not exists ingestion_status text not null default 'discovered',
  add column if not exists total_pages integer not null default 0,
  add column if not exists total_paragraphs integer not null default 0,
  add column if not exists retry_count integer not null default 0,
  add column if not exists last_error text,
  add column if not exists processing_time_ms integer,
  add column if not exists created_at timestamptz not null default now(),
  add column if not exists updated_at timestamptz not null default now();

-- Ensure unique index on id (required for FK references) and sermon_code (required for upsert)
create unique index if not exists sermons_id_uidx
  on public.sermons (id);

create unique index if not exists sermons_sermon_code_uidx
  on public.sermons (sermon_code);

-- Relax NOT NULL constraints on any legacy columns in `public.sermons` not managed by the worker
do $$
declare
  rec record;
  v_is_pk boolean;
begin
  for rec in
    select c.column_name, c.data_type
    from information_schema.columns c
    where c.table_schema = 'public'
      and c.table_name = 'sermons'
      and c.is_nullable = 'NO'
      and c.column_name not in (
        'id',
        'sermon_code',
        'language',
        'ingestion_status',
        'total_pages',
        'total_paragraphs',
        'retry_count',
        'created_at',
        'updated_at'
      )
  loop
    select exists (
      select 1
      from pg_constraint con
      join pg_attribute att
        on att.attrelid = con.conrelid
       and att.attnum = any(con.conkey)
      where con.conrelid = 'public.sermons'::regclass
        and con.contype = 'p'
        and att.attname = rec.column_name
    ) into v_is_pk;

    if not v_is_pk then
      execute format('alter table public.sermons alter column %I drop not null', rec.column_name);
    elsif rec.data_type = 'uuid' then
      execute format('alter table public.sermons alter column %I set default gen_random_uuid()', rec.column_name);
    elsif rec.data_type in ('text', 'character varying') then
      execute format('alter table public.sermons alter column %I set default gen_random_uuid()::text', rec.column_name);
    end if;
  end loop;
end $$;

-- Ensure check constraint on ingestion_status
do $$
begin
  if not exists (
    select 1
    from pg_constraint
    where conname = 'sermons_ingestion_status_check'
      and conrelid = 'public.sermons'::regclass
  ) then
    alter table public.sermons
      add constraint sermons_ingestion_status_check
      check (ingestion_status in (
        'discovered',
        'pending',
        'processing',
        'completed',
        'failed',
        'requires_ocr',
        'permission_required'
      ));
  end if;
end $$;

create index if not exists sermons_ingestion_status_idx
  on public.sermons (ingestion_status);

create index if not exists sermons_language_idx
  on public.sermons (language);

drop trigger if exists sermons_set_updated_at on public.sermons;
create trigger sermons_set_updated_at
  before update on public.sermons
  for each row
  execute function public.set_updated_at();

-- 4. Ensure `public.sermon_paragraphs` exists and matches ParagraphRepository
create table if not exists public.sermon_paragraphs (
  id bigint generated always as identity primary key,
  sermon_id bigint not null references public.sermons(id) on delete cascade,
  page_number integer not null check (page_number >= 1),
  paragraph_number integer not null check (paragraph_number >= 1),
  paragraph_text text not null,
  embedding vector(384) not null,
  created_at timestamptz not null default now(),
  unique (sermon_id, page_number, paragraph_number)
);

-- Ensure unique index for PostgREST upsert (on_conflict="sermon_id,page_number,paragraph_number")
create unique index if not exists sermon_paragraphs_sermon_page_para_uidx
  on public.sermon_paragraphs (sermon_id, page_number, paragraph_number);

create index if not exists sermon_paragraphs_sermon_id_idx
  on public.sermon_paragraphs (sermon_id);

create index if not exists sermon_paragraphs_embedding_hnsw_idx
  on public.sermon_paragraphs
  using hnsw (embedding vector_cosine_ops);

-- 5. Row Level Security (RLS)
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
create or replace function public.match_sermon_paragraphs(
  query_embedding vector(384),
  match_threshold float default 0.5,
  match_count int default 10,
  filter_language text default null,
  filter_sermon_code text default null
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
    1 - (sp.embedding <=> query_embedding) as similarity
  from public.sermon_paragraphs sp
  inner join public.sermons s on s.id = sp.sermon_id
  where (filter_language is null or s.language = filter_language)
    and (filter_sermon_code is null or s.sermon_code = filter_sermon_code)
    and 1 - (sp.embedding <=> query_embedding) > match_threshold
  order by sp.embedding <=> query_embedding
  limit greatest(1, least(match_count, 100));
end;
$$;

-- 7. Reload PostgREST schema cache so Supabase API sees new columns immediately
notify pgrst, 'reload schema';
