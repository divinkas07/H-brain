-- Migration: Upgrade sermon_paragraphs.embedding from vector(384) to vector(768)
-- for Google Gemini Embedding API (gemini-embedding-001, outputDimensionality=768).
-- Preserves all sermon metadata and paragraph IDs.

set search_path = public, extensions;

drop index if exists public.sermon_paragraphs_embedding_hnsw_idx;

alter table public.sermon_paragraphs
  alter column embedding type vector(768);

create index if not exists sermon_paragraphs_embedding_hnsw_idx
  on public.sermon_paragraphs
  using hnsw (embedding vector_cosine_ops);

drop function if exists public.match_sermon_paragraphs(vector(384), float, int, text, text);

create or replace function public.match_sermon_paragraphs(
  query_embedding vector(768),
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

notify pgrst, 'reload schema';
