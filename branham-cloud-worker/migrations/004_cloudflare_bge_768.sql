-- Add a parallel Cloudflare BGE vector column. Never cast MiniLM/Gemini vectors:
-- vector values from another model are not semantically compatible. Existing rows
-- remain available in embedding until the controlled 768D reindex fills this column.
begin;

alter table public.sermon_paragraphs
  add column if not exists embedding_768 extensions.vector(768),
  add column if not exists embedding_model text;

-- New writes go to embedding_768; preserve existing vectors but allow that
-- legacy column to be empty for newly inserted paragraphs.
alter table public.sermon_paragraphs alter column embedding drop not null;

create index if not exists sermon_paragraphs_embedding_768_hnsw_idx
  on public.sermon_paragraphs using hnsw (embedding_768 extensions.vector_cosine_ops)
  where embedding_768 is not null;

drop function if exists public.match_sermon_paragraphs_768(extensions.vector, float, int, text, text);
create function public.match_sermon_paragraphs_768(
  query_embedding extensions.vector(768),
  match_threshold float default 0.5,
  match_count int default 10,
  filter_language text default null,
  filter_sermon_code text default null,
  filter_embedding_model text default null
)
returns table (
  id bigint, sermon_id bigint, sermon_code text, title text,
  preaching_date date, preaching_location text, page_number integer,
  paragraph_number integer, paragraph_text text, language text, similarity float
)
language plpgsql stable
set search_path = public, extensions
as $$
begin
  perform set_config('hnsw.ef_search', '64', true);
  return query
  select sp.id, sp.sermon_id, s.sermon_code, s.title, s.preaching_date,
         s.preaching_location, sp.page_number, sp.paragraph_number,
         sp.paragraph_text, s.language,
         1 - (sp.embedding_768 <=> query_embedding) as similarity
  from public.sermon_paragraphs sp
  join public.sermons s on s.id = sp.sermon_id
  where sp.embedding_768 is not null
    and (filter_language is null or s.language = filter_language)
    and (filter_sermon_code is null or s.sermon_code = filter_sermon_code)
    and (filter_embedding_model is null or sp.embedding_model = filter_embedding_model)
    and 1 - (sp.embedding_768 <=> query_embedding) > match_threshold
  order by sp.embedding_768 <=> query_embedding
  limit greatest(1, least(match_count, 100));
end;
$$;

notify pgrst, 'reload schema';
commit;
