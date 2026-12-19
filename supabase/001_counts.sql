begin;
create schema if not exists fiqa_stats;
revoke all on schema fiqa_stats from public, anon, authenticated;
create table if not exists fiqa_stats.daily (
  day date not null, event text not null check (event in ('bm25','dense','hybrid','rerank')),
  uses bigint not null default 1, primary key (day,event)
);
alter table fiqa_stats.daily enable row level security;
revoke all on fiqa_stats.daily from public, anon, authenticated;
create or replace function public.fiqa_increment(kind text)
returns void language sql security definer set search_path = '' as $$
  insert into fiqa_stats.daily as d(day,event) values (current_date,kind)
  on conflict (day,event) do update set uses=d.uses+1;
  delete from fiqa_stats.daily where day < current_date - 90;
$$;
revoke execute on function public.fiqa_increment(text) from public, anon, authenticated;
grant execute on function public.fiqa_increment(text) to service_role;
commit;
