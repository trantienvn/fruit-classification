-- Chạy một lần trong Supabase SQL Editor.
-- Dữ liệu chỉ là metadata nhỏ; không lưu ảnh, thumbnail hoặc xác suất đầy đủ.

create table if not exists public.prediction_history (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  filename varchar(255) not null default 'anh-trai-cay.jpg',
  class_name varchar(80) not null,
  fruit_type varchar(40) not null,
  ripeness varchar(40) not null,
  confidence real,
  processing_time_ms integer,
  constraint prediction_history_class_name_check check (
    class_name in (
      'cam-chin', 'cam-chua-chin', 'cam-hong',
      'chuoi-chin', 'chuoi-chua-chin', 'chuoi-hong',
      'xoai-chin', 'xoai-chua-chin', 'xoai-hong'
    )
  ),
  constraint prediction_history_confidence_check check (
    confidence is null or confidence between 0 and 1
  ),
  constraint prediction_history_processing_time_check check (
    processing_time_ms is null or processing_time_ms between 0 and 600000
  )
);

create index if not exists prediction_history_created_at_idx
  on public.prediction_history (created_at desc);
create index if not exists prediction_history_class_name_idx
  on public.prediction_history (class_name);

alter table public.prediction_history enable row level security;

-- Lịch sử là dữ liệu dùng chung: ai cũng được xem và thêm, không được sửa/xóa.
drop policy if exists "Public can read prediction history" on public.prediction_history;
create policy "Public can read prediction history"
  on public.prediction_history for select
  to anon, authenticated
  using (true);

drop policy if exists "Public can add prediction history" on public.prediction_history;
create policy "Public can add prediction history"
  on public.prediction_history for insert
  to anon, authenticated
  with check (true);

revoke update, delete on public.prediction_history from anon, authenticated;
grant select, insert on public.prediction_history to anon, authenticated;

create or replace function public.get_prediction_statistics()
returns jsonb
language sql
stable
security invoker
set search_path = public
as $$
  select jsonb_build_object(
    'total_predictions', (select count(*) from public.prediction_history),
    'unique_classes', (select count(distinct class_name) from public.prediction_history),
    'latest_at', (select max(created_at) from public.prediction_history),
    'by_class', coalesce((
      select jsonb_agg(jsonb_build_object('class_name', class_name, 'count', count) order by class_name)
      from (
        select class_name, count(*)::integer as count
        from public.prediction_history
        group by class_name
      ) grouped_classes
    ), '[]'::jsonb),
    'by_fruit', coalesce((
      select jsonb_agg(jsonb_build_object('fruit', fruit_type, 'count', count) order by fruit_type)
      from (
        select fruit_type, count(*)::integer as count
        from public.prediction_history
        group by fruit_type
      ) grouped_fruits
    ), '[]'::jsonb),
    'by_ripeness', coalesce((
      select jsonb_agg(jsonb_build_object('ripeness', ripeness, 'count', count) order by ripeness)
      from (
        select ripeness, count(*)::integer as count
        from public.prediction_history
        group by ripeness
      ) grouped_ripeness
    ), '[]'::jsonb),
    'by_day', coalesce((
      select jsonb_agg(jsonb_build_object('date', date, 'count', count) order by date)
      from (
        select (created_at at time zone 'utc')::date::text as date, count(*)::integer as count
        from public.prediction_history
        where created_at >= now() - interval '6 days'
        group by 1
      ) grouped_days
    ), '[]'::jsonb)
  );
$$;

grant execute on function public.get_prediction_statistics() to anon, authenticated;
