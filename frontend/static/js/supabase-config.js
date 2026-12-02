/**
 * Cấu hình Supabase công khai cho frontend tĩnh.
 * Chỉ dùng anon/publishable key; tuyệt đối không đặt service_role key ở đây.
 */
export const SUPABASE_URL = "https://jsqoarobmywfwyltjghe.supabase.co";
export const SUPABASE_ANON_KEY = "sb_publishable_L4WZQe9JhyddDGaV-dAzew_mqhkSm2p";

export const SUPABASE_ENABLED = Boolean(
  SUPABASE_URL &&
  SUPABASE_ANON_KEY &&
  !SUPABASE_URL.includes("YOUR_PROJECT") &&
  !SUPABASE_ANON_KEY.includes("YOUR_")
);
