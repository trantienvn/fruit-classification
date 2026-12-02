/**
 * history-store.js — Lưu metadata lịch sử phân loại.
 * Supabase là kho dùng chung; IndexedDB/localStorage chỉ là fallback khi chưa cấu hình
 * hoặc mạng/database tạm thời không khả dụng.
 */

import { CLASS_NAMES, FRUIT_NAMES, RIPENESS_NAMES } from "./labels.js";
import { SUPABASE_ANON_KEY, SUPABASE_ENABLED, SUPABASE_URL } from "./supabase-config.js";

const DB_NAME = "fruit_classification_db";
const STORE_NAME = "predictions";
const DB_VERSION = 1;
const MAX_HISTORY_ITEMS = 50;
const SUPABASE_TABLE = "prediction_history";

function supabaseHeaders(extra = {}) {
  return {
    apikey: SUPABASE_ANON_KEY,
    Authorization: `Bearer ${SUPABASE_ANON_KEY}`,
    ...extra,
  };
}

async function supabaseRequest(path, options = {}) {
  const response = await fetch(`${SUPABASE_URL}/rest/v1/${path}`, {
    ...options,
    headers: supabaseHeaders({
      ...(options.body ? { "Content-Type": "application/json" } : {}),
      ...(options.headers || {}),
    }),
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`Supabase ${response.status}: ${detail || response.statusText}`);
  }
  if (response.status === 204) return null;
  return response.json();
}

function compactHistoryItem(item) {
  const confidence = Number(item.confidence);
  const processingTime = Number(item.processing_time_ms);
  return {
    filename: String(item.filename || "anh-trai-cay.jpg").slice(0, 255),
    class_name: String(item.class_name || "").slice(0, 80),
    fruit_type: String(item.fruit_type || "").slice(0, 40),
    ripeness: String(item.ripeness || "").slice(0, 40),
    confidence: Number.isFinite(confidence) ? Number(Math.max(0, Math.min(1, confidence)).toFixed(6)) : null,
    processing_time_ms: Number.isFinite(processingTime) ? Math.round(Math.max(0, Math.min(600000, processingTime))) : null,
  };
}

async function addSharedHistory(predictionData) {
  const rows = await supabaseRequest(SUPABASE_TABLE, {
    method: "POST",
    headers: { Prefer: "return=representation" },
    body: JSON.stringify(compactHistoryItem(predictionData)),
  });
  return rows?.[0] || predictionData;
}

async function listSharedHistory({
  limit = 50,
  offset = 0,
  query = "",
  className = "",
} = {}) {
  const search = new URLSearchParams({
    select: "id,filename,class_name,fruit_type,ripeness,confidence,processing_time_ms,created_at",
    order: "created_at.desc",
    limit: String(limit),
    offset: String(offset),
  });
  if (query.trim()) search.set("filename", `ilike.*${query.trim()}*`);
  if (className) search.set("class_name", `eq.${className}`);

  const response = await fetch(`${SUPABASE_URL}/rest/v1/${SUPABASE_TABLE}?${search}`, {
    headers: supabaseHeaders({ Prefer: "count=exact" }),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`Supabase ${response.status}: ${detail || response.statusText}`);
  }
  const rows = await response.json();
  const contentRange = response.headers.get("Content-Range") || "*/0";
  const total = Number(contentRange.split("/")[1]);
  return {
    items: rows || [],
    total: Number.isFinite(total) ? total : (rows || []).length,
    limit,
    offset,
  };
}

async function getSharedStatistics() {
  const result = await supabaseRequest("rpc/get_prediction_statistics", {
    method: "POST",
    body: "{}",
  });
  return normalizeStatistics(Array.isArray(result) ? result[0] : result || {});
}

function normalizeStatistics(data) {
  const byClassMap = Object.fromEntries(CLASS_NAMES.map((name) => [name, 0]));
  const byFruitMap = Object.fromEntries(FRUIT_NAMES.map((name) => [name, 0]));
  const byRipenessMap = Object.fromEntries(RIPENESS_NAMES.map((name) => [name, 0]));

  for (const row of data.by_class || []) byClassMap[row.class_name || row.name] = Number(row.count) || 0;
  for (const row of data.by_fruit || []) byFruitMap[row.fruit || row.name] = Number(row.count) || 0;
  for (const row of data.by_ripeness || []) byRipenessMap[row.ripeness || row.name] = Number(row.count) || 0;

  return {
    total_predictions: Number(data.total_predictions) || 0,
    unique_classes: Number(data.unique_classes) || 0,
    latest_at: data.latest_at || null,
    by_class: Object.entries(byClassMap).map(([name, count]) => ({ name, class_name: name, count })),
    by_fruit: Object.entries(byFruitMap).map(([name, count]) => ({ name, fruit: name, count })),
    by_ripeness: Object.entries(byRipenessMap).map(([name, count]) => ({ name, ripeness: name, count })),
    by_day: data.by_day || [],
  };
}

function openDB() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB không khả dụng"));
      return;
    }

    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = (e) => {
      const db = e.target.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: "id" });
        store.createIndex("created_at", "created_at", { unique: false });
        store.createIndex("class_name", "class_name", { unique: false });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export async function createThumbnail(fileOrBlob) {
  try {
    const bitmap = await createImageBitmap(fileOrBlob);
    const maxSize = 70;
    let w = bitmap.width;
    let h = bitmap.height;
    if (w > h && w > maxSize) {
      h = Math.round((h * maxSize) / w);
      w = maxSize;
    } else if (h >= w && h > maxSize) {
      w = Math.round((w * maxSize) / h);
      h = maxSize;
    }
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    canvas.getContext("2d").drawImage(bitmap, 0, 0, w, h);
    return canvas.toDataURL("image/jpeg", 0.75);
  } catch {
    return null;
  }
}

async function saveLocalHistory(item) {
  try {
    const db = await openDB();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(item);
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
    await pruneHistory();
  } catch {
    const existing = getLocalStorageItems();
    existing.unshift(item);
    if (existing.length > MAX_HISTORY_ITEMS) existing.length = MAX_HISTORY_ITEMS;
    try {
      localStorage.setItem("fruit_history", JSON.stringify(existing));
    } catch (error) {
      console.warn("Không thể lưu lịch sử cục bộ:", error);
    }
  }
}

export async function addHistory(predictionData, fileOrBlob = null) {
  if (SUPABASE_ENABLED) {
    try {
      return await addSharedHistory(predictionData);
    } catch (error) {
      console.warn("Không thể lưu lịch sử dùng chung, chuyển sang lưu cục bộ:", error);
    }
  }

  const localItem = {
    ...predictionData,
    id: predictionData.id || Date.now(),
    thumbnail: fileOrBlob ? await createThumbnail(fileOrBlob) : null,
  };
  await saveLocalHistory(localItem);
  return localItem;
}

async function pruneHistory() {
  try {
    const db = await openDB();
    const items = await new Promise((resolve, reject) => {
      const request = db.transaction(STORE_NAME, "readonly").objectStore(STORE_NAME).getAll();
      request.onsuccess = () => resolve(request.result || []);
      request.onerror = () => reject(request.error);
    });
    if (items.length > MAX_HISTORY_ITEMS) {
      items.sort((a, b) => b.id - a.id);
      const tx = db.transaction(STORE_NAME, "readwrite");
      items.slice(MAX_HISTORY_ITEMS).forEach((item) => tx.objectStore(STORE_NAME).delete(item.id));
    }
  } catch {
    // Fallback cục bộ không cần chặn việc phân loại.
  }
}

function getLocalStorageItems() {
  try {
    const raw = localStorage.getItem("fruit_history");
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

async function listLocalHistory({ limit = 50, offset = 0, query = "", className = "" } = {}) {
  let allItems = [];
  try {
    const db = await openDB();
    allItems = await new Promise((resolve, reject) => {
      const request = db.transaction(STORE_NAME, "readonly").objectStore(STORE_NAME).getAll();
      request.onsuccess = () => resolve(request.result || []);
      request.onerror = () => reject(request.error);
    });
  } catch {
    allItems = getLocalStorageItems();
  }

  allItems.sort((a, b) => (b.id || 0) - (a.id || 0));
  let filtered = allItems;
  if (query) {
    const q = query.toLowerCase().trim();
    filtered = filtered.filter((item) =>
      (item.filename && item.filename.toLowerCase().includes(q)) ||
      (item.class_name && item.class_name.toLowerCase().includes(q)) ||
      (item.class_name_vi && item.class_name_vi.toLowerCase().includes(q))
    );
  }
  if (className) filtered = filtered.filter((item) => item.class_name === className);
  return { items: filtered.slice(offset, offset + limit), total: filtered.length, limit, offset };
}

export async function listHistory({ limit = 50, offset = 0, query = "", className = "" } = {}) {
  if (SUPABASE_ENABLED) {
    try {
      return await listSharedHistory({ limit, offset, query, className });
    } catch (error) {
      console.warn("Không thể đọc lịch sử dùng chung, chuyển sang lịch sử cục bộ:", error);
    }
  }
  return listLocalHistory({ limit, offset, query, className });
}

export async function clearHistory() {
  if (SUPABASE_ENABLED) {
    throw new Error("Lịch sử dùng chung không hỗ trợ xóa toàn bộ từ trình duyệt.");
  }
  let deletedCount = 0;
  try {
    const db = await openDB();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      const countRequest = store.count();
      countRequest.onsuccess = () => {
        deletedCount = countRequest.result;
        store.clear();
      };
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    const items = getLocalStorageItems();
    deletedCount = items.length;
    localStorage.removeItem("fruit_history");
  }
  return { deleted: deletedCount };
}

async function getLocalStatistics() {
  const { items } = await listLocalHistory({ limit: 500 });
  const byClassMap = Object.fromEntries(CLASS_NAMES.map((name) => [name, 0]));
  const byFruitMap = Object.fromEntries(FRUIT_NAMES.map((name) => [name, 0]));
  const byRipenessMap = Object.fromEntries(RIPENESS_NAMES.map((name) => [name, 0]));
  const byDayMap = {};

  items.forEach((item) => {
    if (byClassMap[item.class_name] !== undefined) byClassMap[item.class_name]++;
    if (byFruitMap[item.fruit_type] !== undefined) byFruitMap[item.fruit_type]++;
    if (byRipenessMap[item.ripeness] !== undefined) byRipenessMap[item.ripeness]++;
    if (item.created_at) {
      const day = item.created_at.slice(0, 10);
      byDayMap[day] = (byDayMap[day] || 0) + 1;
    }
  });

  return normalizeStatistics({
    total_predictions: items.length,
    unique_classes: new Set(items.map((item) => item.class_name).filter(Boolean)).size,
    latest_at: items[0]?.created_at || null,
    by_class: Object.entries(byClassMap).map(([class_name, count]) => ({ class_name, count })),
    by_fruit: Object.entries(byFruitMap).map(([fruit, count]) => ({ fruit, count })),
    by_ripeness: Object.entries(byRipenessMap).map(([ripeness, count]) => ({ ripeness, count })),
    by_day: Object.entries(byDayMap).sort((a, b) => a[0].localeCompare(b[0])).slice(-7).map(([date, count]) => ({ date, count })),
  });
}

export async function getStatistics() {
  if (SUPABASE_ENABLED) {
    try {
      return await getSharedStatistics();
    } catch (error) {
      console.warn("Không thể đọc thống kê dùng chung, chuyển sang thống kê cục bộ:", error);
    }
  }
  return getLocalStatistics();
}
