const CACHE_TTL_MS = 10 * 60 * 1000;
const MAX_CACHE_ENTRIES = 10;
const inspectionCache = new Map();
const MODEL_CACHE_VERSION = import.meta.env?.VITE_PCB_MODEL_CACHE_VERSION || 'v1';

export async function createInspectionCacheKey(file, threshold) {
  if (!file || !globalThis.crypto?.subtle) return null;

  try {
    const bytes = await file.arrayBuffer();
    const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
    const hash = Array.from(new Uint8Array(digest), (value) =>
      value.toString(16).padStart(2, '0')
    ).join('');

    return `pcb-inspection:${MODEL_CACHE_VERSION}:${hash}:threshold=${Number(threshold).toFixed(2)}`;
  } catch {
    return null;
  }
}

export function getCachedInspection(key) {
  if (!key) return null;
  const entry = inspectionCache.get(key);
  if (!entry) return null;

  if (Date.now() - entry.createdAt > CACHE_TTL_MS) {
    inspectionCache.delete(key);
    return null;
  }

  inspectionCache.delete(key);
  inspectionCache.set(key, entry);
  return structuredClone(entry.result);
}

export function setCachedInspection(key, result) {
  if (!key || !result?.final_report) return;

  inspectionCache.delete(key);
  inspectionCache.set(key, {
    createdAt: Date.now(),
    result: structuredClone(result),
  });

  while (inspectionCache.size > MAX_CACHE_ENTRIES) {
    inspectionCache.delete(inspectionCache.keys().next().value);
  }
}
