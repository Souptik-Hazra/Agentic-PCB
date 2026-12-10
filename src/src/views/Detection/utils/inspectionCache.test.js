import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createInspectionCacheKey,
  getCachedInspection,
  setCachedInspection,
} from './inspectionCache.js';

test('inspection cache key changes with image bytes and threshold', async () => {
  const imageA = new Blob(['pcb-image-a']);
  const imageB = new Blob(['pcb-image-b']);
  const keyA = await createInspectionCacheKey(imageA, 0.6);
  const keyB = await createInspectionCacheKey(imageB, 0.6);
  const keyThreshold = await createInspectionCacheKey(imageA, 0.7);

  if (keyA === null) return;
  assert.notEqual(keyA, keyB);
  assert.notEqual(keyA, keyThreshold);
});

test('only completed results are cached and values are copied', () => {
  const key = 'inspection-test-key';
  const incomplete = { agent_findings: {} };
  setCachedInspection(key, incomplete);
  assert.equal(getCachedInspection(key), null);

  const result = { final_report: { status: 'review' }, detections: [] };
  setCachedInspection(key, result);
  const cached = getCachedInspection(key);
  assert.deepEqual(cached, result);
  cached.final_report.status = 'changed';
  assert.equal(getCachedInspection(key).final_report.status, 'review');
});

test('expired entries are treated as cache misses', () => {
  const key = 'inspection-expiry-test';
  const originalNow = Date.now;
  let now = 1000;
  Date.now = () => now;

  try {
    setCachedInspection(key, { final_report: { status: 'complete' } });
    now += 10 * 60 * 1000 + 1;
    assert.equal(getCachedInspection(key), null);
  } finally {
    Date.now = originalNow;
  }
});

test('cache evicts least-recently-used entries above its limit', () => {
  for (let index = 0; index < 11; index += 1) {
    setCachedInspection(`lru-${index}`, { final_report: { index } });
  }

  assert.equal(getCachedInspection('lru-0'), null);
  assert.deepEqual(getCachedInspection('lru-10'), { final_report: { index: 10 } });
});

test('uncloneable values are ignored without throwing', () => {
  const key = 'uncloneable-result';
  const circular = { final_report: {} };
  circular.final_report.self = circular;
  assert.doesNotThrow(() => setCachedInspection(key, circular));
  assert.equal(getCachedInspection(key), null);
});
