# Optional Redis inspection cache

Redis is an optional acceleration layer. The inspection graph remains the source of truth.

## Install

From the `Source Codes/demo` directory:

```bash
pip install -r backend/requirements-redis.txt
```

Start Redis locally, then configure the demo `.env`:

```env
REDIS_URL=redis://localhost:6379/0
PCB_CACHE_TTL_SECONDS=3600
PCB_CACHE_MAX_VALUE_BYTES=8388608
PCB_MODEL_CACHE_VERSION=v1
```

If `REDIS_URL` is unset, the Python Redis package is missing, or Redis cannot be reached, caching is disabled and the existing inspection pipeline runs normally. For Vite, copy `src/.env.example` to `src/.env` and keep its `VITE_PCB_MODEL_CACHE_VERSION` equal to the backend `PCB_MODEL_CACHE_VERSION`.

## Cache behaviour

- Cache key includes the normalized RGB image bytes, image dimensions, confidence threshold and `PCB_MODEL_CACHE_VERSION`.
- Only completed inspection event streams are cached. Error and incomplete streams are not stored.
- Cached entries expire according to `PCB_CACHE_TTL_SECONDS`.
- Entries larger than `PCB_CACHE_MAX_VALUE_BYTES` are skipped rather than truncated.
- A Redis lock (10-minute lease) reduces duplicate work for concurrent identical requests; after a bounded wait, a waiting request retries lock acquisition and proceeds with a fresh inspection if needed.
- Cached completion events report the current cache retrieval duration and `cache_hit: true`.

## Frontend cache

The React detection view also keeps up to 10 completed results in browser memory for 10 minutes. Configure its version in `src/.env` using `VITE_PCB_MODEL_CACHE_VERSION`. Its key uses the exact file SHA-256, confidence threshold and `VITE_PCB_MODEL_CACHE_VERSION`. This cache is cleared on page refresh and does not replace the backend cache. If Web Crypto is unavailable, the frontend simply skips its local cache.

## Invalidation

Bump **both** `PCB_MODEL_CACHE_VERSION` and `VITE_PCB_MODEL_CACHE_VERSION` together whenever detector/anomaly checkpoints, preprocessing, or result semantics change. Restart the backend and rebuild/restart Vite after changing these values. Do not reuse a version across incompatible model configurations.

## Important limitations

- This caches the serialized streaming response, including image previews. Large responses may exceed the configured size limit and will simply not be cached.
- Redis is not durable storage and must not be treated as the authoritative inspection history.
- Redis failure never substitutes a cached or fabricated result; it falls back to a fresh inspection.
- The API loads the demo `.env` before creating the Redis client or calculating cache keys, so `REDIS_URL` and `PCB_MODEL_CACHE_VERSION` apply to the first request.
- Corrupt JSON and unserializable/invalid-Unicode payloads are skipped without disabling an otherwise healthy Redis connection.
- Do not expose Redis publicly. Use authentication and network restrictions in deployed environments.

## Tests

From the repository root:

```bash
cd src
npm test
cd ../"Source Codes/demo"
python -m pytest backend/tests/test_cache_service.py backend/tests/test_api_cache.py -q
```

The frontend tests use Node's built-in test runner; the backend tests use pytest and a fake Redis client, so they do not require a running Redis server.
