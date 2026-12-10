from backend.services.cache_service import CacheService


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.expirations = {}
        self.eval_calls = []

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value, ex=None, nx=False):
        if nx and key in self.values:
            return False
        self.values[key] = value
        self.expirations[key] = ex
        return True

    def delete(self, key):
        return self.values.pop(key, None) is not None

    def eval(self, script, key_count, key, token):
        self.eval_calls.append((key, token))
        if self.values.get(key) == token:
            del self.values[key]
            return 1
        return 0


def make_cache(max_bytes=1024):
    cache = CacheService.__new__(CacheService)
    cache.ttl_seconds = 60
    cache.max_value_bytes = max_bytes
    cache.client = FakeRedis()
    return cache


def test_json_round_trip_and_ttl():
    cache = make_cache()
    assert cache.set_json("result", {"status": "complete"})
    assert cache.get_json("result") == {"status": "complete"}
    assert cache.client.expirations["result"] == 60


def test_oversized_result_is_not_cached():
    cache = make_cache(max_bytes=8)
    assert not cache.set_json("large", {"payload": "too large"})
    assert cache.get_json("large") is None
    assert cache.enabled


def test_unserializable_result_is_skipped_without_disabling_redis():
    cache = make_cache()
    assert not cache.set_json("bad", {"value": object()})
    assert cache.enabled
    assert cache.set_json("good", {"ok": True})


def test_invalid_unicode_is_skipped_without_disabling_redis():
    cache = make_cache()
    assert not cache.set_json("surrogate", {"text": "\\ud800"})
    assert cache.enabled
    assert cache.set_json("healthy", {"ok": True})


def test_malformed_json_is_removed_and_treated_as_a_miss():
    cache = make_cache()
    cache.client.values["corrupt"] = "{not-json"
    assert cache.get_json("corrupt") is None
    assert "corrupt" not in cache.client.values
    assert cache.enabled
    assert cache.set_json("healthy", {"ok": True})


def test_lock_is_exclusive_and_owner_releases_it():
    cache = make_cache()
    token = cache.acquire_lock("inspection", lease_seconds=30)
    assert token
    assert cache.acquire_lock("inspection", lease_seconds=30) is None

    cache.release_lock("inspection", "not-the-owner")
    assert cache.acquire_lock("inspection", lease_seconds=30) is None

    cache.release_lock("inspection", token)
    assert cache.acquire_lock("inspection", lease_seconds=30)


def test_redis_read_failure_disables_cache():
    cache = make_cache()

    def fail(_key):
        raise ConnectionError("Redis unavailable")

    cache.client.get = fail
    assert cache.get_json("missing") is None
    assert not cache.enabled
    assert not cache.set_json("later", {"ok": True})


def test_redis_write_failure_disables_cache():
    cache = make_cache()

    def fail(*_args, **_kwargs):
        raise ConnectionError("Redis unavailable")

    cache.client.set = fail
    assert not cache.set_json("result", {"ok": True})
    assert not cache.enabled


def test_wait_returns_immediately_when_cache_is_disabled():
    cache = make_cache()
    cache.client = None
    assert cache.wait_for_json("missing", timeout_seconds=0.1) is None
