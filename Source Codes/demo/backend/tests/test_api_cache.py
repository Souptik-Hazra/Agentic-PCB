import asyncio
import io

import numpy as np
from fastapi import UploadFile

import api


class FakeCache:
    def __init__(self, cached=None, enabled=True, waited=None):
        self.cached = cached
        self.enabled = enabled
        self.waited = waited
        self.saved = None
        self.released = []

    def get_json(self, _key):
        return self.cached

    def acquire_lock(self, _key):
        return "owner-token" if self.enabled and self.cached is None and self.waited is None else None

    def wait_for_json(self, _key, timeout_seconds=120.0):
        return self.waited

    def set_json(self, _key, value):
        self.saved = value
        return self.enabled

    def release_lock(self, key, token):
        self.released.append((key, token))


class FakeGraph:
    def __init__(self):
        self.calls = 0

    def stream(self, _state, stream_mode="updates"):
        self.calls += 1
        yield {
            "validate_report": {
                "final_report": {"status": "passed"},
                "validation_feedback": None,
            }
        }


class FakeService:
    def __init__(self):
        self.full_graph = FakeGraph()
        self.report_executor = None


def cached_events():
    return [{
        "event": "complete",
        "data": {
            "final_report": {"status": "cached"},
            "performance": {"cache_hit": False},
        },
    }]


def run_stream(monkeypatch, cache, service):
    async def read_image(_file, _threshold):
        return np.zeros((4, 4, 3), dtype=np.uint8)

    monkeypatch.setattr(api, "_read_rgb_image", read_image)
    monkeypatch.setattr(api, "get_cache_service", lambda: cache)
    monkeypatch.setattr(api, "get_service", lambda: service)

    async def consume():
        upload = UploadFile(filename="board.png", file=io.BytesIO(b"image"))
        response = await api.detect_pcb_stream(file=upload, threshold=0.6)
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)
        return "".join(chunks)

    return asyncio.run(consume())


def test_backend_cache_hit_replays_without_running_graph(monkeypatch):
    cache = FakeCache(cached=cached_events())
    service = FakeService()

    output = run_stream(monkeypatch, cache, service)

    assert "event: complete" in output
    assert '"cache_hit": true' in output
    assert service.full_graph.calls == 0


def test_cache_miss_runs_graph_and_stores_only_completed_stream(monkeypatch):
    cache = FakeCache()
    service = FakeService()

    output = run_stream(monkeypatch, cache, service)

    assert "event: complete" in output
    assert '"cache_hit": false' in output
    assert service.full_graph.calls == 1
    assert cache.saved[-1]["event"] == "complete"
    assert len(cache.released) == 1
    assert cache.released[0][1] == "owner-token"


def test_redis_unavailable_falls_back_to_fresh_inspection(monkeypatch):
    cache = FakeCache(enabled=False)
    service = FakeService()

    output = run_stream(monkeypatch, cache, service)

    assert "event: complete" in output
    assert service.full_graph.calls == 1
    assert cache.saved is not None


def test_concurrent_request_replays_result_from_active_worker(monkeypatch):
    cache = FakeCache(enabled=True, waited=cached_events())
    service = FakeService()

    output = run_stream(monkeypatch, cache, service)

    assert "event: complete" in output
    assert '"cache_hit": true' in output
    assert service.full_graph.calls == 0



def test_cache_key_changes_with_threshold_and_model_version(monkeypatch):
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    monkeypatch.setenv("PCB_MODEL_CACHE_VERSION", "model-a")
    first = api.inspection_cache_key(image, 0.6)
    threshold_changed = api.inspection_cache_key(image, 0.7)
    monkeypatch.setenv("PCB_MODEL_CACHE_VERSION", "model-b")
    version_changed = api.inspection_cache_key(image, 0.6)

    assert first != threshold_changed
    assert first != version_changed


class FailingGraph:
    def stream(self, _state, stream_mode="updates"):
        raise RuntimeError("inspection failed")
        yield {}


def test_failed_inspection_stream_is_not_cached(monkeypatch):
    cache = FakeCache()
    service = FakeService()
    service.full_graph = FailingGraph()

    output = run_stream(monkeypatch, cache, service)

    assert "event: error" in output
    assert cache.saved is None
    assert len(cache.released) == 1
