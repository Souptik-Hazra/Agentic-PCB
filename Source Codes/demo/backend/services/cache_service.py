"""Optional Redis JSON cache for reusable inspection results.

Redis is an acceleration layer only. Cache failures must never prevent inspection.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any


class CacheService:
    @staticmethod
    def _positive_int(value: Any, default: int, minimum: int = 1) -> int:
        try:
            return max(minimum, int(value))
        except (TypeError, ValueError):
            return default

    def __init__(self, url: str | None = None, ttl_seconds: int | None = None):
        self.ttl_seconds = self._positive_int(
            ttl_seconds if ttl_seconds is not None else os.getenv("PCB_CACHE_TTL_SECONDS", "3600"),
            3600,
        )
        self.max_value_bytes = self._positive_int(
            os.getenv("PCB_CACHE_MAX_VALUE_BYTES", str(8 * 1024 * 1024)),
            8 * 1024 * 1024,
            minimum=1024,
        )
        self.client = None
        redis_url = url or os.getenv("REDIS_URL")
        if not redis_url:
            return
        try:
            from redis import Redis

            client = Redis.from_url(
                redis_url,
                socket_connect_timeout=1,
                socket_timeout=1,
                decode_responses=True,
            )
            client.ping()
            self.client = client
        except Exception as error:
            print(f"[cache] Redis unavailable; caching disabled ({type(error).__name__})")

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def get_json(self, key: str) -> Any | None:
        if self.client is None:
            return None
        try:
            value = self.client.get(key)
            if not value:
                return None
            try:
                return json.loads(value)
            except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
                self.client.delete(key)
                return None
        except Exception as error:
            self.client = None
            print(f"[cache] read failed; caching disabled ({type(error).__name__})")
            return None

    def set_json(self, key: str, value: Any) -> bool:
        if self.client is None:
            return False
        try:
            encoded = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
        except (TypeError, ValueError, RecursionError):
            return False
        try:
            if len(encoded.encode("utf-8")) > self.max_value_bytes:
                return False
        except UnicodeError:
            return False
        try:
            return bool(self.client.set(key, encoded, ex=self.ttl_seconds))
        except Exception as error:
            self.client = None
            print(f"[cache] write failed; caching disabled ({type(error).__name__})")
            return False

    def acquire_lock(self, key: str, lease_seconds: int = 600) -> str | None:
        if self.client is None:
            return None
        token = uuid.uuid4().hex
        try:
            acquired = self.client.set(
                key, token, nx=True, ex=max(1, int(lease_seconds))
            )
            return token if acquired else None
        except Exception as error:
            self.client = None
            print(f"[cache] lock unavailable; caching disabled ({type(error).__name__})")
            return None

    def wait_for_json(self, key: str, timeout_seconds: float = 15.0) -> Any | None:
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        while self.enabled and time.monotonic() < deadline:
            value = self.get_json(key)
            if value is not None:
                return value
            if not self.enabled:
                break
            time.sleep(0.25)
        return None

    def release_lock(self, key: str, token: str | None) -> None:
        if self.client is None or not token:
            return
        try:
            self.client.eval(
                "if redis.call('get', KEYS[1]) == ARGV[1] then "
                "return redis.call('del', KEYS[1]) else return 0 end",
                1,
                key,
                token,
            )
        except Exception as error:
            self.client = None
            print(f"[cache] lock release failed ({type(error).__name__})")
