"""
V8 Redis Cache Adapter — for the online feature store + general caching.

Lazy-imports redis so the module imports cleanly even without redis
installed. Falls back to in-memory dict if redis is unavailable.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone, timedelta
from typing import Any, Optional

log = logging.getLogger("vpofa6_v8.infrastructure.cache")


class RedisCacheAdapter:
    """Redis-backed cache with in-memory fallback.

    Use for:
      - Online feature store (entity_key → feature dict)
      - Session state
      - Rate-limiting counters
      - Distributed locks
    """

    def __init__(self, redis_url: str = "redis://localhost:6379/0"):
        self._redis_url = redis_url
        self._redis = None
        self._fallback: dict[str, tuple[Any, Optional[datetime]]] = {}
        try:
            import redis  # type: ignore
            self._redis = redis.from_url(redis_url, decode_responses=True)
            self._redis.ping()
            log.info("Connected to Redis at %s", redis_url)
        except ImportError:
            log.warning("redis not installed — using in-memory fallback")
        except Exception as exc:
            log.warning("Redis unavailable (%s) — using in-memory fallback", exc)
            self._redis = None

    def get(self, key: str) -> Optional[Any]:
        if self._redis:
            raw = self._redis.get(key)
            if raw is None:
                return None
            return json.loads(raw)
        # Fallback
        entry = self._fallback.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if expires_at and datetime.now(timezone.utc) > expires_at:
            del self._fallback[key]
            return None
        return value

    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        if self._redis:
            serialized = json.dumps(value, default=str)
            if ttl_seconds:
                self._redis.setex(key, ttl_seconds, serialized)
            else:
                self._redis.set(key, serialized)
        else:
            expires_at = None
            if ttl_seconds:
                expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
            self._fallback[key] = (value, expires_at)

    def delete(self, key: str) -> None:
        if self._redis:
            self._redis.delete(key)
        else:
            self._fallback.pop(key, None)

    def exists(self, key: str) -> bool:
        if self._redis:
            return bool(self._redis.exists(key))
        return key in self._fallback

    def keys(self, pattern: str = "*") -> list[str]:
        if self._redis:
            return [k for k in self._redis.scan_iter(pattern)]
        import fnmatch
        return [k for k in self._fallback.keys() if fnmatch.fnmatch(k, pattern)]

    @property
    def is_connected(self) -> bool:
        return self._redis is not None
