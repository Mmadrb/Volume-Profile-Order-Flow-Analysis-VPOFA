"""
V8 Infrastructure Layer — concrete implementations of repository ports
and external service adapters.

This layer is where the rubber meets the road:
  - SQL repository implementations of domain.repository ports
  - File system / S3 adapters for the feature store
  - Broker SDK adapters for the execution engine
  - Message bus adapters (Redis, Kafka) for the event bus
  - Cache adapters (Redis) for the online feature store

The infrastructure layer MAY import from domain (it implements domain
ports) but the domain layer must NEVER import from infrastructure.
"""
from __future__ import annotations

from .persistence.in_memory_repositories import InMemoryRepositoryBundle
from .persistence.sqlite_repositories import SqliteRepositoryBundle
from .cache.redis_cache import RedisCacheAdapter
from .storage.s3_storage import S3StorageAdapter

__all__ = [
    "InMemoryRepositoryBundle",
    "SqliteRepositoryBundle",
    "RedisCacheAdapter",
    "S3StorageAdapter",
]
