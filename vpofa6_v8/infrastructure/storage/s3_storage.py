"""
V8 S3 Storage Adapter — for object storage (model artifacts, data
snapshots, MLflow artifacts, backups).

Lazy-imports boto3 so the module imports cleanly without it. Falls back
to local file system if S3 is unavailable.
"""
from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Optional
from datetime import datetime

log = logging.getLogger("vpofa6_v8.infrastructure.storage")


class S3StorageAdapter:
    """S3-compatible object storage with local filesystem fallback.

    Works with AWS S3, MinIO, Wasabi, DigitalOcean Spaces — any S3-
    compatible API. Falls back to local filesystem for development.
    """

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        bucket: str = "vpofa6-v8",
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        local_fallback_dir: Optional[Path] = None,
    ):
        self.endpoint_url = endpoint_url
        self.bucket = bucket
        self._client = None
        self._fallback_dir = local_fallback_dir or Path("/tmp/vpofa6_v8_s3_fallback")
        try:
            import boto3  # type: ignore
            kwargs = {}
            if endpoint_url:
                kwargs["endpoint_url"] = endpoint_url
            if access_key and secret_key:
                kwargs["aws_access_key_id"] = access_key
                kwargs["aws_secret_access_key"] = secret_key
            self._client = boto3.client("s3", **kwargs)
            # Test connection by listing buckets
            self._client.head_bucket(Bucket=bucket)
            log.info("Connected to S3 bucket %s at %s", bucket, endpoint_url or "AWS")
        except ImportError:
            log.warning("boto3 not installed — using local filesystem fallback")
        except Exception as exc:
            log.warning("S3 unavailable (%s) — using local filesystem fallback", exc)
            self._client = None
        if self._client is None:
            self._fallback_dir.mkdir(parents=True, exist_ok=True)

    def upload(self, local_path: Path, key: str) -> str:
        """Upload a file. Returns the storage URI."""
        if self._client:
            self._client.upload_file(str(local_path), self.bucket, key)
            return f"s3://{self.bucket}/{key}"
        else:
            dest = self._fallback_dir / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_path, dest)
            return str(dest)

    def download(self, key: str, local_path: Path) -> Path:
        """Download a file."""
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if self._client:
            self._client.download_file(self.bucket, key, str(local_path))
        else:
            src = self._fallback_dir / key
            shutil.copy2(src, local_path)
        return local_path

    def exists(self, key: str) -> bool:
        if self._client:
            try:
                self._client.head_object(Bucket=self.bucket, Key=key)
                return True
            except Exception:
                return False
        else:
            return (self._fallback_dir / key).exists()

    def list(self, prefix: str = "") -> list[str]:
        if self._client:
            response = self._client.list_objects_v2(Bucket=self.bucket, Prefix=prefix)
            return [obj["Key"] for obj in response.get("Contents", [])]
        else:
            base = self._fallback_dir / prefix
            if not base.exists():
                return []
            return [str(p.relative_to(self._fallback_dir)) for p in base.rglob("*") if p.is_file()]

    def delete(self, key: str) -> None:
        if self._client:
            self._client.delete_object(Bucket=self.bucket, Key=key)
        else:
            p = self._fallback_dir / key
            if p.exists():
                p.unlink()

    @property
    def is_connected(self) -> bool:
        return self._client is not None
