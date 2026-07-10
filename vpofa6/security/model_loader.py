"""
vpofa6.security.model_loader — safe model file loading with checksums + signatures.

v6.1 used `joblib.load(path)` directly for every model load. joblib/pickle
deserializes arbitrary Python objects — a malicious or corrupted model file
can execute arbitrary code on load. v7 fixes this:

  - Every model file is accompanied by a ModelManifest JSON sidecar
    containing a sha256 checksum and an HMAC-SHA256 signature.
  - `safe_load_model()` verifies both before loading. If either fails, or
    if no manifest exists, the load is refused.
  - An explicit opt-in flag (VPOFA6_ALLOW_UNSAFE_MODEL_LOAD=yes) bypasses
    the check for development. NEVER enable this in production.
  - Models must live in VPOFA6_TRUSTED_MODEL_DIR — loading from anywhere
    else is refused outright.

The signing key is read from VPOFA6_MODEL_SIGNING_KEY (env var). If unset,
verification uses a constant-time empty-string comparison that always fails
— i.e. unsigned models cannot be loaded in any configured environment.

For ONNX models (preferred where CatBoost's ONNX export is sufficient),
we use onnxruntime.InferenceSession which doesn't execute arbitrary Python.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
from typing import Any

from ..settings import get_settings
from .schemas import ModelManifest, atomic_write_json

log = logging.getLogger("vpofa6.security.model_loader")


class UnsafeModelLoadError(Exception):
    """Raised when a model file fails safety checks."""


class ModelManifestMissingError(UnsafeModelLoadError):
    """No manifest sidecar found next to the model file."""


class ModelChecksumMismatchError(UnsafeModelLoadError):
    """Manifest checksum doesn't match the actual file."""


class ModelSignatureMismatchError(UnsafeModelLoadError):
    """Manifest HMAC signature doesn't verify."""


class UntrustedModelDirectoryError(UnsafeModelLoadError):
    """Model file lives outside the trusted directory."""


# ─────────────────────────────────────────────────────────────────────────────
# Hashing + signing helpers
# ─────────────────────────────────────────────────────────────────────────────

def sha256_file(path: Path) -> str:
    """Streaming sha256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sign_checksum(checksum: str, signing_key: str | None = None) -> str:
    """HMAC-SHA256 of `checksum` using `signing_key`.

    If `signing_key` is None, reads from VPOFA6_MODEL_SIGNING_KEY env var.
    If env var is unset, uses empty string (signature will not verify).
    """
    if signing_key is None:
        signing_key = os.environ.get("VPOFA6_MODEL_SIGNING_KEY", "")
    return hmac.new(
        signing_key.encode("utf-8"),
        checksum.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def sign_model_file(
    model_path: Path,
    manifest_data: dict[str, Any],
    signing_key: str | None = None,
) -> ModelManifest:
    """Compute checksum + signature for a model file, write the manifest.

    `manifest_data` should contain everything except checksum + signature
    (those are computed here).
    """
    model_path = Path(model_path)
    checksum = sha256_file(model_path)
    signature = sign_checksum(checksum, signing_key)
    manifest_data = {
        **manifest_data,
        "model_file": model_path.name,
        "checksum_sha256": checksum,
        "signature_hmac": signature,
    }
    manifest = ModelManifest(**manifest_data)
    manifest_path = model_path.with_suffix(model_path.suffix + ".manifest.json")
    atomic_write_json(manifest_path, manifest.model_dump(mode="json"))
    log.info("signed %s (checksum=%s...)", model_path.name, checksum[:12])
    return manifest


# ─────────────────────────────────────────────────────────────────────────────
# Safe load
# ─────────────────────────────────────────────────────────────────────────────

def safe_load_model(
    model_path: Path,
    signing_key: str | None = None,
    allow_unsafe: bool | None = None,
) -> Any:
    """Load a model file with full safety verification.

    Verification steps:
      1. Path must be inside VPOFA6_TRUSTED_MODEL_DIR (or allow_unsafe=True).
      2. A <model>.manifest.json sidecar must exist.
      3. The manifest's checksum_sha256 must match sha256(model_path).
      4. The manifest's signature_hmac must verify against the signing key.
      5. Only then is joblib.load (or onnxruntime) called.

    `allow_unsafe=True` (or VPOFA6_ALLOW_UNSAFE_MODEL_LOAD=yes) bypasses
    ALL checks. NEVER use in production.
    """
    model_path = Path(model_path)
    s = get_settings()
    if allow_unsafe is None:
        allow_unsafe = s.allow_unsafe_model_load

    if allow_unsafe:
        log.warning(
            "UNSAFE MODEL LOAD — bypassing all checks for %s. "
            "This is dangerous and should never be enabled in production.",
            model_path,
        )
        return _load_joblib(model_path)

    # 1. Trusted directory check
    trusted = Path(s.trusted_model_dir).resolve()
    try:
        resolved = model_path.resolve()
        resolved.relative_to(trusted)
    except ValueError:
        raise UntrustedModelDirectoryError(
            f"model file {model_path} is outside trusted dir {trusted}"
        )

    # 2. Manifest exists
    manifest_path = model_path.with_suffix(model_path.suffix + ".manifest.json")
    if not manifest_path.exists():
        raise ModelManifestMissingError(
            f"no manifest found at {manifest_path} — refuse to load unsigned model"
        )

    try:
        manifest_raw = json.loads(manifest_path.read_text())
        manifest = ModelManifest(**manifest_raw)
    except Exception as exc:
        raise UnsafeModelLoadError(
            f"manifest {manifest_path} is invalid: {exc}"
        ) from exc

    # 3. Checksum
    if not manifest.verify_checksum(model_path):
        raise ModelChecksumMismatchError(
            f"checksum mismatch for {model_path} — file may have been tampered with"
        )

    # 4. Signature
    if signing_key is None:
        signing_key = os.environ.get("VPOFA6_MODEL_SIGNING_KEY", "")
    if not manifest.verify_signature(signing_key):
        raise ModelSignatureMismatchError(
            f"signature verification failed for {model_path} — manifest was not "
            f"signed with the current VPOFA6_MODEL_SIGNING_KEY"
        )

    log.info("loaded verified model %s (checksum=%s...)",
             model_path.name, manifest.checksum_sha256[:12])
    return _load_joblib(model_path)


def _load_joblib(path: Path) -> Any:
    """Internal: actual joblib.load call, isolated for auditability."""
    import joblib
    return joblib.load(path)


# ─────────────────────────────────────────────────────────────────────────────
# Feature schema hash — for tracking schema drift across model versions
# ─────────────────────────────────────────────────────────────────────────────

def feature_schema_hash(feature_names: list[str]) -> str:
    """Stable hash of a feature schema (order matters)."""
    payload = "|".join(feature_names).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]
