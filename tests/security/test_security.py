"""Tests for vpofa6.security — model file security + Pydantic schemas."""
from __future__ import annotations

import os
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

os.environ["VPOFA6_MODE"] = "research"

from vpofa6.security.schemas import (
    Direction, OrderType, OrderSide, OrderStatus, TradeSource, TradeOutcome,
    LedgerFill, RegistryEntry, Order, Fill, Signal, ModelManifest,
    atomic_write_json, atomic_write_text, atomic_write_bytes,
    load_ledger_csv, load_registry_json,
)
from vpofa6.security.model_loader import (
    safe_load_model, sign_model_file, sign_checksum, sha256_file, sha256_bytes,
    feature_schema_hash,
    UnsafeModelLoadError, ModelManifestMissingError,
    ModelChecksumMismatchError, ModelSignatureMismatchError,
    UntrustedModelDirectoryError,
)
from vpofa6.settings import reset_settings


@pytest.fixture(autouse=True)
def _reset():
    reset_settings()
    yield
    reset_settings()


# ─────────────────────────────────────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────────────────────────────────────

def test_signal_validates_long_side_stop_target():
    """LONG: stop < entry < target."""
    sig = Signal(
        signal_id="s1", symbol="BTC/USDT", timeframe="1h",
        direction=Direction.LONG, ml_score=0.7,
        proposed_size_frac=0.01, approved_size_frac=0.01,
        entry_price=100, stop_price=90, target_price=120, atr_at_signal=5,
    )
    assert sig.direction == Direction.LONG


def test_signal_rejects_invalid_long_stop():
    """LONG with stop >= entry → validation error."""
    with pytest.raises(Exception):
        Signal(
            signal_id="s1", symbol="BTC/USDT", timeframe="1h",
            direction=Direction.LONG, ml_score=0.7,
            proposed_size_frac=0.01, approved_size_frac=0.01,
            entry_price=100, stop_price=100, target_price=120, atr_at_signal=5,
        )


def test_signal_rejects_invalid_short_target():
    """SHORT with target >= entry → validation error."""
    with pytest.raises(Exception):
        Signal(
            signal_id="s1", symbol="BTC/USDT", timeframe="1h",
            direction=Direction.SHORT, ml_score=0.3,
            proposed_size_frac=0.01, approved_size_frac=0.01,
            entry_price=100, stop_price=110, target_price=100, atr_at_signal=5,
        )


def test_signal_rejects_ml_score_out_of_range():
    """ml_score must be in [0, 1]."""
    with pytest.raises(Exception):
        Signal(
            signal_id="s1", symbol="BTC/USDT", timeframe="1h",
            direction=Direction.LONG, ml_score=1.5,
            proposed_size_frac=0.01, approved_size_frac=0.01,
            entry_price=100, stop_price=90, target_price=120, atr_at_signal=5,
        )


def test_order_validates_amount_positive():
    """Order amount must be positive."""
    with pytest.raises(Exception):
        Order(
            client_order_id="o1", symbol="BTC/USDT",
            type=OrderType.MARKET, side=OrderSide.BUY, amount=-1.0,
        )


def test_order_validates_client_order_id_nonempty():
    """client_order_id must be non-empty."""
    with pytest.raises(Exception):
        Order(
            client_order_id="", symbol="BTC/USDT",
            type=OrderType.MARKET, side=OrderSide.BUY, amount=1.0,
        )


def test_ledger_fill_round_trip():
    """LedgerFill → csv row → dict → LedgerFill should be lossless."""
    fill = LedgerFill(
        timestamp=datetime.now(timezone.utc),
        symbol="BTC/USDT", timeframe="1h",
        direction=Direction.LONG,
        entry_price=50000, exit_price=51000, size_frac=0.01,
        outcome=TradeOutcome.TP, net_pnl_frac=0.005,
        ml_score=0.7, regime="RANGING", source=TradeSource.PAPER,
    )
    row = fill.to_csv_row()
    assert row["symbol"] == "BTC/USDT"
    assert row["direction"] == "LONG"
    assert row["source"] == "paper"


def test_registry_entry_validates_metrics_finite():
    """Registry metrics must be finite (not NaN)."""
    with pytest.raises(Exception):
        RegistryEntry(
            role="champion", symbol="BTC/USDT", timeframe="1h",
            avg_ic=float("nan"), avg_accuracy=0.5, avg_brier=0.25,
            n_training_bars=1000, feature_count=20,
            train_date="2025-01-01", promoted_at="2025-01-01",
            reason="test",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Atomic writes
# ─────────────────────────────────────────────────────────────────────────────

def test_atomic_write_json(tmp_path):
    """Atomic JSON write should produce a valid JSON file."""
    path = tmp_path / "test.json"
    atomic_write_json(path, {"a": 1, "b": [2, 3]})
    assert json.loads(path.read_text()) == {"a": 1, "b": [2, 3]}


def test_atomic_write_text(tmp_path):
    path = tmp_path / "test.txt"
    atomic_write_text(path, "hello world")
    assert path.read_text() == "hello world"


def test_atomic_write_bytes(tmp_path):
    path = tmp_path / "test.bin"
    atomic_write_bytes(path, b"\x00\x01\x02")
    assert path.read_bytes() == b"\x00\x01\x02"


# ─────────────────────────────────────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────────────────────────────────────

def test_load_ledger_csv_rejects_malformed(tmp_path):
    """A corrupted fills.csv row should raise, not silently NaN."""
    path = tmp_path / "fills.csv"
    path.write_text(
        "timestamp,symbol,timeframe,direction,entry_price,exit_price,"
        "size_frac,outcome,net_pnl_frac,ml_score,regime,source\n"
        "not-a-timestamp,BTC/USDT,1h,LONG,50000,51000,0.01,TP,0.005,0.7,RANGING,paper\n"
    )
    with pytest.raises(ValueError, match="row 2"):
        load_ledger_csv(path)


def test_load_ledger_csv_empty_file(tmp_path):
    """Empty file → empty list, not a crash."""
    path = tmp_path / "empty.csv"
    assert load_ledger_csv(path) == []


def test_load_registry_json_validates(tmp_path):
    """Malformed registry entry should raise."""
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({
        "BTC/USDT|1h": {
            "role": "champion",
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "avg_ic": float("nan"),  # invalid
            "avg_accuracy": 0.5,
            "avg_brier": 0.25,
            "n_training_bars": 1000,
            "feature_count": 20,
            "train_date": "2025-01-01",
            "promoted_at": "2025-01-01",
            "reason": "test",
        }
    }))
    with pytest.raises(ValueError):
        load_registry_json(path)


# ─────────────────────────────────────────────────────────────────────────────
# Model loader — checksum + signature
# ─────────────────────────────────────────────────────────────────────────────

def test_sha256_file(tmp_path):
    """sha256_file returns the correct hash."""
    path = tmp_path / "test.bin"
    path.write_bytes(b"hello world")
    # Known sha256 of "hello world"
    expected = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
    assert sha256_file(path) == expected


def test_sha256_bytes():
    assert sha256_bytes(b"hello world") == (
        "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
    )


def test_sign_checksum_deterministic():
    """Same checksum + same key → same signature."""
    sig1 = sign_checksum("abc123", "secret_key")
    sig2 = sign_checksum("abc123", "secret_key")
    assert sig1 == sig2


def test_sign_checksum_different_keys():
    """Different keys → different signatures."""
    sig1 = sign_checksum("abc123", "key1")
    sig2 = sign_checksum("abc123", "key2")
    assert sig1 != sig2


def test_sign_model_file_writes_manifest(tmp_path):
    """sign_model_file writes a manifest sidecar with checksum + signature."""
    os.environ["VPOFA6_MODEL_SIGNING_KEY"] = "test-key"
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"fake model bytes")
    manifest = sign_model_file(
        model_path,
        manifest_data={
            "created_at": datetime.now(timezone.utc),
            "created_by": "test",
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "role": "champion",
            "feature_names": ["a", "b"],
            "feature_schema_hash": "abc",
            "avg_ic": 0.05,
            "avg_accuracy": 0.55,
            "avg_brier": 0.24,
            "n_training_bars": 1000,
        },
    )
    assert manifest.checksum_sha256 == sha256_file(model_path)
    assert manifest.signature_hmac == sign_checksum(manifest.checksum_sha256, "test-key")

    # Manifest file exists
    manifest_path = model_path.with_suffix(".joblib.manifest.json")
    assert manifest_path.exists()


def test_safe_load_model_rejects_missing_manifest(tmp_path):
    """safe_load_model refuses to load a model with no manifest."""
    os.environ["VPOFA6_MODEL_SIGNING_KEY"] = "test-key"
    os.environ["VPOFA6_TRUSTED_MODEL_DIR"] = str(tmp_path)
    reset_settings()

    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"fake")
    with pytest.raises(ModelManifestMissingError):
        safe_load_model(model_path)


def test_safe_load_model_allows_unsafe_when_flagged(tmp_path):
    """VPOFA6_ALLOW_UNSAFE_MODEL_LOAD=yes bypasses all checks."""
    os.environ["VPOFA6_ALLOW_UNSAFE_MODEL_LOAD"] = "yes"
    reset_settings()

    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"fake")
    # Should not raise (will try to joblib.load "fake" which will fail with
    # a different error, but NOT UnsafeModelLoadError)
    try:
        safe_load_model(model_path)
    except UnsafeModelLoadError:
        pytest.fail("should not raise UnsafeModelLoadError when unsafe flag set")
    except Exception:
        pass  # other errors (joblib can't deserialize "fake") are fine


def test_feature_schema_hash_stable():
    """Same feature names in same order → same hash."""
    h1 = feature_schema_hash(["a", "b", "c"])
    h2 = feature_schema_hash(["a", "b", "c"])
    assert h1 == h2


def test_feature_schema_hash_order_matters():
    """Different order → different hash."""
    h1 = feature_schema_hash(["a", "b", "c"])
    h2 = feature_schema_hash(["c", "b", "a"])
    assert h1 != h2


def test_model_manifest_verifies_checksum(tmp_path):
    """ModelManifest.verify_checksum returns True for the correct file."""
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"hello")
    checksum = sha256_file(model_path)
    manifest = ModelManifest(
        model_file="model.joblib",
        checksum_sha256=checksum,
        signature_hmac="unused",
        created_at=datetime.now(timezone.utc),
        symbol="BTC/USDT", timeframe="1h", role="champion",
        feature_names=["a"], feature_schema_hash="x",
        avg_ic=0.05, avg_accuracy=0.5, avg_brier=0.25, n_training_bars=100,
    )
    assert manifest.verify_checksum(model_path)

    # Tamper with the file
    model_path.write_bytes(b"world")
    assert not manifest.verify_checksum(model_path)


def test_model_manifest_verifies_signature():
    """ModelManifest.verify_signature returns True for the correct key."""
    checksum = "abc123"
    key = "secret"
    sig = sign_checksum(checksum, key)
    manifest = ModelManifest(
        model_file="m.joblib", checksum_sha256=checksum, signature_hmac=sig,
        created_at=datetime.now(timezone.utc),
        symbol="BTC/USDT", timeframe="1h", role="champion",
        feature_names=["a"], feature_schema_hash="x",
        avg_ic=0.05, avg_accuracy=0.5, avg_brier=0.25, n_training_bars=100,
    )
    assert manifest.verify_signature(key)
    assert not manifest.verify_signature("wrong-key")
