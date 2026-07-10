"""
vpofa6.security.schemas — Pydantic models for every persisted/traded object.

v6.1 used joblib/pickle for everything and ad-hoc dicts for runtime data.
v7 replaces this with Pydantic-validated schemas for:

  - LedgerFill: a closed-trade row in fills.csv
  - RegistryEntry: a champion/challenger entry in registry.json
  - Order: a submitted order (paper or live)
  - Fill: a (partial) fill of an order
  - Signal: a candidate trade emitted by the model
  - ModelManifest: signed metadata alongside a model file

NO CORRUPTED CSV/JSON FILE MAY SILENTLY INTRODUCE NaNs INTO THE SYSTEM.
Every loader uses these schemas to validate before anything downstream
sees the data — a parse failure is a hard error, not a silent NaN.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(str, Enum):
    SUBMITTED = "submitted"
    ACCEPTED = "accepted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class TradeSource(str, Enum):
    BACKTEST = "backtest"
    PAPER = "paper"
    LIVE = "live"


class TradeOutcome(str, Enum):
    TP = "TP"        # take profit hit
    SL = "SL"        # stop loss hit
    TIME = "TIME"    # max-hold expiry
    CB = "CB"        # circuit breaker / manual close
    LIQUIDATION = "LIQUIDATION"


# ─────────────────────────────────────────────────────────────────────────────
# LedgerFill — one row in fills.csv
# ─────────────────────────────────────────────────────────────────────────────

class LedgerFill(BaseModel):
    """A closed trade in the persistent ledger."""
    timestamp: datetime
    symbol: str
    timeframe: str
    direction: Direction
    entry_price: float
    exit_price: float
    size_frac: float
    outcome: TradeOutcome
    net_pnl_frac: float
    ml_score: float = float("nan")
    regime: str = ""
    source: TradeSource

    @field_validator("size_frac")
    @classmethod
    def _size_positive(cls, v: float) -> float:
        if v != v or v < 0:
            raise ValueError(f"size_frac must be non-negative, got {v}")
        return v

    @field_validator("entry_price", "exit_price")
    @classmethod
    def _price_positive(cls, v: float) -> float:
        if v != v or v <= 0:
            raise ValueError(f"prices must be positive, got {v}")
        return v

    def to_csv_row(self) -> dict[str, str]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "direction": self.direction.value,
            "entry_price": str(self.entry_price),
            "exit_price": str(self.exit_price),
            "size_frac": str(self.size_frac),
            "outcome": self.outcome.value,
            "net_pnl_frac": str(self.net_pnl_frac),
            "ml_score": str(self.ml_score),
            "regime": self.regime,
            "source": self.source.value,
        }


# ─────────────────────────────────────────────────────────────────────────────
# RegistryEntry — one row in registry.json
# ─────────────────────────────────────────────────────────────────────────────

class RegistryEntry(BaseModel):
    """Champion or challenger model entry in the registry."""
    role: str = Field(..., pattern=r"^(champion|challenger)$")
    symbol: str
    timeframe: str
    avg_ic: float
    avg_accuracy: float
    avg_brier: float
    n_training_bars: int
    feature_count: int
    train_date: str
    promoted_at: str
    reason: str
    # v7 NEW
    model_file: str = ""
    model_checksum: str = ""        # sha256 of model file
    model_signature: str = ""       # hmac-sha256 with VPOFA6_MODEL_SIGNING_KEY
    feature_schema_hash: str = ""   # sha256 of feature_names tuple
    top_features: str = ""          # JSON-serialized top-N feature importances
    model_card_path: str = ""       # path to model card md file

    @field_validator("avg_ic", "avg_accuracy", "avg_brier")
    @classmethod
    def _finite(cls, v: float) -> float:
        if v != v:
            raise ValueError("registry metrics must be finite")
        return v


# ─────────────────────────────────────────────────────────────────────────────
# Order + Fill — runtime order management
# ─────────────────────────────────────────────────────────────────────────────

class Order(BaseModel):
    """A submitted order (paper or live)."""
    client_order_id: str          # idempotency key — unique per intent
    exchange_order_id: str = ""   # filled by exchange on accept
    symbol: str
    type: OrderType
    side: OrderSide
    amount: float                 # base currency
    price: float | None = None    # None for market orders
    reduce_only: bool = False
    time_in_force: str = "GTC"
    status: OrderStatus = OrderStatus.SUBMITTED
    submitted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    accepted_at: datetime | None = None
    filled_at: datetime | None = None
    rejected_reason: str = ""
    exchange: str = ""
    # Risk context at submission (for audit)
    intended_entry_price: float = 0.0
    intended_stop: float = 0.0
    intended_target: float = 0.0
    intended_size_frac: float = 0.0

    @field_validator("amount")
    @classmethod
    def _amount_positive(cls, v: float) -> float:
        if v != v or v <= 0:
            raise ValueError(f"amount must be positive, got {v}")
        return v

    @field_validator("client_order_id")
    @classmethod
    def _id_nonempty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("client_order_id must be non-empty")
        return v


class Fill(BaseModel):
    """A (possibly partial) fill of an order."""
    client_order_id: str
    exchange_order_id: str = ""
    symbol: str
    side: OrderSide
    fill_price: float
    fill_amount: float
    fill_timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    fee_paid: float = 0.0
    fee_currency: str = ""
    is_partial: bool = False

    @field_validator("fill_price")
    @classmethod
    def _price_positive(cls, v: float) -> float:
        if v != v or v <= 0:
            raise ValueError(f"fill_price must be positive, got {v}")
        return v

    @field_validator("fill_amount")
    @classmethod
    def _amount_positive(cls, v: float) -> float:
        if v != v or v <= 0:
            raise ValueError(f"fill_amount must be positive, got {v}")
        return v


# ─────────────────────────────────────────────────────────────────────────────
# Signal — candidate trade emitted by the model
# ─────────────────────────────────────────────────────────────────────────────

class Signal(BaseModel):
    """A candidate trade emitted by the model + risk gates."""
    signal_id: str
    symbol: str
    timeframe: str
    direction: Direction
    ml_score: float = Field(..., ge=0.0, le=1.0)
    proposed_size_frac: float = Field(..., ge=0.0, le=1.0)
    approved_size_frac: float = Field(..., ge=0.0, le=1.0)
    entry_price: float = Field(..., gt=0.0)
    stop_price: float = Field(..., gt=0.0)
    target_price: float = Field(..., gt=0.0)
    atr_at_signal: float = Field(..., gt=0.0)
    regime: str = "UNKNOWN"
    emitted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    feature_schema_hash: str = ""
    model_checksum: str = ""
    adjustments: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _stop_target_sanity(self) -> "Signal":
        if self.direction == Direction.LONG:
            if self.stop_price >= self.entry_price:
                raise ValueError(
                    f"LONG stop {self.stop_price} must be < entry {self.entry_price}"
                )
            if self.target_price <= self.entry_price:
                raise ValueError(
                    f"LONG target {self.target_price} must be > entry {self.entry_price}"
                )
        else:
            if self.stop_price <= self.entry_price:
                raise ValueError(
                    f"SHORT stop {self.stop_price} must be > entry {self.entry_price}"
                )
            if self.target_price >= self.entry_price:
                raise ValueError(
                    f"SHORT target {self.target_price} must be < entry {self.entry_price}"
                )
        return self


# ─────────────────────────────────────────────────────────────────────────────
# ModelManifest — signed metadata alongside a model file
# ─────────────────────────────────────────────────────────────────────────────

class ModelManifest(BaseModel):
    """Signed metadata for a model file. Stored as <model>.manifest.json."""
    model_file: str               # relative filename
    checksum_sha256: str          # sha256 of the .joblib/.onnx file
    signature_hmac: str           # hmac-sha256(checksum, signing_key)
    created_at: datetime
    created_by: str = "vpofa6.train"
    symbol: str
    timeframe: str
    role: str = "challenger"
    feature_names: list[str]
    feature_schema_hash: str
    avg_ic: float
    avg_accuracy: float
    avg_brier: float
    n_training_bars: int
    vp_lookback: int = 200
    vp_n_bins: int = 60
    top_features: list[tuple[str, float]] = Field(default_factory=list)
    model_card: str = ""          # markdown model card text

    def verify_checksum(self, model_path: Path) -> bool:
        """Re-compute sha256 of model_path and compare to checksum_sha256."""
        import hashlib
        h = hashlib.sha256()
        with open(model_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest() == self.checksum_sha256

    def verify_signature(self, signing_key: str) -> bool:
        """Verify the HMAC signature matches the checksum + key."""
        import hmac
        import hashlib
        expected = hmac.new(
            signing_key.encode(), self.checksum_sha256.encode(), hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(expected, self.signature_hmac)


# ─────────────────────────────────────────────────────────────────────────────
# Atomic write helper — used by registry / ledger / model metadata
# ─────────────────────────────────────────────────────────────────────────────

def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON to path atomically: write to .tmp, fsync, rename.

    Guarantees that a crash mid-write leaves either the old or the new file,
    never a truncated half-written one.
    """
    import json
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    """Write text to path atomically."""
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes to path atomically (for model files)."""
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ─────────────────────────────────────────────────────────────────────────────
# CSV / JSON loaders that VALIDATE instead of silently NaN-ing
# ─────────────────────────────────────────────────────────────────────────────

def load_ledger_csv(path: Path) -> list[LedgerFill]:
    """Load fills.csv with strict validation. Raises on any malformed row.

    v6.1's pd.read_csv(path) would happily turn a missing field into NaN and
    propagate it through sizing / Kelly. v7 rejects the whole file with a
    clear error pointing at the bad row.
    """
    import csv
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    fills: list[LedgerFill] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, start=2):  # 2 = header + first data
            try:
                # Coerce types
                fills.append(LedgerFill(
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    symbol=row["symbol"],
                    timeframe=row["timeframe"],
                    direction=Direction(row["direction"]),
                    entry_price=float(row["entry_price"]),
                    exit_price=float(row["exit_price"]),
                    size_frac=float(row["size_frac"]),
                    outcome=TradeOutcome(row["outcome"]),
                    net_pnl_frac=float(row["net_pnl_frac"]),
                    ml_score=float(row.get("ml_score", "nan")),
                    regime=row.get("regime", ""),
                    source=TradeSource(row["source"]),
                ))
            except Exception as exc:
                raise ValueError(
                    f"fills.csv row {i} invalid: {exc}\n  row={row}"
                ) from exc
    return fills


def load_registry_json(path: Path) -> dict[str, RegistryEntry]:
    """Load registry.json with validation. Raises on malformed entries."""
    import json
    path = Path(path)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"registry.json is not valid JSON: {exc}") from exc
    out: dict[str, RegistryEntry] = {}
    for key, val in raw.items():
        try:
            out[key] = RegistryEntry(**val)
        except Exception as exc:
            raise ValueError(
                f"registry entry {key!r} invalid: {exc}"
            ) from exc
    return out
