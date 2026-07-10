"""
V8 Domain Value Objects — immutable, type-safe primitives.

Every value object is a frozen dataclass with validation in __post_init__.
Value objects have NO identity — they're defined by their attributes.
Two Price(100, "USD") instances are equal and interchangeable.

These types are used everywhere in the domain layer to prevent entire
classes of bugs:
  - Unit confusion (USD vs USDT, bps vs pct, bars vs seconds)
  - Sign confusion (buy vs sell, long vs short)
  - Type confusion (passing a symbol string where a Symbol is expected)
  - Magic numbers (a bare float vs a Confidence in [0,1])
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Tuple
import re
import uuid


# ─────────────────────────────────────────────────────────────────────────────
# ENUMS
# ─────────────────────────────────────────────────────────────────────────────

class AssetClass(str, Enum):
    CRYPTO_PERP = "crypto_perp"
    CRYPTO_SPOT = "crypto_spot"
    EQUITY = "equity"
    ETF = "etf"
    FX = "fx"
    FUTURES = "futures"
    COMMODITY = "commodity"


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderState(str, Enum):
    PENDING = "pending"
    NEW = "new"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class Timeframe(str, Enum):
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"
    W1 = "1w"

    @property
    def minutes(self) -> int:
        m = {"1m": 1, "5m": 5, "15m": 15, "30m": 30,
             "1h": 60, "4h": 240, "1d": 1440, "1w": 10080}
        return m[self.value]

    @property
    def bars_per_day(self) -> int:
        return 1440 // self.minutes


# ─────────────────────────────────────────────────────────────────────────────
# IDENTIFIERS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Symbol:
    """A trading symbol validated against venue conventions.

    Examples: "BTC/USDT", "ETH/USDT", "AAPL", "EUR/USD", "ESZ4".
    Crypto perps use BASE/QUOTE format; equities are bare tickers;
    FX is CCY1/CCY2; futures are ticker+month+year.
    """
    value: str
    asset_class: AssetClass

    def __post_init__(self):
        if not self.value or not isinstance(self.value, str):
            raise ValueError("Symbol value must be a non-empty string")
        if self.asset_class == AssetClass.CRYPTO_PERP:
            if not re.match(r"^[A-Z0-9]+/[A-Z0-9]+$", self.value):
                raise ValueError(
                    f"Crypto perp symbol must be BASE/QUOTE, got: {self.value}"
                )
        elif self.asset_class == AssetClass.EQUITY:
            if not re.match(r"^[A-Z]{1,5}$", self.value):
                raise ValueError(
                    f"Equity symbol must be 1-5 uppercase letters, got: {self.value}"
                )
        elif self.asset_class == AssetClass.FX:
            if not re.match(r"^[A-Z]{3}/[A-Z]{3}$", self.value):
                raise ValueError(
                    f"FX symbol must be CCY1/CCY2 (e.g. EUR/USD), got: {self.value}"
                )

    @property
    def base(self) -> Optional[str]:
        if "/" in self.value:
            return self.value.split("/")[0]
        return None

    @property
    def quote(self) -> Optional[str]:
        if "/" in self.value:
            return self.value.split("/")[1]
        return None

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class Venue:
    """A trading venue (exchange, broker, dark pool)."""
    name: str
    venue_type: str = "exchange"  # exchange | broker | dark_pool | ecn

    def __post_init__(self):
        if not self.name or not isinstance(self.name, str):
            raise ValueError("Venue name must be a non-empty string")
        object.__setattr__(self, "name", self.name.lower())


@dataclass(frozen=True)
class CorrelationId:
    """A UUID-based correlation ID for tracing requests across services."""
    value: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __post_init__(self):
        try:
            uuid.UUID(self.value)
        except (ValueError, AttributeError):
            raise ValueError(f"Invalid UUID: {self.value}")

    def __str__(self) -> str:
        return self.value


# ─────────────────────────────────────────────────────────────────────────────
# QUANTITATIVE VALUE OBJECTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Price:
    """A non-negative price in a specified currency/asset."""
    value: float
    currency: str = "USDT"

    def __post_init__(self):
        if not isinstance(self.value, (int, float)):
            raise ValueError("Price value must be numeric")
        if self.value < 0:
            raise ValueError(f"Price cannot be negative: {self.value}")
        if not isinstance(self.currency, str) or len(self.currency) < 2:
            raise ValueError("Currency must be a string of length >= 2")

    def __add__(self, other: "Price") -> "Price":
        if self.currency != other.currency:
            raise ValueError(
                f"Cannot add prices in different currencies: {self.currency} vs {other.currency}"
            )
        return Price(self.value + other.value, self.currency)

    def __sub__(self, other: "Price") -> "Price":
        if self.currency != other.currency:
            raise ValueError(
                f"Cannot subtract prices in different currencies: {self.currency} vs {other.currency}"
            )
        return Price(self.value - other.value, self.currency)

    def __mul__(self, factor: float) -> "Price":
        if not isinstance(factor, (int, float)):
            raise ValueError("Price can only be multiplied by a number")
        return Price(self.value * factor, self.currency)

    def __str__(self) -> str:
        return f"{self.value:.8f} {self.currency}"


@dataclass(frozen=True)
class Quantity:
    """A non-negative quantity of an asset."""
    value: float
    unit: str = "contracts"  # contracts | shares | coins | lots

    def __post_init__(self):
        if not isinstance(self.value, (int, float)):
            raise ValueError("Quantity value must be numeric")
        if self.value < 0:
            raise ValueError(f"Quantity cannot be negative: {self.value}")

    def __add__(self, other: "Quantity") -> "Quantity":
        if self.unit != other.unit:
            raise ValueError(
                f"Cannot add quantities in different units: {self.unit} vs {other.unit}"
            )
        return Quantity(self.value + other.value, self.unit)

    def __mul__(self, factor: float) -> "Quantity":
        if not isinstance(factor, (int, float)):
            raise ValueError("Quantity can only be multiplied by a number")
        return Quantity(self.value * factor, self.unit)

    @property
    def is_zero(self) -> bool:
        return abs(self.value) < 1e-10

    def __str__(self) -> str:
        return f"{self.value:.8f} {self.unit}"


@dataclass(frozen=True)
class Money:
    """An amount of money in a specific currency. Can be negative (debt)."""
    amount: float
    currency: str = "USDT"

    def __post_init__(self):
        if not isinstance(self.amount, (int, float)):
            raise ValueError("Money amount must be numeric")
        if not isinstance(self.currency, str) or len(self.currency) < 2:
            raise ValueError("Currency must be a string of length >= 2")

    def __add__(self, other: "Money") -> "Money":
        if self.currency != other.currency:
            raise ValueError(
                f"Cannot add money in different currencies: {self.currency} vs {other.currency}"
            )
        return Money(self.amount + other.amount, self.currency)

    def __sub__(self, other: "Money") -> "Money":
        if self.currency != other.currency:
            raise ValueError(
                f"Cannot subtract money in different currencies: {self.currency} vs {other.currency}"
            )
        return Money(self.amount - other.amount, self.currency)

    def __mul__(self, factor: float) -> "Money":
        return Money(self.amount * factor, self.currency)

    def __neg__(self) -> "Money":
        return Money(-self.amount, self.currency)

    @property
    def is_positive(self) -> bool:
        return self.amount > 0

    @property
    def is_negative(self) -> bool:
        return self.amount < 0

    @property
    def is_zero(self) -> bool:
        return abs(self.amount) < 1e-10

    def __str__(self) -> str:
        sign = "-" if self.amount < 0 else ""
        return f"{sign}{abs(self.amount):.2f} {self.currency}"


@dataclass(frozen=True)
class Percentage:
    """A percentage value in [0, 1] (e.g., 0.05 = 5%)."""
    value: float

    def __post_init__(self):
        if not isinstance(self.value, (int, float)):
            raise ValueError("Percentage value must be numeric")
        if not (0.0 <= self.value <= 1.0):
            raise ValueError(
                f"Percentage must be in [0, 1], got: {self.value}"
            )

    @property
    def as_basis_points(self) -> float:
        return self.value * 10_000

    @property
    def as_percent(self) -> float:
        return self.value * 100

    def __mul__(self, factor: float) -> "Percentage":
        return Percentage(min(1.0, self.value * factor))

    def __str__(self) -> str:
        return f"{self.as_percent:.4f}%"


@dataclass(frozen=True)
class Confidence:
    """A model confidence score in [0, 1]."""
    value: float

    def __post_init__(self):
        if not isinstance(self.value, (int, float)):
            raise ValueError("Confidence value must be numeric")
        if not (0.0 <= self.value <= 1.0):
            raise ValueError(
                f"Confidence must be in [0, 1], got: {self.value}"
            )

    def __str__(self) -> str:
        return f"{self.value * 100:.2f}%"


# ─────────────────────────────────────────────────────────────────────────────
# TEMPORAL VALUE OBJECTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TimeRange:
    """A half-open time range [start, end)."""
    start: datetime
    end: datetime

    def __post_init__(self):
        if not isinstance(self.start, datetime) or not isinstance(self.end, datetime):
            raise ValueError("TimeRange start and end must be datetime objects")
        if self.start >= self.end:
            raise ValueError(
                f"TimeRange start ({self.start}) must be before end ({self.end})"
            )
        if self.start.tzinfo is None:
            object.__setattr__(self, "start", self.start.replace(tzinfo=timezone.utc))
        if self.end.tzinfo is None:
            object.__setattr__(self, "end", self.end.replace(tzinfo=timezone.utc))

    def contains(self, ts: datetime) -> bool:
        return self.start <= ts < self.end

    @property
    def duration_seconds(self) -> float:
        return (self.end - self.start).total_seconds()

    @property
    def duration_days(self) -> float:
        return self.duration_seconds / 86400


# ─────────────────────────────────────────────────────────────────────────────
# MODEL & FEATURE VALUE OBJECTS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelVersion:
    """A semantic version for a model artifact."""
    major: int
    minor: int
    patch: int
    pre_release: Optional[str] = None

    def __post_init__(self):
        if not all(isinstance(x, int) and x >= 0 for x in (self.major, self.minor, self.patch)):
            raise ValueError("Version components must be non-negative integers")

    def __str__(self) -> str:
        s = f"{self.major}.{self.minor}.{self.patch}"
        if self.pre_release:
            s += f"-{self.pre_release}"
        return s

    def __lt__(self, other: "ModelVersion") -> bool:
        return (self.major, self.minor, self.patch) < (other.major, other.minor, other.patch)

    def __le__(self, other: "ModelVersion") -> bool:
        return (self.major, self.minor, self.patch) <= (other.major, other.minor, other.patch)


@dataclass(frozen=True)
class FeatureSchema:
    """An immutable feature schema: feature name → dtype."""
    features: Tuple[Tuple[str, str], ...]  # ((name, dtype), ...)

    def __post_init__(self):
        if not isinstance(self.features, tuple):
            raise ValueError("FeatureSchema.features must be a tuple")
        for item in self.features:
            if not (isinstance(item, tuple) and len(item) == 2
                    and isinstance(item[0], str) and isinstance(item[1], str)):
                raise ValueError(
                    "Each feature must be a (name, dtype) tuple of strings"
                )

    @property
    def feature_names(self) -> Tuple[str, ...]:
        return tuple(name for name, _ in self.features)

    @property
    def hash(self) -> str:
        """Stable SHA-256 hash of the schema, used for compatibility checks."""
        import hashlib
        canonical = "|".join(f"{n}:{d}" for n, d in self.features)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def is_compatible_with(self, other: "FeatureSchema") -> bool:
        """Two schemas are compatible iff they're identical (same names, same order, same dtypes)."""
        return self.features == other.features
