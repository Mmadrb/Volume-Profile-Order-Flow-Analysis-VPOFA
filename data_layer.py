"""Central market data layer for VPOFA v4.4.

Responsibilities:
  - One OHLCV schema: open, high, low, close, volume, UTC timestamp index.
  - Data quality validation. Corrupt data is reported, never silently fixed.
  - Raw data is kept separate from transformed (feature-ready) data.
  - Every dataset carries a SHA-256 data version (hash) for reproducible runs.
  - Order-flow features always carry a provenance label:
        TRADE_DERIVED  - from real exchange trade / taker-buy volume
        OHLCV_PROXY    - estimated from candle shape (not real order flow)
        UNAVAILABLE    - not available for this dataset

Storage layout (under data/):
    raw/<exchange>/<symbol>-<timeframe>.csv          raw OHLCV as received
    processed/<exchange>/<symbol>-<timeframe>.csv    enriched OHLCV + proxies
    <...>.meta.json                                  hash, rows, range, provenance
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

PROVENANCE_TRADE_DERIVED = "TRADE_DERIVED"
PROVENANCE_OHLCV_PROXY = "OHLCV_PROXY"
PROVENANCE_UNAVAILABLE = "UNAVAILABLE"

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
TIMEFRAME_MINUTES = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240, "6h": 360, "12h": 720, "1d": 1440,
}

# Provenance of each order-flow field for a dataset.
ORDER_FLOW_FIELDS = (
    "buy_vol", "sell_vol", "delta", "cvd", "imb_ratio",
    "absorption", "stk_bid", "stk_ask",
    "bull_div", "bear_div", "delta_shift_up", "delta_shift_down",
)


def timeframe_minutes(timeframe: str) -> int:
    if timeframe not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unsupported timeframe: {timeframe!r}")
    return TIMEFRAME_MINUTES[timeframe]


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DataQualityReport:
    symbol: str = ""
    timeframe: str = ""
    rows: int = 0
    start: Optional[str] = None
    end: Optional[str] = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)
    ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_ohlcv(
    df: pd.DataFrame,
    timeframe: str,
    symbol: str = "",
    *,
    now: Optional[pd.Timestamp] = None,
    max_jump_pct: float = 0.35,
    staleness_bars: float = 2.0,
    check_staleness: bool = False,
    require_tz: bool = True,
) -> DataQualityReport:
    """Check an OHLCV frame. Reports problems; does not change the frame.

    Errors make the dataset unusable for research. Warnings are marked but
    allowed (for example a zero-volume bar or a known timestamp gap).
    """
    rep = DataQualityReport(symbol=symbol, timeframe=timeframe)
    if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
        rep.ok = False
        rep.errors.append("Data is empty.")
        return rep

    rep.rows = int(len(df))
    counts: dict[str, int] = {
        "duplicates": 0, "gaps": 0, "missing_bars": 0, "off_grid_steps": 0,
        "non_finite": 0, "invalid_high_low": 0, "invalid_high": 0, "invalid_low": 0,
        "non_positive_price": 0, "negative_volume": 0, "zero_volume": 0,
        "price_jumps": 0,
    }
    rep.counts = counts

    missing_cols = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing_cols:
        rep.errors.append(f"Missing columns: {missing_cols}")
        rep.ok = False
        return rep

    # Timezone and ordering
    if not isinstance(df.index, pd.DatetimeIndex):
        rep.errors.append("Index is not a DatetimeIndex.")
        rep.ok = False
        return rep
    tz_ok = df.index.tz is not None and str(df.index.tz) == "UTC"
    if require_tz and not tz_ok:
        rep.errors.append(
            "Index must be timezone-aware UTC. Convert with .tz_localize('UTC')."
        )
    elif not require_tz and df.index.tz is not None and str(df.index.tz) != "UTC":
        rep.errors.append("Index timezone is not UTC.")

    if df.index.has_duplicates:
        counts["duplicates"] = int(df.index.duplicated().sum())
        rep.errors.append(f"Duplicate timestamps: {counts['duplicates']}")
    if not df.index.is_monotonic_increasing:
        rep.errors.append("Timestamps are not in increasing order.")

    # Expected spacing and gaps
    try:
        step = pd.Timedelta(minutes=timeframe_minutes(timeframe))
    except ValueError as exc:
        rep.errors.append(str(exc))
        step = None
    if step is not None and len(df) > 1:
        diffs = df.index.to_series().diff().dropna()
        if (diffs <= pd.Timedelta(0)).any():
            rep.errors.append("Timestamps contain non-positive spacing.")
        gap_steps = (diffs / step).round().astype(int)
        counts["gaps"] = int((gap_steps > 1).sum())
        counts["missing_bars"] = int((gap_steps[gap_steps > 1] - 1).sum())
        off_grid = int((diffs != (gap_steps * step)).sum())
        counts["off_grid_steps"] = off_grid
        if counts["gaps"]:
            rep.warnings.append(
                f"{counts['gaps']} timestamp gaps ({counts['missing_bars']} missing bars). "
                "Gaps are not filled."
            )
        if off_grid:
            rep.warnings.append(f"{off_grid} timestamp steps do not match {timeframe}.")

    # Numeric checks
    num = df[list(OHLCV_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    non_finite = int((~np.isfinite(num.to_numpy(dtype=float))).sum())
    counts["non_finite"] = non_finite
    if non_finite:
        rep.errors.append(f"Non-finite values: {non_finite}")

    vals = num.to_numpy(dtype=float)
    finite = np.isfinite(vals).all(axis=1)
    o, h, l, c, v = (vals[:, i] for i in range(5))
    bad_hl = int((finite & (h < l)).sum())
    bad_high = int((finite & ((h < np.maximum(o, c)) | (h < np.minimum(o, c)))).sum())
    bad_low = int((finite & ((l > np.minimum(o, c)) | (l > np.maximum(o, c)))).sum())
    bad_price = int((finite & ((o <= 0) | (h <= 0) | (l <= 0) | (c <= 0))).sum())
    bad_vol = int((finite & (v < 0)).sum())
    zero_vol = int((finite & (v == 0)).sum())
    counts.update({
        "invalid_high_low": bad_hl,
        "invalid_high": bad_high,
        "invalid_low": bad_low,
        "non_positive_price": bad_price,
        "negative_volume": bad_vol,
        "zero_volume": zero_vol,
    })
    if bad_hl:
        rep.errors.append(f"High < Low bars: {bad_hl}")
    if bad_high or bad_low:
        rep.errors.append(f"Open/Close outside High-Low range: {bad_high + bad_low}")
    if bad_price:
        rep.errors.append(f"Non-positive prices: {bad_price}")
    if bad_vol:
        rep.errors.append(f"Negative volume bars: {bad_vol}")
    if zero_vol:
        rep.warnings.append(f"Zero-volume bars: {zero_vol}")

    # Unexpected price jumps
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.abs(np.log(c / np.roll(c, 1)))
    ret[0] = 0.0
    jump_mask = finite & np.isfinite(ret) & (ret > float(max_jump_pct))
    counts["price_jumps"] = int(jump_mask.sum())
    if counts["price_jumps"]:
        biggest = float(np.nanmax(ret) * 100.0)
        rep.warnings.append(
            f"{counts['price_jumps']} bars move more than {max_jump_pct:.0%} "
            f"(largest {biggest:.1f}%). Check for split or bad tick."
        )
    rep.checks["max_abs_return_pct"] = float(np.nanmax(ret) * 100.0) if len(ret) else 0.0

    # Incomplete and stale candles
    if step is not None:
        now_ts = pd.Timestamp(now) if now is not None else _utc_now()
        if now_ts.tz is None:
            now_ts = now_ts.tz_localize("UTC")
        else:
            now_ts = now_ts.tz_convert("UTC")
        last_open = df.index[-1]
        if last_open.tz is None:
            last_open = last_open.tz_localize("UTC")
        last_close = last_open + step
        incomplete = bool(last_close > now_ts)
        rep.checks["last_bar_close"] = last_close.isoformat()
        rep.checks["incomplete_last_bar"] = incomplete
        if incomplete:
            rep.warnings.append("The last candle is still open (incomplete).")
        age_bars = float((now_ts - last_close) / step)
        rep.checks["staleness_bars"] = round(age_bars, 2)
        if check_staleness and age_bars > float(staleness_bars):
            rep.warnings.append(
                f"Data is stale: last closed bar is {age_bars:.1f} bars old."
            )

    rep.start = df.index[0].isoformat()
    rep.end = df.index[-1].isoformat()
    rep.ok = len(rep.errors) == 0
    return rep


# ─────────────────────────────────────────────────────────────────────────────
# PREPARATION (raw OHLCV -> feature-ready frame)
# ─────────────────────────────────────────────────────────────────────────────

def order_flow_provenance(columns) -> dict[str, str]:
    """Return the provenance label for each order-flow field."""
    cols = set(columns)
    trade_flow = "taker_buy_volume" in cols or "taker_buy_base" in cols
    out: dict[str, str] = {}
    raw_flow = {"buy_vol", "sell_vol", "delta", "cvd", "imb_ratio"}
    for f in ORDER_FLOW_FIELDS:
        if f in ("buy_vol", "sell_vol", "delta", "cvd", "imb_ratio"):
            if trade_flow and f in cols:
                out[f] = PROVENANCE_TRADE_DERIVED
            elif f in cols:
                out[f] = PROVENANCE_OHLCV_PROXY
            else:
                out[f] = PROVENANCE_UNAVAILABLE
        else:
            out[f] = PROVENANCE_OHLCV_PROXY if f in cols else PROVENANCE_UNAVAILABLE
    return out


def prepare_ohlcv(
    df: pd.DataFrame, timeframe: str, *, use_trade_flow: bool = True
) -> pd.DataFrame:
    """Add derived columns needed by VPOFA features, using past data only.

    Order flow:
      - If the frame has ``taker_buy_volume`` (Binance kline field) or
        ``taker_buy_base``, buy volume is TRADE_DERIVED and sell volume is
        ``volume - buy``. With flat/zero volume the proxy is used and marked.
      - Otherwise buy/sell volume is estimated from candle shape (OHLCV_PROXY).
        This is an estimate, not real order flow.
    """
    out = df.copy()
    for c in OHLCV_COLUMNS:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    out = out[~out.index.duplicated(keep="first")].sort_index()

    rng = (out["high"] - out["low"]).replace(0, 1e-9)
    trade_col = None
    if use_trade_flow:
        for cand in ("taker_buy_volume", "taker_buy_base"):
            if cand in out.columns:
                trade_col = cand
                break
    used_trade = False
    if trade_col is not None:
        buy = pd.to_numeric(out[trade_col], errors="coerce").fillna(0.0).clip(lower=0.0)
        good = (out["volume"] > 0) & (buy <= out["volume"] * 1.000001)
        if good.mean() > 0.95:
            out["buy_vol"] = buy.where(good)
            out["sell_vol"] = (out["volume"] - out["buy_vol"]).clip(lower=0.0)
            used_trade = True
    if not used_trade:
        out["buy_vol"] = (out["close"] - out["low"]) / rng * out["volume"]
        out["sell_vol"] = (out["high"] - out["close"]) / rng * out["volume"]
    out["delta"] = out["buy_vol"] - out["sell_vol"]
    out["cvd"] = out["delta"].cumsum()
    out["imb_ratio"] = (out["buy_vol"] / out["sell_vol"].replace(0, 1e-9)).clip(0, 10)

    hl = out["high"] - out["low"]
    hcp = (out["high"] - out["close"].shift()).abs()
    lcp = (out["low"] - out["close"].shift()).abs()
    out["atr"] = pd.concat([hl, hcp, lcp], axis=1).max(axis=1).rolling(14).mean()
    out["atr_smoothed"] = out["atr"].rolling(10).mean()

    typ = (out["high"] + out["low"] + out["close"]) / 3
    session_bars = {"5m": 288, "15m": 96, "1h": 24, "4h": 6, "1d": 1}.get(timeframe, 96)
    if session_bars == 1:
        out["vwap"] = typ
        out["vwap_sd"] = pd.Series(0.0, index=out.index)
    else:
        session_id = np.arange(len(out)) // int(session_bars)
        s = pd.Series(session_id, index=out.index)
        tv = (typ * out["volume"]).groupby(s).cumsum()
        vv = out["volume"].groupby(s).cumsum().replace(0, np.nan)
        out["vwap"] = tv / vv
        tv2 = ((typ ** 2) * out["volume"]).groupby(s).cumsum()
        out["vwap_sd"] = ((tv2 / vv) - out["vwap"] ** 2).clip(lower=0).pow(0.5)

    out["ma20"] = out["close"].rolling(20).mean()
    out["ma50"] = out["close"].rolling(50).mean()

    dpc = out["close"].pct_change().abs() * 100
    avg_dpc = dpc.rolling(20).mean()
    out["absorption"] = (out["delta"].abs() / out["volume"].replace(0, np.nan) > 0.25) & (
        dpc < avg_dpc * 0.5
    )
    out["stk_bid"] = (
        (out["imb_ratio"] > 3) & (out["imb_ratio"].shift(1) > 3)
        & (out["imb_ratio"].shift(2) > 3)
    )
    out["stk_ask"] = (
        (out["imb_ratio"] < 0.33) & (out["imb_ratio"].shift(1) < 0.33)
        & (out["imb_ratio"].shift(2) < 0.33)
    )
    w = 15
    out["bull_div"] = (out["close"] == out["close"].rolling(w).min()) & (
        out["cvd"] > out["cvd"].rolling(w).min()
    )
    out["bear_div"] = (out["close"] == out["close"].rolling(w).max()) & (
        out["cvd"] < out["cvd"].rolling(w).max()
    )
    out["delta_shift_up"] = (out["delta"] > 0) & (out["delta"].shift(1) < 0)
    out["delta_shift_down"] = (out["delta"] < 0) & (out["delta"].shift(1) > 0)

    attrs = dict(out.attrs)
    prov = order_flow_provenance(out.columns)
    if not used_trade:
        for f in ("buy_vol", "sell_vol", "delta", "cvd", "imb_ratio"):
            prov[f] = PROVENANCE_OHLCV_PROXY
    attrs["provenance"] = prov
    attrs["order_flow_source"] = PROVENANCE_TRADE_DERIVED if used_trade else PROVENANCE_OHLCV_PROXY
    attrs["timeframe"] = timeframe
    out.attrs = attrs
    return out


# ─────────────────────────────────────────────────────────────────────────────
# HASHING AND STORAGE
# ─────────────────────────────────────────────────────────────────────────────

def frame_hash(df: pd.DataFrame) -> str:
    """Stable SHA-256 over the timestamp index and every data column.

    Includes order-flow columns (taker_buy_volume, buy_vol, delta, ...) so
    two frames with the same OHLCV but different order flow never share a
    data version.
    """
    cols = sorted(c for c in df.columns if c not in ("timestamp",))
    if not cols:
        cols = [c for c in OHLCV_COLUMNS if c in df.columns]
    payload = df[cols].copy()
    idx = payload.index
    if isinstance(idx, pd.DatetimeIndex):
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        payload.insert(0, "timestamp", idx.asi8)
    payload = payload.apply(pd.to_numeric, errors="coerce").round(10)
    data = payload.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def dataset_version(df: pd.DataFrame, timeframe: str, symbol: str) -> str:
    """Short data version string: first 16 hex chars of the frame hash."""
    return f"{symbol}-{timeframe}-{frame_hash(df)[:16]}"


@dataclass
class DataLayer:
    root: Path = Path(__file__).resolve().parent / "data"
    exchange: str = "binance"

    def raw_dir(self) -> Path:
        return Path(self.root) / "raw" / self.exchange

    def processed_dir(self) -> Path:
        return Path(self.root) / "processed" / self.exchange

    @staticmethod
    def _safe_name(symbol: str) -> str:
        return symbol.replace("/", "").replace(":", "").upper()

    def save_raw(self, symbol: str, timeframe: str, df: pd.DataFrame) -> Path:
        """Store raw OHLCV exactly as received (UTC index, OHLCV columns only)."""
        d = self.raw_dir()
        d.mkdir(parents=True, exist_ok=True)
        out = df[[c for c in OHLCV_COLUMNS if c in df.columns]].copy()
        path = d / f"{self._safe_name(symbol)}-{timeframe}.csv"
        out.to_csv(path)
        return path

    def save_processed(
        self, symbol: str, timeframe: str, df: pd.DataFrame, quality: Optional[DataQualityReport] = None
    ) -> tuple[Path, Path]:
        """Store the transformed frame and its metadata (hash, provenance)."""
        d = self.processed_dir()
        d.mkdir(parents=True, exist_ok=True)
        name = f"{self._safe_name(symbol)}-{timeframe}"
        path = d / f"{name}.csv"
        meta_path = d / f"{name}.meta.json"
        df.to_csv(path)
        meta = {
            "symbol": symbol,
            "timeframe": timeframe,
            "exchange": self.exchange,
            "rows": int(len(df)),
            "start": df.index[0].isoformat() if len(df) else None,
            "end": df.index[-1].isoformat() if len(df) else None,
            "data_hash": frame_hash(df),
            "dataset_version": dataset_version(df, timeframe, symbol),
            "order_flow_source": df.attrs.get("order_flow_source", PROVENANCE_UNAVAILABLE),
            "provenance": df.attrs.get("provenance", {}),
            "saved_at": _utc_now().isoformat(),
            "quality": quality.to_dict() if quality is not None else None,
        }
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        return path, meta_path

    def load(self, symbol: str, timeframe: str, processed: bool = True) -> pd.DataFrame:
        d = self.processed_dir() if processed else self.raw_dir()
        path = d / f"{self._safe_name(symbol)}-{timeframe}.csv"
        if not path.exists():
            raise FileNotFoundError(f"No dataset at {path}")
        df = pd.read_csv(path, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True)
        df.index.name = "timestamp"
        if processed:
            meta_path = path.with_suffix(".meta.json")
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
                df.attrs["provenance"] = meta.get("provenance", {})
                df.attrs["order_flow_source"] = meta.get(
                    "order_flow_source", PROVENANCE_UNAVAILABLE
                )
                df.attrs["dataset_version"] = meta.get("dataset_version", "")
        return df

    def load_meta(self, symbol: str, timeframe: str) -> dict[str, Any]:
        meta_path = self.processed_dir() / f"{self._safe_name(symbol)}-{timeframe}.meta.json"
        return json.loads(meta_path.read_text()) if meta_path.exists() else {}

    def list_datasets(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for meta_path in sorted(self.processed_dir().glob("*.meta.json")):
            try:
                meta = json.loads(meta_path.read_text())
                meta["file"] = str(meta_path.with_suffix("").with_suffix(".csv"))
                out.append(meta)
            except (OSError, json.JSONDecodeError):
                continue
        return out


def load_frozen_csv(path: str | Path, symbol: str, timeframe: str) -> pd.DataFrame:
    """Load a frozen Binance CSV (<SYMBOL>-<tf>.csv) with a UTC index."""
    df = pd.read_csv(path)
    if "open_time" in df.columns:
        ts = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    elif "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], utc=True)
    else:
        ts = pd.to_datetime(df.iloc[:, 0], utc=True)
    df = df.drop(columns=[c for c in ("open_time", "close_time", "timestamp") if c in df.columns])
    df.index = pd.DatetimeIndex(ts, name="timestamp")
    keep = [c for c in ("open", "high", "low", "close", "volume", "taker_buy_volume") if c in df.columns]
    return prepare_ohlcv(df[keep], timeframe)


def load_or_fetch(
    symbol: str, timeframe: str, *, limit: int = 1000, data_layer: Optional[DataLayer] = None,
    source: str = "auto",
) -> pd.DataFrame:
    """Load a processed local dataset or fetch public OHLCV (read-only).

    source: "local" | "exchange" | "auto" (local first).
    """
    layer = data_layer or DataLayer()
    safe = DataLayer._safe_name(symbol)
    local_path = layer.processed_dir() / f"{safe}-{timeframe}.csv"
    if source in ("local", "auto") and local_path.exists():
        return layer.load(symbol, timeframe)
    if source == "local":
        raise FileNotFoundError(f"No local dataset for {symbol} {timeframe}")
    from exchange_gateway import ExchangeGateway
    gw = ExchangeGateway(stage="read_only")
    raw = gw.fetch_ohlcv(symbol, timeframe, limit=limit)
    return prepare_ohlcv(raw, timeframe)
