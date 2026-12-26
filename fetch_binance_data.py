"""Download Binance public monthly klines and build a frozen CSV.

Source: Binance public data files (data.binance.vision). No API key is needed.

What it does:
1. Downloads the monthly kline zip and its .CHECKSUM file for each month.
2. Checks the SHA-256 of the zip against the checksum file.
3. Merges the months, removes duplicate open times, sorts by time (UTC).
4. Drops candles that are still open at the freeze time (close_time > as_of).
5. Lists gaps. Gaps are not filled.
6. Writes a frozen CSV per symbol and timeframe, a SHA-256 data hash, and a
   manifest with the download date, row count, first and last bar, and gaps.

Run:
    python fetch_binance_data.py                       # BTC + ETH, 4h, 2024-01..last closed month
    python fetch_binance_data.py --timeframe 1h --start 2024-01 --end 2025-12
    python fetch_binance_data.py --symbols BTCUSDT --timeframe 4h --start 2024-01 --end 2026-11

Output (default):
    data/binance/raw/<market>/<tf>/<symbol>/<symbol>-<tf>-<YYYY-MM>.zip(.CHECKSUM)
    data/binance/frozen/<market>/<symbol>-<tf>.csv
    data/binance/frozen/<market>/<symbol>-<tf>.json      (meta + hash)
    data/binance/frozen/<market>/<symbol>-<tf>.csv.sha256
    data/binance/frozen/<market>/manifest.json

The data folder is ignored by git (.gitignore: data/).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import pandas as pd

BASE_URL = "https://data.binance.vision"
MARKET_PREFIX = {"um": "futures/um", "spot": "spot"}
DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT"]
DEFAULT_TIMEFRAME = "4h"

TF_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

# Binance Vision kline columns.
RAW_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]
FROZEN_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "close_time",
]


class DataError(RuntimeError):
    """Raised when the data cannot be trusted (bad checksum, bad file)."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def month_range(start: str, end: str) -> list[str]:
    """Return ['YYYY-MM', ...] from start to end, both included."""
    try:
        y0, m0 = (int(x) for x in start.split("-"))
        y1, m1 = (int(x) for x in end.split("-"))
    except ValueError as exc:
        raise ValueError(f"Bad month value: {start!r} or {end!r}. Use YYYY-MM.") from exc
    if not (1 <= m0 <= 12 and 1 <= m1 <= 12):
        raise ValueError(f"Bad month value: {start!r} or {end!r}. Use YYYY-MM.")
    a, b = y0 * 12 + (m0 - 1), y1 * 12 + (m1 - 1)
    if b < a:
        raise ValueError(f"end {end!r} is before start {start!r}")
    return [f"{(a + i) // 12:04d}-{(a + i) % 12 + 1:02d}" for i in range(b - a + 1)]


def last_closed_month(now: datetime) -> str:
    """Month before the current UTC month (the last month with a monthly zip)."""
    first = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return (first - timedelta(days=1)).strftime("%Y-%m")


def month_urls(market: str, symbol: str, tf: str, month: str, base_url: str = BASE_URL) -> tuple[str, str]:
    prefix = MARKET_PREFIX[market]
    name = f"{symbol}-{tf}-{month}.zip"
    url = f"{base_url}/data/{prefix}/monthly/klines/{symbol}/{tf}/{name}"
    return url, url + ".CHECKSUM"


def parse_checksum(text: str, filename: str) -> str:
    """Parse a .CHECKSUM file: '<sha256>  <filename>'."""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1].lstrip("*") == filename:
            digest = parts[0].lower()
            if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
                return digest
    raise DataError(f"No valid checksum for {filename} in checksum file")


def _download(url: str, timeout: float = 60.0) -> bytes:
    with urlopen(url, timeout=timeout) as resp:
        return resp.read()


def download_month(
    market: str,
    symbol: str,
    tf: str,
    month: str,
    raw_dir: Path,
    base_url: str = BASE_URL,
    attempts: int = 2,
) -> Path | None:
    """Download and verify one monthly zip. Return None when the file does not exist."""
    url, cs_url = month_urls(market, symbol, tf, month, base_url)
    name = f"{symbol}-{tf}-{month}.zip"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / name
    cs_path = raw_dir / (name + ".CHECKSUM")

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            cs_text = _download(cs_url).decode("utf-8", "replace")
            expected = parse_checksum(cs_text, name)
            data = _download(url)
            got = hashlib.sha256(data).hexdigest()
            if got != expected:
                raise DataError(
                    f"Checksum mismatch for {name}: expected {expected}, got {got} (try {attempt}/{attempts})"
                )
            zip_path.write_bytes(data)
            cs_path.write_text(cs_text)
            return zip_path
        except HTTPError as exc:
            if exc.code == 404:
                # Not published yet (for example the current month).
                return None
            last_error = exc
        except URLError as exc:
            last_error = exc
        except DataError as exc:
            last_error = exc
        if zip_path.exists():
            zip_path.unlink()
    raise DataError(f"Could not download {name}: {last_error}")


def _to_ms(series: pd.Series) -> pd.Series:
    """Convert an epoch time column to milliseconds. Detect s, ms or us."""
    v = pd.to_numeric(series, errors="raise").astype("int64")
    peak = int(v.abs().max()) if len(v) else 0
    if peak > 10**14:  # microseconds (Binance Vision uses us from 2025-01)
        return v // 1_000
    if peak > 10**11:  # milliseconds
        return v
    return v * 1_000  # seconds


def parse_kline_csv(text: str) -> pd.DataFrame:
    """Parse one Binance Vision kline CSV (with or without a header row)."""
    first = text.lstrip().splitlines()[0] if text.strip() else ""
    has_header = first.lower().startswith("open_time")
    if has_header:
        df = pd.read_csv(pd.io.common.StringIO(text))
    else:
        df = pd.read_csv(pd.io.common.StringIO(text), header=None, names=RAW_COLUMNS)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"Kline CSV misses columns: {missing}")
    df = df[RAW_COLUMNS].copy()
    df["open_time"] = pd.to_datetime(_to_ms(df["open_time"]), unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(_to_ms(df["close_time"]), unit="ms", utc=True)
    for c in FROZEN_COLUMNS:
        if c not in ("open_time", "close_time"):
            df[c] = pd.to_numeric(df[c], errors="raise")
    return df


def load_month_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise DataError(f"{path.name}: expected one CSV in zip, got {names}")
        text = z.read(names[0]).decode("utf-8")
    return parse_kline_csv(text)


def build_frozen(
    frames: list[pd.DataFrame],
    symbol: str,
    tf: str,
    as_of: datetime,
    months: list[str],
    raw_files: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Merge months, drop duplicates, drop open candles, list gaps.

    as_of: freeze time (UTC). A candle is kept only if close_time <= as_of.
    """
    if not frames:
        raise DataError(f"{symbol} {tf}: no data")
    bars = pd.concat(frames, ignore_index=True)
    bars = bars.sort_values("open_time", kind="mergesort")
    before = len(bars)
    bars = bars.drop_duplicates(subset="open_time", keep="last").reset_index(drop=True)
    duplicates = before - len(bars)

    as_of = as_of.astimezone(timezone.utc)
    open_mask = bars["close_time"] > as_of
    open_dropped = int(open_mask.sum())
    bars = bars.loc[~open_mask].reset_index(drop=True)
    if bars.empty:
        raise DataError(f"{symbol} {tf}: no closed candles at {as_of.isoformat()}")

    step = pd.Timedelta(milliseconds=TF_MS[tf])
    expected = pd.date_range(bars["open_time"].iloc[0], bars["open_time"].iloc[-1], freq=step)
    have = set(bars["open_time"])
    missing = [t for t in expected if t not in have]

    gap_ranges = []
    if missing:
        start = prev = missing[0]
        count = 1
        for t in missing[1:]:
            if t - prev == step:
                prev = t
                count += 1
            else:
                gap_ranges.append(
                    {"from": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "to": prev.strftime("%Y-%m-%dT%H:%M:%SZ"), "bars": count}
                )
                start = prev = t
                count = 1
        gap_ranges.append(
            {"from": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "to": prev.strftime("%Y-%m-%dT%H:%M:%SZ"), "bars": count}
        )

    out = bars[FROZEN_COLUMNS].copy()
    out["open_time"] = out["open_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out["close_time"] = out["close_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    meta = {
        "symbol": symbol,
        "timeframe": tf,
        "rows": int(len(out)),
        "first_open_time": out["open_time"].iloc[0],
        "last_open_time": out["open_time"].iloc[-1],
        "last_close_time": out["close_time"].iloc[-1],
        "as_of": as_of.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "months": months,
        "duplicates_dropped": int(duplicates),
        "open_candles_dropped": open_dropped,
        "missing_bars": int(len(missing)),
        "gap_ranges": gap_ranges,
        "raw_sha256": raw_files or {},
    }
    return out, meta


def freeze_csv(df: pd.DataFrame, freeze_dir: Path, symbol: str, tf: str, market: str) -> tuple[Path, str]:
    """Write the frozen CSV. Return (path, sha256)."""
    freeze_dir.mkdir(parents=True, exist_ok=True)
    path = freeze_dir / f"{symbol}-{tf}.csv"
    df.to_csv(path, index=False, lineterminator="\n")
    digest = sha256_file(path)
    (freeze_dir / f"{symbol}-{tf}.csv.sha256").write_text(f"{digest}  {path.name}\n")
    return path, digest


def _update_manifest(manifest_path: Path, key: str, entry: dict) -> None:
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            manifest = {}
    else:
        manifest = {}
    manifest.setdefault("files", {})[key] = entry
    manifest["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def fetch(
    symbols: list[str],
    timeframe: str,
    start: str,
    end: str,
    out_dir: Path,
    market: str = "um",
    as_of: datetime | None = None,
    base_url: str = BASE_URL,
    log=print,
) -> dict:
    """Download, verify and freeze. Return the manifest entries."""
    if timeframe not in TF_MS:
        raise ValueError(f"Unknown timeframe {timeframe!r}. Use one of {sorted(TF_MS)}.")
    if market not in MARKET_PREFIX:
        raise ValueError(f"Unknown market {market!r}. Use one of {sorted(MARKET_PREFIX)}.")
    as_of = (as_of or datetime.now(timezone.utc)).astimezone(timezone.utc)
    months = month_range(start, end)

    raw_root = out_dir / "raw" / market / timeframe
    freeze_dir = out_dir / "frozen" / market
    manifest_path = freeze_dir / "manifest.json"
    results: dict[str, dict] = {}

    for symbol in symbols:
        frames = []
        used_months = []
        raw_hashes = {}
        for month in months:
            path = download_month(market, symbol, timeframe, month, raw_root / symbol, base_url=base_url)
            if path is None:
                log(f"{symbol} {timeframe} {month}: not published, skip")
                continue
            digest = sha256_file(path)
            raw_hashes[path.name] = digest
            frames.append(load_month_zip(path))
            used_months.append(month)
            log(f"{symbol} {timeframe} {month}: ok ({digest[:12]})")

        df, meta = build_frozen(frames, symbol, timeframe, as_of, used_months, raw_hashes)
        csv_path, data_hash = freeze_csv(df, freeze_dir, symbol, timeframe, market)
        meta.update(
            {
                "market": market,
                "source": f"{base_url}/data/{MARKET_PREFIX[market]}/monthly/klines/{symbol}/{timeframe}/",
                "csv": csv_path.name,
                "sha256": data_hash,
                "frozen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
        (freeze_dir / f"{symbol}-{timeframe}.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        _update_manifest(manifest_path, f"{market}:{symbol}:{timeframe}", meta)
        results[f"{market}:{symbol}:{timeframe}"] = meta

        log(
            f"{symbol} {timeframe}: rows={meta['rows']} "
            f"{meta['first_open_time']}..{meta['last_open_time']} "
            f"missing={meta['missing_bars']} open_dropped={meta['open_candles_dropped']} "
            f"sha256={data_hash}"
        )
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download Binance public monthly klines and freeze a CSV.")
    p.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS, help="Binance symbols (default: BTCUSDT ETHUSDT)")
    p.add_argument("--timeframe", default=DEFAULT_TIMEFRAME, choices=sorted(TF_MS), help="Bar size (default: 4h)")
    p.add_argument("--start", default="2024-01", help="First month, YYYY-MM (default: 2024-01)")
    p.add_argument("--end", default=None, help="Last month, YYYY-MM (default: last closed month)")
    p.add_argument("--market", default="um", choices=sorted(MARKET_PREFIX), help="um = USDT-M perpetual (default)")
    p.add_argument("--out", default="data/binance", help="Output folder (default: data/binance)")
    p.add_argument("--now", default=None, help="Freeze time, ISO UTC (default: current time). For a repeat run.")
    p.add_argument("--base-url", default=BASE_URL, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    now = datetime.now(timezone.utc)
    if args.now:
        now = datetime.fromisoformat(args.now.replace("Z", "+00:00"))
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
    end = args.end or last_closed_month(now)
    try:
        fetch(
            symbols=args.symbols,
            timeframe=args.timeframe,
            start=args.start,
            end=end,
            out_dir=Path(args.out),
            market=args.market,
            as_of=now,
            base_url=args.base_url,
        )
    except (DataError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
