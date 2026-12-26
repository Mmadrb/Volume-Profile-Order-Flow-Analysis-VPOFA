"""Tests for fetch_binance_data.py. No network: local files and a local HTTP server."""

import hashlib
import io
import json
import threading
import zipfile
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest

import fetch_binance_data as fbd

HEADER = (
    "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
    "taker_buy_volume,taker_buy_quote_volume,ignore"
)


def _rows(start_ms: int, n: int, tf_ms: int, price: float = 100.0) -> list[list]:
    rows = []
    for i in range(n):
        ot = start_ms + i * tf_ms
        ct = ot + tf_ms - 1
        rows.append([ot, price, price + 1, price - 1, price + 0.5, 10.0, ct, 1000.0, 5, 4.0, 400.0, 0])
    return rows


def _csv(rows, with_header=True) -> str:
    lines = [HEADER] if with_header else []
    for r in rows:
        lines.append(",".join(str(x) for x in r))
    return "\n".join(lines) + "\n"


def _zip_bytes(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, text)
    return buf.getvalue()


def test_parse_header_and_no_header_microseconds():
    # 2025-01-01 00:00 UTC in microseconds, no header row.
    us = 1735689600 * 1_000_000
    rows = _rows(us, 3, fbd.TF_MS["4h"] * 1000)
    df = fbd.parse_kline_csv(_csv(rows, with_header=False))
    assert len(df) == 3
    assert list(df.columns) == fbd.RAW_COLUMNS
    assert df["open_time"].iloc[0] == pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
    assert df["close_time"].iloc[0] == pd.Timestamp("2025-01-01 03:59:59.999", tz="UTC")

    ms = 1704067200 * 1000
    rows = _rows(ms, 2, fbd.TF_MS["4h"])
    df2 = fbd.parse_kline_csv(_csv(rows, with_header=True))
    assert df2["open_time"].iloc[1] == pd.Timestamp("2024-01-01 04:00:00", tz="UTC")


def test_checksum_parse_and_verify(tmp_path):
    name = "BTCUSDT-4h-2024-01.zip"
    data = b"abc"
    digest = hashlib.sha256(data).hexdigest()
    text = f"{digest}  {name}\n"
    assert fbd.parse_checksum(text, name) == digest
    with pytest.raises(fbd.DataError):
        fbd.parse_checksum("not-a-checksum", name)
    with pytest.raises(fbd.DataError):
        fbd.parse_checksum(f"{'0' * 64}  OTHER.zip\n", name)


def test_build_frozen_drops_open_candle_dedupes_and_lists_gaps():
    ms = 1704067200 * 1000 - 4 * fbd.TF_MS["1h"]  # 2023-12-31 20:00 UTC
    rows = _rows(ms, 5, fbd.TF_MS["1h"])  # 20:00, 21:00, 22:00, 23:00, 00:00
    rows.append(rows[0])  # duplicate
    frame = fbd.parse_kline_csv(_csv(rows))
    # Freeze at 2024-01-01 00:30 UTC: last bar (00:00, close 00:59:59) is open.
    as_of = datetime(2024, 1, 1, 0, 30, tzinfo=timezone.utc)
    out, meta = fbd.build_frozen([frame], "BTCUSDT", "1h", as_of, ["2023-12", "2024-01"], {"a.zip": "x"})

    assert list(out.columns) == fbd.FROZEN_COLUMNS
    assert meta["rows"] == 4
    assert meta["duplicates_dropped"] == 1
    assert meta["open_candles_dropped"] == 1
    assert meta["last_open_time"] == "2023-12-31T23:00:00Z"
    assert out["open_time"].iloc[-1] == "2023-12-31T23:00:00Z"
    assert meta["missing_bars"] == 0
    assert meta["gap_ranges"] == []

    # A gap: drop the 21:00 bar inside the range.
    gap_rows = _rows(ms, 5, fbd.TF_MS["1h"])
    gap_rows.pop(1)
    frame2 = fbd.parse_kline_csv(_csv(gap_rows))
    out2, meta2 = fbd.build_frozen([frame2], "BTCUSDT", "1h", as_of, ["2024-01"])
    assert meta2["rows"] == 3
    assert meta2["missing_bars"] == 1
    assert meta2["gap_ranges"] == [{"from": "2023-12-31T21:00:00Z", "to": "2023-12-31T21:00:00Z", "bars": 1}]
    # Gaps are not filled.
    assert "2023-12-31T21:00:00Z" not in set(out2["open_time"])


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):  # noqa: D401 - silence test server
        pass


def _serve(directory: Path):
    handler = partial(_QuietHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server


def test_fetch_verifies_checksum_and_writes_hash_and_manifest(tmp_path):
    # Build a fake data.binance.vision tree with two months for two symbols.
    site = tmp_path / "site"
    for symbol in ("BTCUSDT", "ETHUSDT"):
        d = site / "data" / "futures" / "um" / "monthly" / "klines" / symbol / "4h"
        d.mkdir(parents=True)
        for month, base in (("2024-01", 1704067200), ("2024-02", 1706745600)):
            name = f"{symbol}-4h-{month}.zip"
            rows = _rows(base * 1000, 186 if month == "2024-01" else 174, fbd.TF_MS["4h"])
            data = _zip_bytes(f"{symbol}-4h-{month}.csv", _csv(rows))
            (d / name).write_bytes(data)
            (d / (name + ".CHECKSUM")).write_text(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
    # One wrong checksum: must fail after retries.
    d = site / "data" / "futures" / "um" / "monthly" / "klines" / "BTCUSDT" / "4h"
    good = (d / "BTCUSDT-4h-2024-02.zip").read_bytes()
    (d / "BTCUSDT-4h-2024-02.zip.CHECKSUM").write_text(f"{'1' * 64}  BTCUSDT-4h-2024-02.zip\n")

    server = _serve(site)
    out_dir = tmp_path / "out"
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with pytest.raises(fbd.DataError, match="Checksum mismatch"):
            fbd.download_month("um", "BTCUSDT", "4h", "2024-02", out_dir / "raw", base_url=base)
        assert not (out_dir / "raw" / "BTCUSDT-4h-2024-02.zip").exists()

        # Restore the checksum, add an unpublished month, then fetch.
        (d / "BTCUSDT-4h-2024-02.zip.CHECKSUM").write_text(
            f"{hashlib.sha256(good).hexdigest()}  BTCUSDT-4h-2024-02.zip\n"
        )
        res = fbd.fetch(
            ["BTCUSDT"], "4h", "2024-01", "2024-03",
            out_dir, as_of=datetime(2024, 3, 15, tzinfo=timezone.utc), base_url=base, log=lambda *a: None,
        )
    finally:
        server.shutdown()
        server.server_close()

    key = "um:BTCUSDT:4h"
    meta = res[key]
    csv_path = out_dir / "frozen" / "um" / "BTCUSDT-4h.csv"
    assert csv_path.exists()
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert meta["sha256"] == digest
    assert meta["rows"] == 186 + 174
    assert meta["months"] == ["2024-01", "2024-02"]
    assert meta["open_candles_dropped"] == 0
    assert meta["missing_bars"] == 0
    assert len(meta["raw_sha256"]) == 2

    saved = json.loads((out_dir / "frozen" / "um" / "BTCUSDT-4h.json").read_text())
    assert saved["sha256"] == digest
    manifest = json.loads((out_dir / "frozen" / "um" / "manifest.json").read_text())
    assert manifest["files"][key]["sha256"] == digest
    sidecar = (out_dir / "frozen" / "um" / "BTCUSDT-4h.csv.sha256").read_text().split()
    assert sidecar == [digest, "BTCUSDT-4h.csv"]

    df = pd.read_csv(csv_path)
    assert df["open_time"].is_monotonic_increasing
    assert df["open_time"].iloc[0] == "2024-01-01T00:00:00Z"
    assert df["open_time"].iloc[-1] == "2024-02-29T20:00:00Z"


def test_month_range_and_last_closed_month():
    assert fbd.month_range("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]
    with pytest.raises(ValueError):
        fbd.month_range("2025-02", "2025-01")
    now = datetime(2026, 12, 26, 13, 0, tzinfo=timezone.utc)
    assert fbd.last_closed_month(now) == "2026-11"
    assert fbd.last_closed_month(datetime(2026, 1, 1, tzinfo=timezone.utc)) == "2025-12"
