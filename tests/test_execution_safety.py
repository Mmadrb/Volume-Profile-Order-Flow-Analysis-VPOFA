"""v4.3.1 Phase 3 tests: order state machine, protective orders, reconcile, metrics."""

import json
import sqlite3
import threading

import pytest

import execution_service as es


class FakeExchange:
    """Small fake ccxt-like client for the testnet path."""

    def __init__(self, fill_price=100.0, filled_ratio=1.0, order_status="closed",
                 fail_types=(), fail_submit=False):
        self.fill_price = fill_price
        self.filled_ratio = filled_ratio
        self.order_status = order_status
        self.fail_types = set(fail_types)
        self.fail_submit = fail_submit
        self.orders: list[dict] = []
        self.cancelled: list[str] = []
        self.filled_orders: dict[str, dict] = {}
        self.next_id = 1
        self.ticker = 100.0

    def set_sandbox_mode(self, on):
        pass

    def fetch_ticker(self, symbol):
        return {"last": self.ticker}

    def create_order(self, symbol, type_, side, amount, price=None, params=None):
        params = params or {}
        if self.fail_submit and type_ == "market" and not params.get("reduceOnly"):
            raise RuntimeError("exchange down")
        if type_ in self.fail_types:
            raise RuntimeError(f"{type_} rejected")
        oid = f"oid{self.next_id}"
        self.next_id += 1
        entry = {"id": oid, "symbol": symbol, "type": type_, "side": side,
                 "amount": amount, "params": dict(params)}
        self.orders.append(entry)
        filled = amount * self.filled_ratio
        return {
            "id": oid, "status": self.order_status, "average": self.fill_price,
            "filled": filled,
        }

    def fetch_order(self, order_id, symbol, params=None):
        params = params or {}
        if order_id is None:
            ocid = params.get("origClientOrderId")
            return self._pending_replies[ocid]
        if order_id in self.filled_orders:
            info = self.filled_orders[order_id]
            return {"id": order_id, "status": info.get("status", "closed"),
                    "filled": info.get("filled", 1.0),
                    "average": info.get("average"), "price": info.get("average")}
        return {"id": order_id, "status": "open", "filled": 0, "average": None}

    _pending_replies: dict = {}

    def cancel_order(self, order_id, symbol):
        self.cancelled.append(order_id)


def _testnet_cfg(tmp_path, monkeypatch, **env):
    base = {
        "VPOFA_EXEC_DB": str(tmp_path / "exec.db"),
        "VPOFA_EXEC_TOKEN": "tok",
        "VPOFA_EXEC_ADMIN_TOKEN": "adm",
        "VPOFA_EXEC_MODE": "testnet",
        "VPOFA_EXEC_APPROVE_TESTNET": "YES",
        "VPOFA_API_KEY": "key",
        "VPOFA_API_SECRET": "secret",
        "VPOFA_EXEC_SYMBOLS": "BTC/USDT,ETH/USDT",
        "VPOFA_EXEC_MAX_RISK_USD": "50",
        "VPOFA_EXEC_MAX_POSITION_USD": "500",
        "VPOFA_EXEC_MAX_OPEN_POSITIONS": "1",
        "VPOFA_EXEC_MAX_DAILY_LOSS_USD": "100",
        "VPOFA_EXEC_MAX_DEVIATION_PCT": "1.0",
        "VPOFA_EXEC_MAX_ORDERS_PER_MIN": "100",
        "VPOFA_EXEC_SLIPPAGE_BPS": "5",
    }
    base.update(env)
    for k, v in base.items():
        monkeypatch.setenv(k, v)
    return es.Config()


def _body(**over):
    b = {"symbol": "BTC/USDT", "side": "BUY", "price": 100.0, "stop": 98.0,
         "take_profit": 106.0, "reference_price": 100.0, "source": "test"}
    b.update(over)
    return b


def _paper_service(tmp_path, monkeypatch, **env):
    monkeypatch.setenv("VPOFA_EXEC_DB", str(tmp_path / "exec.db"))
    monkeypatch.setenv("VPOFA_EXEC_TOKEN", "tok")
    monkeypatch.setenv("VPOFA_EXEC_MODE", "paper")
    monkeypatch.setenv("VPOFA_EXEC_SYMBOLS", "BTC/USDT,ETH/USDT")
    monkeypatch.setenv("VPOFA_EXEC_MAX_RISK_USD", "50")
    monkeypatch.setenv("VPOFA_EXEC_MAX_POSITION_USD", "500")
    monkeypatch.setenv("VPOFA_EXEC_MAX_OPEN_POSITIONS", "1")
    monkeypatch.setenv("VPOFA_EXEC_MAX_DAILY_LOSS_USD", "100")
    monkeypatch.setenv("VPOFA_EXEC_MAX_DEVIATION_PCT", "1.0")
    monkeypatch.setenv("VPOFA_EXEC_MAX_ORDERS_PER_MIN", "100")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("VPOFA_EXEC_APPROVE_TESTNET", raising=False)
    return es.ExecutionService(es.Config())


# ── order state machine (C6, C7) ─────────────────────────────────────────────

def test_same_client_order_id_two_threads_creates_one_order(tmp_path, monkeypatch):
    svc = _paper_service(tmp_path, monkeypatch)
    body = _body(client_order_id="dec-1")
    results: list = []

    def worker():
        results.append(svc.place_order(dict(body)))

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 2
    assert all(code == 200 and payload.get("ok") for code, payload in results)
    trades = svc.store.all_trades()
    assert len(trades) == 1
    assert svc.store.trade_by_client_order_id("dec-1") is not None
    assert svc.store.metrics()["duplicates"] >= 1


def test_cap_is_reserved_atomically_under_two_threads(tmp_path, monkeypatch):
    svc = _paper_service(tmp_path, monkeypatch)
    bodies = [
        _body(symbol="BTC/USDT", client_order_id="a"),
        _body(symbol="ETH/USDT", client_order_id="b"),
    ]
    results: list = []

    def worker(b):
        results.append(svc.place_order(dict(b)))

    threads = [threading.Thread(target=worker, args=(b,)) for b in bodies]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    codes = sorted(code for code, _ in results)
    assert codes == [200, 400]
    assert len(svc.store.open_trades()) == 1
    rejected = [p for code, p in results if code == 400][0]
    assert "Max open positions" in rejected["reason"] or "already exists" in rejected["reason"]


def test_pending_row_holds_the_slot_until_resolved(tmp_path, monkeypatch):
    svc = _paper_service(tmp_path, monkeypatch, VPOFA_EXEC_MAX_OPEN_POSITIONS="3")
    tid = svc.store.reserve_order(
        {"symbol": "BTC/USDT", "side": "BUY", "qty": 1.0, "planned_price": 100.0,
         "stop": 98.0, "tp": 106.0, "source": "test", "client_order_id": "p1"},
        svc.cfg.max_open_positions, svc.cfg.max_daily_loss_usd,
    )
    assert svc.store.trade_by_id(tid)["status"] == "PENDING"
    # A PENDING row counts as open and blocks another order for the symbol.
    code, payload = svc.place_order(_body(symbol="BTC/USDT", client_order_id="p2"))
    assert code == 400 and "already exists" in payload["reason"]
    # Paper reconcile fills the PENDING row at its planned price.
    rec = svc.reconcile()
    assert rec["ok"] is True
    row = svc.store.trade_by_id(tid)
    assert row["status"] == "OPEN" and row["entry"] == pytest.approx(100.0)


def test_exchange_failure_marks_row_failed_and_releases_slot(tmp_path, monkeypatch):
    cfg = _testnet_cfg(tmp_path, monkeypatch)
    fake = FakeExchange(fail_submit=True)
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    svc = es.ExecutionService(cfg)
    code, payload = svc.place_order(_body(client_order_id="x1"))
    assert code == 500 and payload["ok"] is False
    row = svc.store.trade_by_client_order_id("x1")
    assert row["status"] == "FAILED" and row["entry"] is None
    assert svc.store.open_trades() == []
    assert fake.orders == []          # entry failed, no protective orders


# ── protective orders and fill safety (C4, C5) ───────────────────────────────

def test_testnet_entry_places_reduce_only_stop_and_tp(tmp_path, monkeypatch):
    cfg = _testnet_cfg(tmp_path, monkeypatch)
    fake = FakeExchange(fill_price=100.05)
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    svc = es.ExecutionService(cfg)
    code, payload = svc.place_order(_body(client_order_id="oid-1"))
    assert code == 200 and payload["ok"], payload
    trade = payload["trade"]
    assert trade["status"] == "OPEN"
    assert trade["entry"] == pytest.approx(100.05)
    assert trade["fill_qty"] == pytest.approx(trade["qty"])
    assert trade["planned_price"] == pytest.approx(100.0)
    assert trade["stop_order_id"] and trade["tp_order_id"]
    assert trade["exchange_order_id"]

    types = [o["type"] for o in fake.orders]
    assert types == ["market", "STOP_MARKET", "TAKE_PROFIT_MARKET"]
    entry = fake.orders[0]
    assert entry["params"].get("newClientOrderId") == es._exchange_client_id("oid-1")
    stop_o = fake.orders[1]
    assert stop_o["side"] == "sell" and stop_o["amount"] == pytest.approx(trade["qty"])
    assert stop_o["params"]["reduceOnly"] is True
    assert stop_o["params"]["stopPrice"] == pytest.approx(98.0)
    tp_o = fake.orders[2]
    assert tp_o["params"]["reduceOnly"] is True
    assert tp_o["params"]["stopPrice"] == pytest.approx(106.0)


def test_protective_stop_failure_closes_position_and_sets_kill_switch(tmp_path, monkeypatch):
    cfg = _testnet_cfg(tmp_path, monkeypatch)
    fake = FakeExchange(fill_price=100.05, fail_types=("STOP_MARKET",))
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    svc = es.ExecutionService(cfg)
    code, payload = svc.place_order(_body(client_order_id="oid-2"))
    assert code == 500 and payload["ok"] is False
    assert "Protective stop failed" in payload["reason"]
    # Entry market order + emergency reduce-only market close.
    markets = [o for o in fake.orders if o["type"] == "market"]
    assert len(markets) == 2
    assert markets[1]["side"] == "sell" and markets[1]["params"].get("reduceOnly") is True
    assert svc.store.account()["halted"] is True
    row = svc.store.trade_by_client_order_id("oid-2")
    assert row["status"] == "FAILED"
    assert svc.store.open_trades() == []


def test_fill_risk_over_budget_closes_position(tmp_path, monkeypatch):
    cfg = _testnet_cfg(tmp_path, monkeypatch, VPOFA_EXEC_MAX_RISK_USD="20")
    # Huge adverse fill: entry 90 with stop 98 is far from the planned 100/98.
    fake = FakeExchange(fill_price=90.0)
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    svc = es.ExecutionService(cfg)
    code, payload = svc.place_order(
        _body(client_order_id="oid-3", reference_price=100.0)
    )
    assert code == 400 and "exceeds max risk" in payload["reason"]
    markets = [o for o in fake.orders if o["type"] == "market"]
    assert len(markets) == 2 and markets[1]["params"].get("reduceOnly") is True
    row = svc.store.trade_by_client_order_id("oid-3")
    assert row["status"] == "FAILED"


def test_partial_fill_updates_qty_and_still_fills_closed_order(tmp_path, monkeypatch):
    cfg = _testnet_cfg(tmp_path, monkeypatch)
    fake = FakeExchange(fill_price=100.05, filled_ratio=0.5, order_status="closed")
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    svc = es.ExecutionService(cfg)
    code, payload = svc.place_order(_body(client_order_id="pf-1"))
    assert code == 200 and payload["ok"]
    t = payload["trade"]
    assert t["status"] == "OPEN"
    assert t["fill_qty"] == pytest.approx(t["qty"])
    stop_o = [o for o in fake.orders if o["type"] == "STOP_MARKET"][0]
    assert stop_o["amount"] == pytest.approx(t["qty"])   # protective qty = filled qty


def test_partial_open_order_is_marked_unknown_and_blocks_symbol(tmp_path, monkeypatch):
    cfg = _testnet_cfg(tmp_path, monkeypatch, VPOFA_EXEC_MAX_OPEN_POSITIONS="3")
    fake = FakeExchange(fill_price=100.05, filled_ratio=0.5, order_status="partially_filled")
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    svc = es.ExecutionService(cfg)
    code, payload = svc.place_order(_body(client_order_id="pf-2"))
    assert code == 200 and payload.get("unknown") is True
    row = svc.store.trade_by_client_order_id("pf-2")
    assert row["status"] == "UNKNOWN"
    # A partially filled real position must still have protective orders.
    assert row["stop_order_id"] and row["tp_order_id"]
    assert row["fill_qty"] == pytest.approx(row["qty"])
    assert row["entry"] == pytest.approx(100.05)
    assert any(o["type"] == "STOP_MARKET" for o in fake.orders)
    assert any(o["type"] == "TAKE_PROFIT_MARKET" for o in fake.orders)
    code2, payload2 = svc.place_order(_body(client_order_id="pf-3"))
    assert code2 == 400
    assert ("already exists" in payload2["reason"]
            or "Max open positions" in payload2["reason"])


# ── reconcile (M9) ───────────────────────────────────────────────────────────

def test_reconcile_resolves_pending_rows_from_exchange(tmp_path, monkeypatch):
    cfg = _testnet_cfg(tmp_path, monkeypatch, VPOFA_EXEC_MAX_OPEN_POSITIONS="5",
                       VPOFA_EXEC_SYMBOLS="BTC/USDT,ETH/USDT,SOL/USDT")
    fake = FakeExchange()
    fake._pending_replies = {
        es._exchange_client_id("r-filled"): {"status": "closed", "filled": 2.0,
                                             "average": 101.0, "id": "ex1"},
        es._exchange_client_id("r-cancel"): {"status": "canceled", "filled": 0.0},
        es._exchange_client_id("r-open"): {"status": "open", "filled": 0.0},
    }
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    svc = es.ExecutionService(cfg)
    for cid, sym in (("r-filled", "BTC/USDT"), ("r-cancel", "ETH/USDT"), ("r-open", "SOL/USDT")):
        svc.store.reserve_order(
            {"symbol": sym, "side": "BUY", "qty": 2.0, "planned_price": 100.0,
             "stop": 98.0, "tp": 106.0, "source": "test", "client_order_id": cid},
            svc.cfg.max_open_positions, svc.cfg.max_daily_loss_usd,
        )
    rec = svc.reconcile()
    assert rec["ok"] is True
    assert any(m.get("status") == "open" for m in rec["mismatches"])
    # The OPEN row from the reconcile has no stop order id yet -> also a mismatch.
    assert any("stop" in str(m.get("issue", "")) for m in rec["mismatches"])
    filled = svc.store.trade_by_client_order_id("r-filled")
    assert filled["status"] == "OPEN" and filled["entry"] == pytest.approx(101.0)
    assert filled["fill_qty"] == pytest.approx(2.0)
    assert svc.store.trade_by_client_order_id("r-cancel")["status"] == "CANCELLED"
    assert svc.store.trade_by_client_order_id("r-open")["status"] == "PENDING"
    assert svc.store.metrics()["reconcile_mismatches"] >= 1


# ── metrics and DNS migration ────────────────────────────────────────────────

def test_metrics_endpoint_and_counts(tmp_path, monkeypatch):
    svc = _paper_service(tmp_path, monkeypatch)
    svc.place_order(_body(client_order_id="m1"))
    svc.place_order(_body(client_order_id="m1"))          # duplicate
    svc.place_order(_body(client_order_id="m2"))          # rejected: max positions
    m = svc.metrics()
    assert m["orders"] == 1
    assert m["duplicates"] >= 1
    assert m["rejects"] >= 1
    assert m["by_status"].get("OPEN") == 1
    assert "reconcile_mismatches" in m


def test_testnet_mark_needs_exchange_confirmation_before_closing(tmp_path, monkeypatch):
    """Testnet /mark must not close a DB row from candle high/low alone."""
    cfg = _testnet_cfg(tmp_path, monkeypatch)
    fake = FakeExchange(fill_price=100.05)
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    svc = es.ExecutionService(cfg)
    code, payload = svc.place_order(_body(client_order_id="tm-1"))
    assert code == 200 and payload["ok"], payload
    tid = payload["trade"]["id"]
    stop_id = payload["trade"]["stop_order_id"]
    # A bar touches stop and target, but the exchange reports both orders open.
    code, m = svc.mark({"bars": {"BTC/USDT:1h": {"high": 200.0, "low": 1.0}}})
    assert code == 200 and m["closed"] == [] and m["confirmed_by_exchange"] is True
    assert svc.store.trade_by_id(tid)["status"] == "OPEN"
    # Exchange confirms the stop order filled: now the row closes at the exchange price.
    fake.filled_orders[stop_id] = {"average": 97.9, "filled": 1.0, "status": "closed"}
    code, m2 = svc.mark({"bars": {"BTC/USDT:1h": {"high": 200.0, "low": 1.0}}})
    assert [c["id"] for c in m2["closed"]] == [tid]
    row = svc.store.trade_by_id(tid)
    assert row["status"] == "CLOSED" and row["exit_reason"] == "SL"
    assert row["exit_price"] == pytest.approx(97.9)


def test_testnet_close_requires_confirmed_exchange_fill(tmp_path, monkeypatch):
    cfg = _testnet_cfg(tmp_path, monkeypatch)

    class _OpenCloseExchange(FakeExchange):
        def create_order(self, symbol, type_, side, amount, price=None, params=None):
            out = super().create_order(symbol, type_, side, amount, price, params)
            if params and params.get("reduceOnly") and type_ == "market":
                out["status"] = "open"
                out["filled"] = 0.0
                out["average"] = None
            return out

    fake = _OpenCloseExchange(fill_price=100.05)
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    svc = es.ExecutionService(cfg)
    code, payload = svc.place_order(_body(client_order_id="tc-1"))
    assert code == 200
    tid = payload["trade"]["id"]
    code, resp = svc.close({"trade_id": tid, "price": 100.5, "reason": "TIME_EXIT"})
    assert code == 502 and resp["ok"] is False
    assert svc.store.trade_by_id(tid)["status"] == "OPEN"


def test_old_trades_table_is_migrated(tmp_path, monkeypatch):
    db = tmp_path / "old_exec.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE account (id INTEGER PRIMARY KEY CHECK (id = 1), equity REAL NOT NULL, "
        "halted INTEGER NOT NULL DEFAULT 0);"
        "INSERT INTO account (id, equity, halted) VALUES (1, 10000, 0);"
        "CREATE TABLE trades (id INTEGER PRIMARY KEY AUTOINCREMENT, opened_at TEXT NOT NULL, "
        "closed_at TEXT, symbol TEXT NOT NULL, side TEXT NOT NULL, qty REAL NOT NULL, "
        "entry REAL NOT NULL, stop REAL NOT NULL, tp REAL, "
        "status TEXT NOT NULL DEFAULT 'OPEN', exit_price REAL, exit_reason TEXT, pnl REAL, "
        "fee REAL NOT NULL DEFAULT 0, source TEXT, client_order_id TEXT, mode TEXT NOT NULL);"
        "INSERT INTO trades (opened_at, symbol, side, qty, entry, stop, tp, status, fee, mode) "
        "VALUES ('2026-01-01 00:00:00 UTC', 'BTC/USDT', 'BUY', 1.0, 100.0, 98.0, 106.0, 'OPEN', 0.1, 'paper');"
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("VPOFA_EXEC_DB", str(db))
    monkeypatch.setenv("VPOFA_EXEC_MODE", "paper")
    monkeypatch.setenv("VPOFA_EXEC_TOKEN", "tok")
    cfg = es.Config()
    store = es.Store(cfg)
    rows = store.open_trades()
    assert len(rows) == 1 and rows[0]["entry"] == 100.0
    assert rows[0]["planned_price"] is None and rows[0]["fill_qty"] is None
    assert store.metrics()["by_status"].get("OPEN") == 1
    # The migrated table accepts the new fields.
    tid = store.insert_trade({"symbol": "ETH/USDT", "side": "SELL", "qty": 1.0,
                              "entry": 200.0, "planned_price": 200.0, "stop": 210.0})
    assert store.trade_by_id(tid)["status"] == "OPEN"
