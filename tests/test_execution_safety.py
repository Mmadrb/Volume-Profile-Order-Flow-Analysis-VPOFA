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
        self.next_id = 1
        self.ticker = 100.0
        self.triggered: dict[str, dict] = {}
        self.flat = False
        self.fail_close = False

    def set_sandbox_mode(self, on):
        pass

    def fetch_ticker(self, symbol):
        return {"last": self.ticker}

    def create_order(self, symbol, type_, side, amount, price=None, params=None):
        params = params or {}
        if self.fail_submit and type_ == "market" and not params.get("reduceOnly"):
            raise RuntimeError("exchange down")
        if self.fail_close and type_ == "market" and params.get("reduceOnly"):
            raise RuntimeError("close rejected")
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
        # Binance conditional orders are visible only with trigger=True.
        if not params.get("trigger"):
            raise RuntimeError("order does not exist")
        return self.triggered.get(order_id, {"id": order_id, "status": "open", "filled": 0})

    _pending_replies: dict = {}

    def cancel_order(self, order_id, symbol, params=None):
        assert (params or {}).get("trigger"), "conditional orders need trigger=True"
        self.cancelled.append(order_id)

    def fetch_positions(self, symbols):
        return [{"contracts": 0.0 if self.flat else 1.0}]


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
    # v4.3.2: the recovered fill gets its protective orders at once.
    assert [o["type"] for o in fake.orders] == ["STOP_MARKET", "TAKE_PROFIT_MARKET"]
    filled = svc.store.trade_by_client_order_id("r-filled")
    assert filled["status"] == "OPEN" and filled["entry"] == pytest.approx(101.0)
    assert filled["fill_qty"] == pytest.approx(2.0)
    assert filled["stop_order_id"] and filled["tp_order_id"]
    assert svc.store.trade_by_client_order_id("r-cancel")["status"] == "CANCELLED"
    assert svc.store.trade_by_client_order_id("r-open")["status"] == "PENDING"
    assert svc.store.metrics()["reconcile_mismatches"] >= 1


# ── exits on the exchange (v4.3.2) ───────────────────────────────────────────

def _open_testnet(tmp_path, monkeypatch, **env):
    cfg = _testnet_cfg(tmp_path, monkeypatch, **env)
    fake = FakeExchange(fill_price=100.0)
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    monkeypatch.setattr(es, "FILL_POLL_SECONDS", 0.0)
    svc = es.ExecutionService(cfg)
    code, payload = svc.place_order(_body(client_order_id="e1"))
    assert code == 200 and payload["trade"]["status"] == "OPEN", payload
    return svc, fake, payload["trade"]


def _closes(fake):
    return [o for o in fake.orders if o["type"] == "market" and o["params"].get("reduceOnly")]


@pytest.mark.parametrize("action", ["kill", "close"])
def test_kill_and_close_flatten_the_exchange_position(tmp_path, monkeypatch, action):
    svc, fake, t = _open_testnet(tmp_path, monkeypatch)
    fake.fill_price = 101.0
    if action == "kill":
        code, res = svc.kill({"close_all": True})
        assert res["errors"] == []
    else:
        code, res = svc.close({"trade_id": t["id"]})
    assert code == 200 and res["ok"] is True
    assert len(_closes(fake)) == 1
    assert _closes(fake)[0]["side"] == "sell" and _closes(fake)[0]["amount"] == t["qty"]
    assert _closes(fake)[0]["symbol"] == "BTC/USDT:USDT"
    assert set(fake.cancelled) == {t["stop_order_id"], t["tp_order_id"]}
    row = svc.store.trade_by_id(t["id"])
    assert row["status"] == "CLOSED" and row["exit_price"] == pytest.approx(101.0)


@pytest.mark.parametrize("action", ["kill", "close"])
def test_failed_exit_keeps_row_open_and_stop_in_place(tmp_path, monkeypatch, action):
    svc, fake, t = _open_testnet(tmp_path, monkeypatch)
    fake.fail_close = True
    if action == "kill":
        _, res = svc.kill({"close_all": True})
        assert res["errors"][0]["id"] == t["id"] and res["closed"] == []
        assert svc.store.account()["halted"] is True
    else:
        code, res = svc.close({"trade_id": t["id"]})
        assert code == 500
    assert res["ok"] is False
    assert fake.cancelled == []
    assert svc.store.trade_by_id(t["id"])["status"] == "OPEN"


def test_partial_exit_is_not_recorded_as_closed(tmp_path, monkeypatch):
    svc, fake, t = _open_testnet(tmp_path, monkeypatch)
    fake.filled_ratio = 0.5
    code, res = svc.close({"trade_id": t["id"]})
    assert code == 500 and "still open" in res["reason"]
    assert svc.store.trade_by_id(t["id"])["status"] == "OPEN" and fake.cancelled == []


def test_exit_of_an_already_flat_position_closes_the_row(tmp_path, monkeypatch):
    svc, fake, t = _open_testnet(tmp_path, monkeypatch)
    fake.fail_close, fake.flat, fake.ticker = True, True, 99.0
    code, res = svc.close({"trade_id": t["id"]})
    assert code == 200 and res["trade"]["exit_price"] == pytest.approx(99.0)


@pytest.mark.parametrize("column,reason,price", [("stop_order_id", "SL", 97.9), ("tp_order_id", "TP", 106.1)])
def test_reconcile_and_mark_record_exchange_exits(tmp_path, monkeypatch, column, reason, price):
    svc, fake, t = _open_testnet(tmp_path, monkeypatch)
    # A price in the /mark body never closes a testnet trade by itself.
    _, res = svc.mark({"prices": {"BTC/USDT": 1.0}})
    assert res["closed"] == [] and svc.store.trade_by_id(t["id"])["status"] == "OPEN"
    # Triggered, but the fill is not confirmed: stay open and report it.
    fake.triggered[t[column]] = {"id": t[column], "status": "closed", "filled": 0}
    assert "not confirmed" in svc.reconcile()["mismatches"][0]["issue"]
    fake.triggered[t[column]] = {"id": t[column], "status": "closed", "filled": t["qty"],
                                 "average": None, "info": {"actualPrice": str(price)}}
    _, res = svc.mark({})
    assert [c["exit_reason"] for c in res["closed"]] == [reason]
    row = svc.store.trade_by_id(t["id"])
    assert row["status"] == "CLOSED" and row["exit_price"] == pytest.approx(price)
    assert t["tp_order_id" if reason == "SL" else "stop_order_id"] in fake.cancelled
    assert svc.place_order(_body(client_order_id="e2"))[0] == 200   # the slot is free again


def test_entry_timeout_keeps_the_slot_and_reconcile_protects_the_fill(tmp_path, monkeypatch):
    cfg = _testnet_cfg(tmp_path, monkeypatch)
    fake = FakeExchange(fill_price=100.0)
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    svc = es.ExecutionService(cfg)
    real_create = fake.create_order

    def _timeout(*a, **k):
        raise TimeoutError("read timed out")
    fake.create_order = _timeout
    code, res = svc.place_order(_body(client_order_id="to1"))
    assert code == 200 and res["unknown"] is True and res["trade"]["status"] == "PENDING"
    assert svc.place_order(_body(client_order_id="to2"))[0] == 400     # slot is held
    fake.create_order = real_create
    assert svc.reconcile()["mismatches"]                               # not visible yet
    assert svc.store.trade_by_client_order_id("to1")["status"] == "PENDING"
    fake._pending_replies = {es._exchange_client_id("to1"): {
        "id": "ex9", "status": "closed", "filled": 5.0, "average": 100.1}}
    assert svc.reconcile()["mismatches"] == []
    row = svc.store.trade_by_client_order_id("to1")
    assert row["status"] == "OPEN" and row["stop_order_id"] and row["entry"] == pytest.approx(100.1)


def test_order_the_exchange_never_received_is_released_after_the_grace_time(tmp_path, monkeypatch):
    ccxt = pytest.importorskip("ccxt")
    cfg = _testnet_cfg(tmp_path, monkeypatch)
    fake = FakeExchange()
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)

    def _missing(*a, **k):
        raise ccxt.OrderNotFound("no such order")
    fake.fetch_order = _missing
    svc = es.ExecutionService(cfg)
    tid = svc.store.reserve_order(
        {"symbol": "BTC/USDT", "side": "BUY", "qty": 1.0, "planned_price": 100.0, "stop": 98.0,
         "tp": 106.0, "client_order_id": "gone"}, 1, 100.0)
    svc.reconcile()
    assert svc.store.trade_by_id(tid)["status"] == "PENDING"
    monkeypatch.setattr(es, "NOT_FOUND_GRACE_SECONDS", -1.0)
    svc.reconcile()
    assert svc.store.trade_by_id(tid)["status"] == "FAILED"
    assert es._may_have_executed(ccxt.RequestTimeout("x"))
    assert not es._may_have_executed(ccxt.InsufficientFunds("x"))


def test_failed_emergency_close_holds_the_slot_and_halts(tmp_path, monkeypatch):
    cfg = _testnet_cfg(tmp_path, monkeypatch)
    fake = FakeExchange(fail_types=("STOP_MARKET",))
    fake.fail_close = True
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    svc = es.ExecutionService(cfg)
    code, res = svc.place_order(_body(client_order_id="u1"))
    assert code == 500 and "EMERGENCY CLOSE FAILED" in res["reason"]
    assert svc.store.trade_by_client_order_id("u1")["status"] == "UNKNOWN"
    assert svc.store.account()["halted"] is True


def test_rows_of_another_mode_never_reach_the_exchange(tmp_path, monkeypatch):
    paper = _paper_service(tmp_path, monkeypatch)
    code, res = paper.place_order(_body(client_order_id="pp"))
    assert code == 200
    cfg = _testnet_cfg(tmp_path, monkeypatch)
    fake = FakeExchange()
    monkeypatch.setattr(es, "_testnet_exchange", lambda cfg: fake)
    svc = es.ExecutionService(cfg)
    assert svc.reconcile()["mismatches"] == []
    assert svc.close({"trade_id": res["trade"]["id"]})[0] == 400
    assert svc.kill({"close_all": True})[1]["ok"] is False
    assert fake.orders == []


def test_testnet_uses_the_usdm_futures_client(tmp_path, monkeypatch):
    pytest.importorskip("ccxt")
    monkeypatch.delenv("VPOFA_EXCHANGE", raising=False)
    cfg = _testnet_cfg(tmp_path, monkeypatch)
    ex = es._testnet_exchange(cfg)
    assert ex.id == "binanceusdm" and "testnet" in ex.urls["api"]["fapiPrivate"]
    assert es._testnet_exchange(cfg) is ex
    assert es._exchange_symbol("BTC/USDT") == es._exchange_symbol("BTC/USDT:USDT") == "BTC/USDT:USDT"
    monkeypatch.setenv("VPOFA_EXCHANGE", "binance")
    with pytest.raises(es.RiskError):
        es._testnet_exchange(es.Config())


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
