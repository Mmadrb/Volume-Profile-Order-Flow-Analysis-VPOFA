"""Execution service tests (paper mode, HTTP API, hard risk limits)."""

import json
import threading
import urllib.error
import urllib.request

import pytest

import execution_service as es


class Client:
    def __init__(self, port: int, token: str = "test-token"):
        self.base = f"http://127.0.0.1:{port}"
        self.token = token

    def call(self, method: str, path: str, body=None, token: str | None = "default",
             admin_token: str | None = None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if token == "default":
            token = self.token
        if token:
            req.add_header("X-Auth-Token", token)
        if admin_token:
            req.add_header("X-Admin-Token", admin_token)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode())


@pytest.fixture
def make_service(tmp_path, monkeypatch):
    started = []

    def _make(**env):
        base = {
            "VPOFA_EXEC_DB": str(tmp_path / "exec.db"),
            "VPOFA_EXEC_TOKEN": "test-token",
            "VPOFA_EXEC_ADMIN_TOKEN": "admin-token",
            "VPOFA_EXEC_MODE": "paper",
            "VPOFA_EXEC_MAX_RISK_USD": "50",
            "VPOFA_EXEC_MAX_POSITION_USD": "500",
            "VPOFA_EXEC_MAX_OPEN_POSITIONS": "1",
            "VPOFA_EXEC_MAX_DAILY_LOSS_USD": "100",
            "VPOFA_EXEC_MAX_DEVIATION_PCT": "1.0",
            "VPOFA_EXEC_MAX_ORDERS_PER_MIN": "100",
            "VPOFA_EXEC_SYMBOLS": "BTC/USDT,ETH/USDT",
            "VPOFA_EXEC_START_EQUITY": "10000",
            "VPOFA_EXEC_FEE_PCT": "0.001",
            "VPOFA_EXEC_HOST": "127.0.0.1",
            "VPOFA_EXEC_PORT": "0",
        }
        base.update(env)
        monkeypatch.delenv("VPOFA_EXEC_APPROVE_TESTNET", raising=False)
        for k, v in base.items():
            monkeypatch.setenv(k, v)
        srv = es.create_server()
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append(srv)
        return Client(srv.server_address[1])

    yield _make
    for srv in started:
        srv.shutdown()
        srv.server_close()


def _order(**over):
    o = {"symbol": "BTC/USDT", "side": "BUY", "price": 100.0, "stop": 98.0,
         "take_profit": 106.0, "reference_price": 100.0, "source": "test"}
    o.update(over)
    return o


def test_health_and_auth(make_service):
    c = make_service()
    code, body = c.call("GET", "/health", token=None)
    assert code == 200 and body["status"] == "ok" and body["mode"] == "paper"
    code, _ = c.call("GET", "/state", token=None)
    assert code == 401
    code, body = c.call("GET", "/state")
    assert code == 200 and body["equity"] == 10000.0 and body["halted"] is False


def test_order_validation_rejects_bad_orders(make_service):
    c = make_service()

    def rejected(body, words):
        code, resp = c.call("POST", "/orders", body)
        assert code == 400 and resp["ok"] is False
        assert words in resp["reason"], resp["reason"]

    rejected(_order(stop=None), "price and stop")
    rejected(_order(side="BUY", stop=101.0), "stop below price")
    rejected(_order(side="SELL", stop=99.0), "stop above price")
    rejected(_order(side="SELL", stop=103.0, take_profit=101.0), "take_profit must be below")
    rejected(_order(symbol="DOGE/USDT"), "allow list")
    rejected(_order(side="HOLD"), "BUY or SELL")
    rejected(_order(reference_price=102.5), "deviation")
    rejected(_order(qty=100), "exceeds max risk")         # risk = 100 * 2 = $200
    rejected(_order(qty=10, price=100.0, stop=99.9), "exceeds max position")


def test_order_fills_and_respects_size_limits(make_service):
    c = make_service()
    # v4.3.1: paper fill = 100 * (1 + 5 bps) = 100.05; size from the fill price.
    fill = 100.0 * 1.0005
    risk_per_unit = fill - 98.0
    budget = min(50.0, 500.0 * risk_per_unit / fill)
    expected_qty = int((budget / risk_per_unit) * 1e6) / 1e6
    code, resp = c.call("POST", "/orders", _order())
    assert code == 200 and resp["ok"] is True
    t = resp["trade"]
    assert t["entry"] == pytest.approx(fill)
    assert t["planned_price"] == pytest.approx(100.0)
    assert t["qty"] == pytest.approx(expected_qty)
    assert t["fill_qty"] == pytest.approx(expected_qty)
    assert t["qty"] * risk_per_unit <= 50.0 and t["qty"] * fill <= 500.0
    assert t["status"] == "OPEN" and t["mode"] == "paper"

    # Max open positions (1) blocks another order.
    code, resp = c.call("POST", "/orders", _order(symbol="ETH/USDT", price=100.0, stop=98.0))
    assert code == 400 and "Max open positions" in resp["reason"]


def test_mark_closes_on_stop_and_tp(make_service):
    c = make_service()
    code, resp = c.call("POST", "/orders", _order(qty=4.9))
    assert code == 200
    tid = resp["trade"]["id"]
    entry = resp["trade"]["entry"]

    # Price stays between stop and target: nothing closes.
    code, resp = c.call("POST", "/mark", {"prices": {"BTC/USDT": 101.0}})
    assert code == 200 and resp["closed"] == [] and len(resp["open_positions"]) == 1

    # Price falls to the stop: closed at stop, loss = (98 - entry) * 4.9 - fees.
    code, resp = c.call("POST", "/mark", {"prices": {"BTC/USDT": 97.0}})
    assert code == 200 and len(resp["closed"]) == 1
    closed = resp["closed"][0]
    expected = (98.0 - entry) * 4.9 - (entry * 4.9 * 0.001 + 98.0 * 4.9 * 0.001)
    assert closed["id"] == tid and closed["exit_reason"] == "SL"
    assert closed["pnl"] == pytest.approx(expected)

    code, state = c.call("GET", "/state")
    assert state["equity"] == pytest.approx(10000.0 + expected)
    assert state["daily_realized_pnl"] == pytest.approx(expected, abs=1e-3)
    assert state["open_positions"] == []


def test_take_profit_and_manual_close(make_service):
    c = make_service()
    code, resp = c.call("POST", "/orders", _order(qty=2, side="SELL", price=100.0,
                                                   stop=103.0, take_profit=94.0))
    assert code == 200
    code, resp = c.call("POST", "/close", {"trade_id": resp["trade"]["id"], "price": 96.0})
    assert code == 200 and resp["ok"] is True
    t = resp["trade"]
    entry = t["entry"]
    expected = (entry - 96.0) * 2 - (entry * 2 * 0.001 + 96.0 * 2 * 0.001)
    assert t["exit_reason"] == "MANUAL" and t["pnl"] == pytest.approx(expected)

    code, _ = c.call("POST", "/close", {"trade_id": 999, "price": 100.0})
    assert code == 400


def test_kill_switch_and_unlock(make_service):
    c = make_service()
    code, resp = c.call("POST", "/kill", {})
    assert code == 200 and resp["halted"] is True
    code, resp = c.call("POST", "/orders", _order())
    assert code == 400 and "Kill switch" in resp["reason"]

    code, _ = c.call("POST", "/unlock", admin_token="wrong")
    assert code == 403
    code, resp = c.call("POST", "/unlock", admin_token="admin-token")
    assert code == 200 and resp["halted"] is False
    code, resp = c.call("POST", "/orders", _order())
    assert code == 200


def test_daily_loss_limit_blocks_new_orders(make_service):
    c = make_service(VPOFA_EXEC_MAX_DAILY_LOSS_USD="5")
    code, resp = c.call("POST", "/orders", _order(qty=4.9))
    assert code == 200
    code, _ = c.call("POST", "/mark", {"prices": {"BTC/USDT": 97.0}})
    # Loss is about $10.02, over the $5 daily limit.
    code, resp = c.call("POST", "/orders", _order())
    assert code == 400 and "Daily loss limit" in resp["reason"]


def test_order_rate_limit(make_service):
    c = make_service(VPOFA_EXEC_MAX_ORDERS_PER_MIN="1")
    code, resp = c.call("POST", "/orders", _order(qty=1))
    assert code == 200
    c.call("POST", "/close", {"trade_id": resp["trade"]["id"], "price": 100.0})
    code, resp = c.call("POST", "/orders", _order(qty=1))
    assert code == 400 and "rate limit" in resp["reason"]


def test_testnet_mode_needs_explicit_approval(make_service):
    c = make_service(VPOFA_EXEC_MODE="testnet")
    code, resp = c.call("POST", "/orders", _order())   # block calls ticker -> approval error
    assert code == 400 and "APPROVE_TESTNET" in resp["reason"] or "Testnet" in resp["reason"]


def test_invalid_mode_is_refused(monkeypatch):
    monkeypatch.setenv("VPOFA_EXEC_MODE", "live")
    with pytest.raises(SystemExit):
        es.Config()
