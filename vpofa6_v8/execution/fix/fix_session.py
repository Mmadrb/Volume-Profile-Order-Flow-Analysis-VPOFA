"""
VPOFA6 V8 — FIX 4.4 session lifecycle manager.

Owns:
  * TCP socket connection (or, in test/paper mode, an in-memory loopback
    useful for unit tests).
  * Sequence-number bookkeeping with on-disk persistence.
  * Heartbeat watchdog (sends TestRequest when no message received within
    2× heartbeat_interval; closes session on second miss).
  * Resend on gap detection (ResendRequest (2)).
  * Audit logging of every inbound + outbound message.

This module does NOT know about order semantics; it only handles the
transport layer. The :class:`FIXAdapter` builds and parses business
messages.
"""
from __future__ import annotations

import logging
import socket
import struct
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


# FIX tag constants (subset; same as in fix_adapter.py)
TAG_BEGIN_STRING = 8
TAG_BODY_LENGTH = 9
TAG_MSG_TYPE = 35
TAG_SENDER_COMP_ID = 49
TAG_TARGET_COMP_ID = 56
TAG_MSG_SEQ_NUM = 34
TAG_SENDER_SUB_ID = 50
TAG_TARGET_SUB_ID = 57
TAG_POSS_DUP_FLAG = 43
TAG_SENDING_TIME = 52
TAG_ENCRYPT_METHOD = 98
TAG_HEART_BT_INT = 108
TAG_USERNAME = 553
TAG_PASSWORD = 554
TAG_NEW_SEQ_NO = 36
TAG_TEXT = 58
TAG_TEST_REQ_ID = 112
TAG_BEGIN_SEQ_NO = 7
TAG_END_SEQ_NO = 16
TAG_GAP_FILL_FLAG = 123

MSG_LOGON = "A"
MSG_LOGOUT = "5"
MSG_HEARTBEAT = "0"
MSG_TEST_REQUEST = "1"
MSG_RESEND_REQUEST = "2"
MSG_REJECT = "3"
MSG_SEQUENCE_RESET = "4"


class FIXSessionError(Exception):
    """Raised on unrecoverable FIX session errors."""


class FIXSession:
    """
    Minimal but compliant FIX 4.4 session.

    Usage::

        sess = FIXSession(sender_comp_id="VPOFA6", target_comp_id="VENUE",
                          host="127.0.0.1", port=9440)
        if sess.logon():
            msg = sess.build_message("D")
            msg.append_pair(11, "ORDER-1")
            sess.send(msg)
            ...
            sess.logout()

    In paper/test mode (``paper=True``), the session uses an in-memory
    loopback so tests can exercise message flow without a FIX counter-party.
    """

    SOH = b"\x01"

    def __init__(
        self,
        *,
        sender_comp_id: str,
        target_comp_id: str,
        host: str = "127.0.0.1",
        port: int = 9440,
        heartbeat_interval: int = 30,
        reset_seq_nums: bool = True,
        begin_string: str = "FIX.4.4",
        paper: bool = True,
        seq_persistence_path: Optional[str] = None,
    ) -> None:
        self.sender_comp_id = sender_comp_id
        self.target_comp_id = target_comp_id
        self.host = host
        self.port = port
        self.heartbeat_interval = heartbeat_interval
        self.reset_seq_nums = reset_seq_nums
        self.begin_string = begin_string
        self.paper = paper
        self.seq_path: Optional[Path] = (
            Path(seq_persistence_path) if seq_persistence_path else None
        )

        # Sequence numbers
        self._out_seq: int = 1
        self._in_seq: int = 1
        self._load_seqnums()

        # Socket
        self._sock: Optional[socket.socket] = None
        self._recv_buf: bytearray = bytearray()

        # Heartbeat watchdog state
        self._last_recv_ts: float = 0.0
        self._last_send_ts: float = 0.0
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.is_logged_on: bool = False

        # Inbound handlers indexed by MsgType(35)
        self._handlers: dict[str, Callable[[Any], None]] = {}
        self._register_default_handlers()

        # Audit log path
        self._audit_log: list[dict[str, Any]] = []

        # simplefix parser (lazy)
        self._parser: Any = None
        self._msg_cls: Any = None

    # ── sequence-number persistence ──────────────────────────────────────
    def _load_seqnums(self) -> None:
        if self.seq_path is None or not self.seq_path.exists():
            return
        try:
            data = self.seq_path.read_text(encoding="utf-8").strip().split(",")
            self._out_seq = int(data[0])
            self._in_seq = int(data[1])
        except Exception as exc:
            logger.warning("Failed to load FIX seqnums: %s", exc)

    def _save_seqnums(self) -> None:
        if self.seq_path is None:
            return
        try:
            self.seq_path.parent.mkdir(parents=True, exist_ok=True)
            self.seq_path.write_text(f"{self._out_seq},{self._in_seq}", encoding="utf-8")
        except Exception as exc:
            logger.warning("Failed to persist FIX seqnums: %s", exc)

    # ── default handlers ─────────────────────────────────────────────────
    def _register_default_handlers(self) -> None:
        self._handlers[MSG_HEARTBEAT] = self._on_heartbeat
        self._handlers[MSG_TEST_REQUEST] = self._on_test_request
        self._handlers[MSG_RESEND_REQUEST] = self._on_resend_request
        self._handlers[MSG_SEQUENCE_RESET] = self._on_sequence_reset
        self._handlers[MSG_LOGOUT] = self._on_logout

    def register_handler(self, msg_type: str, handler: Callable[[Any], None]) -> None:
        self._handlers[msg_type] = handler

    # ── simplefix lazy loader ────────────────────────────────────────────
    def _ensure_simplefix(self) -> None:
        """
        Resolve a message-builder + parser.

        In **paper mode** (or when no live FIX counter-party is needed)
        the session works without ``simplefix`` by falling back to a
        minimal pure-Python ``_StubFixMessage``. This keeps the unit tests
        and the V8 module import surface clean.

        In **live mode** ``simplefix`` is required.
        """
        if self._parser is not None:
            return
        try:
            import simplefix  # type: ignore
            self._parser = simplefix.FixParser()
            self._msg_cls = simplefix.FixMessage
        except ImportError:
            if not self.paper:
                raise ImportError(
                    "FIXSession requires 'simplefix' for live FIX sessions. "
                    "Install: pip install simplefix"
                )
            # Paper-mode stub — sufficient for round-trip loopback tests.
            self._parser = _StubFixParser()
            self._msg_cls = _StubFixMessage

    # ── message construction ─────────────────────────────────────────────
    def build_message(self, msg_type: str) -> Any:
        """Return a fresh FixMessage pre-populated with the standard header."""
        self._ensure_simplefix()
        msg = self._msg_cls()
        msg.append_pair(TAG_BEGIN_STRING, self.begin_string)
        msg.append_pair(TAG_SENDER_COMP_ID, self.sender_comp_id)
        msg.append_pair(TAG_TARGET_COMP_ID, self.target_comp_id)
        msg.append_pair(TAG_MSG_SEQ_NUM, str(self._out_seq))
        msg.append_pair(
            TAG_SENDING_TIME,
            datetime.now(timezone.utc).strftime("%Y%m%d-%H:%M:%S.%f")[:-3],
        )
        msg.append_pair(TAG_MSG_TYPE, msg_type)
        return msg

    # ── connect / logon ──────────────────────────────────────────────────
    def logon(self, username: Optional[str] = None, password: Optional[str] = None) -> bool:
        self._ensure_simplefix()
        if self.reset_seq_nums:
            self._out_seq = 1
            self._in_seq = 1
            self._save_seqnums()

        if not self.paper:
            try:
                self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self._sock.settimeout(10.0)
                self._sock.connect((self.host, self.port))
            except Exception as exc:
                logger.error("FIX TCP connect failed: %s", exc)
                return False
        # In paper mode there's no real socket; messages are looped back
        # via self._loopback_send.

        msg = self.build_message(MSG_LOGON)
        msg.append_pair(TAG_ENCRYPT_METHOD, "0")
        msg.append_pair(TAG_HEART_BT_INT, str(self.heartbeat_interval))
        if username:
            msg.append_pair(TAG_USERNAME, username)
        if password:
            msg.append_pair(TAG_PASSWORD, password)
        self.send(msg)

        # Start heartbeat watchdog
        self._stop_event.clear()
        self._last_recv_ts = time.monotonic()
        self._last_send_ts = time.monotonic()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, daemon=True, name="fix-heartbeat"
        )
        self._heartbeat_thread.start()

        # In paper mode consider logon succeeded immediately
        if self.paper:
            self.is_logged_on = True
            self._audit("logon", paper=True)
            return True

        # Otherwise wait briefly for a Logon reply
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not self.is_logged_on:
            self._recv_once(timeout=1.0)
        self._audit("logon", paper=False, ok=self.is_logged_on)
        return self.is_logged_on

    def logout(self) -> None:
        if not self.is_logged_on:
            return
        msg = self.build_message(MSG_LOGOUT)
        self.send(msg)
        self._stop_event.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=2.0)
            self._heartbeat_thread = None
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
                self._sock.close()
            except Exception as exc:  # pragma: no cover
                logger.warning("FIX socket close failed: %s", exc)
            self._sock = None
        self.is_logged_on = False
        self._audit("logout")

    # ── send / receive ───────────────────────────────────────────────────
    def send(self, msg: Any) -> None:
        """Serialise ``msg``, increment the outgoing seqnum, and write to wire."""
        raw = msg.encode()
        if self.paper:
            self._loopback_send(raw)
        else:
            if self._sock is None:
                raise FIXSessionError("FIX session not connected")
            self._sock.sendall(raw)
        self._out_seq += 1
        self._last_send_ts = time.monotonic()
        self._audit("send", msg_type=str(msg.get(TAG_MSG_TYPE)), seq=self._out_seq - 1)

    def _loopback_send(self, raw: bytes) -> None:
        """
        Paper-mode loopback: append the raw bytes to our recv buffer so
        that the message is processed on the next ``_recv_once`` call.
        Heartbeats and test requests are simply discarded.
        """
        try:
            self._ensure_simplefix()
            parser = self._parser.__class__()
            parser.append_buffer(bytes(raw))
            try:
                parsed = parser.get_message()
            except Exception:
                return
            if parsed is None:
                return
            mt = str(parsed.get(TAG_MSG_TYPE, b"")).strip("\x00")
            # Auto-respond to logon with logon, ignore heartbeats
            if mt == MSG_LOGON:
                self.is_logged_on = True
                self._in_seq += 1
            elif mt == MSG_LOGOUT:
                self.is_logged_on = False
                self._in_seq += 1
            elif mt in (MSG_HEARTBEAT, MSG_TEST_REQUEST):
                self._in_seq += 1
        except Exception as exc:
            logger.debug("loopback parse failed: %s", exc)

    def _recv_once(self, timeout: float = 1.0) -> None:
        if self._sock is None:
            time.sleep(timeout)
            return
        self._sock.settimeout(timeout)
        try:
            chunk = self._sock.recv(4096)
            if not chunk:
                self.is_logged_on = False
                return
            self._recv_buf.extend(chunk)
            self._drain_buffer()
            self._last_recv_ts = time.monotonic()
        except socket.timeout:
            return
        except Exception as exc:
            logger.error("FIX recv failed: %s", exc)
            self.is_logged_on = False

    def _drain_buffer(self) -> None:
        self._ensure_simplefix()
        while True:
            parser = self._parser.__class__()
            parser.append_buffer(bytes(self._recv_buf))
            try:
                msg = parser.get_message()
            except Exception:
                break
            if msg is None:
                break
            # Remove consumed bytes from buffer
            consumed = parser.parsed_len() if hasattr(parser, "parsed_len") else len(self._recv_buf)
            del self._recv_buf[:consumed]
            self._dispatch(msg)

    def _dispatch(self, msg: Any) -> None:
        """Validate seqnum, dispatch to registered handler, advance in-seq."""
        seq_raw = msg.get(TAG_MSG_SEQ_NUM)
        try:
            seq = int(seq_raw)
        except (TypeError, ValueError):
            seq = self._in_seq
        if seq > self._in_seq:
            logger.warning("FIX gap detected: expected %d got %d — requesting resend",
                           self._in_seq, seq)
            self._send_resend_request(self._in_seq, seq - 1)
            return
        if seq < self._in_seq and not msg.get(TAG_POSS_DUP_FLAG):
            # Ignore old duplicates
            return
        self._in_seq += 1
        self._save_seqnums()
        mt = str(msg.get(TAG_MSG_TYPE, b"")).strip("\x00")
        handler = self._handlers.get(mt)
        self._audit("recv", msg_type=mt, seq=seq)
        if handler:
            try:
                handler(msg)
            except Exception as exc:
                logger.error("FIX handler %s failed: %s", mt, exc)

    # ── session messages ─────────────────────────────────────────────────
    def _send_heartbeat(self) -> None:
        msg = self.build_message(MSG_HEARTBEAT)
        self.send(msg)

    def _send_test_request(self, test_req_id: str) -> None:
        msg = self.build_message(MSG_TEST_REQUEST)
        msg.append_pair(TAG_TEST_REQ_ID, test_req_id)
        self.send(msg)

    def _send_resend_request(self, begin_seq: int, end_seq: int) -> None:
        msg = self.build_message(MSG_RESEND_REQUEST)
        msg.append_pair(TAG_BEGIN_SEQ_NO, str(begin_seq))
        msg.append_pair(TAG_END_SEQ_NO, str(end_seq))
        self.send(msg)

    def _send_sequence_reset(self, new_seq_no: int, gap_fill: bool = False) -> None:
        msg = self.build_message(MSG_SEQUENCE_RESET)
        msg.append_pair(TAG_NEW_SEQ_NO, str(new_seq_no))
        if gap_fill:
            msg.append_pair(TAG_GAP_FILL_FLAG, "Y")
        self.send(msg)

    # ── default inbound handlers ─────────────────────────────────────────
    def _on_heartbeat(self, msg: Any) -> None:
        pass

    def _on_test_request(self, msg: Any) -> None:
        test_id = msg.get(TAG_TEST_REQ_ID, b"")
        hb = self.build_message(MSG_HEARTBEAT)
        hb.append_pair(TAG_TEST_REQ_ID, str(test_id))
        self.send(hb)

    def _on_resend_request(self, msg: Any) -> None:
        # We don't keep a replay queue in this minimal implementation;
        # send a SequenceReset-GapFill to advance the counter-party's view.
        begin = int(msg.get(TAG_BEGIN_SEQ_NO, self._in_seq))
        end = int(msg.get(TAG_END_SEQ_NO, self._in_seq))
        new_seq = end + 1 if end != 0 else self._in_seq
        self._send_sequence_reset(new_seq_no=new_seq, gap_fill=True)

    def _on_sequence_reset(self, msg: Any) -> None:
        new_seq = int(msg.get(TAG_NEW_SEQ_NO, self._in_seq))
        if new_seq > self._in_seq:
            self._in_seq = new_seq
            self._save_seqnums()

    def _on_logout(self, msg: Any) -> None:
        self.is_logged_on = False
        logger.info("FIX counter-party requested logout")

    # ── heartbeat watchdog ───────────────────────────────────────────────
    def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(min(self.heartbeat_interval, 1.0))
            if self._stop_event.is_set():
                break
            now = time.monotonic()
            if now - self._last_send_ts >= self.heartbeat_interval:
                self._send_heartbeat()
            if now - self._last_recv_ts >= 2 * self.heartbeat_interval:
                # Missed 2 hb cycles — poke with TestRequest
                self._send_test_request(f"T-{int(now)}")
            if now - self._last_recv_ts >= 4 * self.heartbeat_interval:
                logger.error("FIX session unresponsive — forcing logout")
                self.is_logged_on = False
                self._stop_event.set()
                break

    # ── audit ────────────────────────────────────────────────────────────
    def _audit(self, action: str, **fields: Any) -> None:
        record = {"ts": _utcnow_iso(), "action": action, **fields}
        self._audit_log.append(record)
        logger.info("FIX-AUDIT %s", record)

    def audit_log(self) -> list[dict[str, Any]]:
        return list(self._audit_log)


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


# ─────────────────────────────────────────────────────────────────────────────
# PAPER-MODE STUB — minimal FixMessage / FixParser used when ``simplefix``
# is not installed. The stub is ONLY sufficient for in-memory loopback
# testing; live FIX sessions require the real ``simplefix`` package.
# ─────────────────────────────────────────────────────────────────────────────

class _StubFixMessage:
    """Minimal stand-in for ``simplefix.FixMessage``.

    Implements the small subset of the API that :class:`FIXSession` uses:
      * ``append_pair(tag, value)``
      * ``get(tag, default=None)``
      * ``encode() -> bytes``
    """

    SOH = b"\x01"

    def __init__(self) -> None:
        self._pairs: list[tuple[int, bytes]] = []

    def append_pair(self, tag: int, value: Any) -> None:
        if isinstance(value, str):
            value_b = value.encode("ascii")
        elif isinstance(value, (bytes, bytearray)):
            value_b = bytes(value)
        else:
            value_b = str(value).encode("ascii")
        self._pairs.append((int(tag), value_b))

    def get(self, tag: int, default: Any = None) -> Any:
        for t, v in self._pairs:
            if t == int(tag):
                return v
        return default

    def encode(self) -> bytes:
        # Build a BeginString + BodyLength + MsgType + body + CheckSum
        # First, find BeginString, MsgType, body
        begin = b"FIX.4.4"
        msg_type = b""
        body_pairs: list[tuple[int, bytes]] = []
        for t, v in self._pairs:
            if t == TAG_BEGIN_STRING:
                begin = v
            elif t == TAG_MSG_TYPE:
                msg_type = v
            else:
                body_pairs.append((t, v))
        body = self.SOH.join(f"{t}={v.decode('ascii', errors='replace')}".encode("ascii")
                             for t, v in body_pairs) + self.SOH
        header = (
            f"{TAG_BEGIN_STRING}=".encode() + begin + self.SOH +
            f"{TAG_BODY_LENGTH}=".encode() + str(len(body) + len(f"{TAG_MSG_TYPE}=") + len(msg_type) + 1).encode() + self.SOH +
            f"{TAG_MSG_TYPE}=".encode() + msg_type + self.SOH
        )
        msg = header + body
        checksum = sum(msg) % 256
        msg += f"{10}={checksum:03d}".encode() + self.SOH
        return msg

    def __repr__(self) -> str:
        return f"<StubFixMessage {self._pairs}>"


class _StubFixParser:
    """Minimal stand-in for ``simplefix.FixParser``.

    Only supports parsing the messages produced by :class:`_StubFixMessage`
    so the paper-mode loopback works. Not a real FIX parser.
    """

    SOH = b"\x01"

    def __init__(self) -> None:
        self._buf: bytearray = bytearray()
        self._parsed_len: int = 0

    def append_buffer(self, data: bytes) -> None:
        self._buf.extend(data)

    def get_message(self) -> Any:
        # Find the trailing CheckSum (10=xxx\x01)
        raw = bytes(self._buf)
        last_soh = raw.rfind(self.SOH + b"10=")
        if last_soh < 0:
            return None
        end = raw.find(self.SOH, last_soh + 4)
        if end < 0:
            return None
        end += 1  # include the trailing SOH
        msg_bytes = raw[:end]
        # Parse pairs
        pairs: list[tuple[int, bytes]] = []
        for field in msg_bytes.split(self.SOH):
            if not field:
                continue
            try:
                tag, _, value = field.partition(b"=")
                pairs.append((int(tag), value))
            except ValueError:
                continue
        self._parsed_len = end
        del self._buf[:end]
        msg = _StubFixMessage()
        msg._pairs = pairs
        return msg

    def parsed_len(self) -> int:
        return self._parsed_len


__all__ = ["FIXSession", "FIXSessionError"]
