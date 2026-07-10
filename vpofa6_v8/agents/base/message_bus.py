"""
In-process async message bus for V8 agents.

This is a deliberately small, dependency-free pub/sub implementation suitable
for a single-host deployment. It supports:

  - publish/subscribe (one-to-many via broadcast)
  - request/response (synchronous-style, blocking caller with timeout)
  - per-agent subscription callbacks
  - full message audit log (mirrored to disk by the orchestrator)

For multi-host deployments the same interface would be backed by Redis /
NATS / Kafka, but the public surface (`publish`, `subscribe`,
`request_response`) stays the same.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, Union

from vpofa6_v8.agents.base.base_agent import AgentMessage

logger = logging.getLogger(__name__)

# A subscription callback can be sync or async; we await either transparently.
MessageCallback = Union[
    Callable[[AgentMessage], None],
    Callable[[AgentMessage], Awaitable[None]],
]


class MessageBus:
    """
    Async pub/sub + request/response message bus.

    The bus owns:
      - an `asyncio.Queue` per subscriber (fan-out)
      - a global audit log (in-memory + optional JSONL append to disk)
      - a pending-requests table for `request_response`
    """

    def __init__(self, audit_log_path: Optional[Union[str, Path]] = None) -> None:
        self._subscribers: dict[str, list[MessageCallback]] = defaultdict(list)
        self._queues: dict[str, asyncio.Queue[AgentMessage]] = defaultdict(asyncio.Queue)
        self._audit: list[AgentMessage] = []
        self._audit_log_path: Optional[Path] = Path(audit_log_path) if audit_log_path else None
        self._pending_requests: dict[str, asyncio.Future[AgentMessage]] = {}
        self._lock = asyncio.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._bg_tasks: list[asyncio.Task] = []

        if self._audit_log_path:
            self._audit_log_path.parent.mkdir(parents=True, exist_ok=True)

    # ── lifecycle ──────────────────────────────────────────────────────────
    async def start(self) -> None:
        """Bind to the current event loop (must be called inside async ctx)."""
        self._loop = asyncio.get_running_loop()
        logger.info("MessageBus started on loop %r", self._loop)

    async def stop(self) -> None:
        """Cancel all background dispatcher tasks."""
        for t in self._bg_tasks:
            t.cancel()
        for t in self._bg_tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._bg_tasks.clear()
        logger.info("MessageBus stopped")

    # ── pub/sub ────────────────────────────────────────────────────────────
    def subscribe(self, agent_name: str, callback: MessageCallback) -> None:
        """Register a callback for messages addressed to `agent_name`."""
        self._subscribers[agent_name].append(callback)
        logger.debug("subscribed %s (%d callbacks)", agent_name,
                     len(self._subscribers[agent_name]))

    def unsubscribe(self, agent_name: str, callback: MessageCallback) -> None:
        if callback in self._subscribers[agent_name]:
            self._subscribers[agent_name].remove(callback)

    async def publish(self, message: AgentMessage) -> None:
        """
        Publish a message. If `recipient == "*"`, deliver to every subscriber.

        Always appends to the audit log (in-memory + disk if configured).
        """
        self._audit.append(message)
        self._persist_audit(message)

        recipients = (
            list(self._subscribers.keys())
            if message.recipient == "*"
            else [message.recipient]
        )
        # If this is a response to a pending request, resolve the future.
        if message.correlation_id in self._pending_requests:
            fut = self._pending_requests.pop(message.correlation_id)
            if not fut.done():
                fut.set_result(message)
            return

        for r in recipients:
            for cb in self._subscribers.get(r, []):
                await self._invoke(cb, message)
            # also enqueue on per-agent queue so poll-style consumers work
            try:
                self._queues[r].put_nowait(message)
            except asyncio.QueueFull:  # pragma: no cover — unbounded by default
                logger.warning("queue full for %s, dropping message", r)

    def publish_sync(self, message: AgentMessage) -> None:
        """
        Synchronous publish — schedules the async publish on the running loop
        (or runs a transient loop if none is active).
        """
        try:
            loop = asyncio.get_running_loop()
            asyncio.ensure_future(self.publish(message), loop=loop)
        except RuntimeError:
            # No running loop — run to completion in a transient loop.
            asyncio.run(self.publish(message))

    def broadcast(self, sender: str, content: dict[str, Any],
                  message_type: str = "broadcast",
                  correlation_id: Optional[str] = None) -> None:
        """Convenience broadcast helper."""
        msg = AgentMessage(
            sender=sender, recipient="*", message_type=message_type,
            content=content, correlation_id=correlation_id or uuid.uuid4().hex,
        )
        self.publish_sync(msg)

    # ── request/response ───────────────────────────────────────────────────
    def request_response(self, message: AgentMessage, timeout: float = 30.0) -> AgentMessage:
        """
        Synchronous request/reply pattern.

        Publishes `message`, blocks up to `timeout` seconds for a reply
        bearing the same `correlation_id`, and returns it. Raises
        `TimeoutError` if no reply arrives in time.

        Safe to call from sync code; spins a transient event loop when
        there's no running loop.
        """
        try:
            asyncio.get_running_loop()
            # We're inside async code — caller should prefer `request_response_async`.
            return asyncio.get_event_loop().run_until_complete(
                self._request_response_async(message, timeout)
            )
        except RuntimeError:
            return asyncio.run(self._request_response_async(message, timeout))

    async def request_response_async(self, message: AgentMessage,
                                     timeout: float = 30.0) -> AgentMessage:
        return await self._request_response_async(message, timeout)

    async def _request_response_async(self, message: AgentMessage,
                                      timeout: float) -> AgentMessage:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[AgentMessage] = loop.create_future()
        self._pending_requests[message.correlation_id] = fut
        await self.publish(message)
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError as exc:
            self._pending_requests.pop(message.correlation_id, None)
            raise TimeoutError(
                f"no reply within {timeout}s for {message.message_type} "
                f"(cid={message.correlation_id})"
            ) from exc

    # ── audit ──────────────────────────────────────────────────────────────
    def get_audit_log(self) -> list[AgentMessage]:
        """Return a copy of the in-memory audit log."""
        return list(self._audit)

    def export_audit_jsonl(self, path: Union[str, Path]) -> int:
        """Dump the audit log as JSONL. Returns number of records written."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for m in self._audit:
                f.write(json.dumps(m.to_audit_dict()) + "\n")
        return len(self._audit)

    def _persist_audit(self, message: AgentMessage) -> None:
        if not self._audit_log_path:
            return
        try:
            with self._audit_log_path.open("a") as f:
                f.write(json.dumps(message.to_audit_dict()) + "\n")
        except OSError as exc:  # pragma: no cover — defensive
            logger.warning("failed to persist audit message: %s", exc)

    # ── internals ──────────────────────────────────────────────────────────
    async def _invoke(self, cb: MessageCallback, message: AgentMessage) -> None:
        try:
            result = cb(message)
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            logger.exception("subscriber callback raised", exc_info=True)


__all__ = ["MessageBus", "MessageCallback"]
