"""
Base agent ABC + shared message/state primitives.

Design:
  - `BaseAgent` is the contract every specialized agent implements.
  - Agents communicate ONLY via `AgentMessage` over the `MessageBus`.
  - Every message carries a `correlation_id` so the orchestrator can stitch
    a full causal chain across N agents (audit trail).
  - Inboxes/outboxes are bounded `asyncio.Queue`s; an agent never blocks
    on another agent directly.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

logger = logging.getLogger(__name__)


class AgentState(str, Enum):
    """Lifecycle state of an agent."""

    IDLE = "idle"
    PROCESSING = "processing"
    WAITING = "waiting"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass
class AgentMessage:
    """
    Immutable message envelope passed between agents.

    The `correlation_id` is propagated end-to-end so the audit log can
    reconstruct the full decision chain (e.g. raw_market_data → features →
    strategy → trade).
    """

    sender: str
    recipient: str  # "*" = broadcast
    message_type: str  # e.g. "feature_proposal", "trade_decision"
    content: dict[str, Any]
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    correlation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    priority: int = 0  # higher = more urgent

    def to_audit_dict(self) -> dict[str, Any]:
        """Serialize for the audit log (UTC ISO timestamps)."""
        return {
            "sender": self.sender,
            "recipient": self.recipient,
            "message_type": self.message_type,
            "content_keys": list(self.content.keys()),
            "timestamp": self.timestamp.isoformat(),
            "correlation_id": self.correlation_id,
            "priority": self.priority,
        }


class BaseAgent(ABC):
    """
    Abstract base class for all V8 agents.

    Concrete agents override `process()` and may override `reset()`.
    Lifecycle:
        IDLE --[receive_message]--> PROCESSING --[process]--> IDLE | WAITING | ERROR
    """

    def __init__(self, name: str, config: Any = None) -> None:
        self.name: str = name
        self.config: Any = config
        self.state: AgentState = AgentState.IDLE
        self.inbox: asyncio.Queue[AgentMessage] = asyncio.Queue()
        self.outbox: asyncio.Queue[AgentMessage] = asyncio.Queue()
        self.audit_log: list[AgentMessage] = []
        self._logger = logging.getLogger(f"agent.{name}")
        self._message_bus: Optional[Any] = None  # set by orchestrator at registration

    # ── messaging ──────────────────────────────────────────────────────────
    def receive_message(self, message: AgentMessage) -> None:
        """Enqueue an inbound message."""
        self.audit_log.append(message)
        self.inbox.put_nowait(message)
        self._logger.debug(
            "received message",
            extra={"msg_type": message.message_type, "cid": message.correlation_id},
        )

    def send_message(self, target: str, content: dict[str, Any], message_type: str = "default",
                     correlation_id: Optional[str] = None, priority: int = 0) -> None:
        """
        Enqueue an outbound message and route it through the bus.

        Safe to call from sync context; the bus itself is async.
        """
        msg = AgentMessage(
            sender=self.name,
            recipient=target,
            message_type=message_type,
            content=content,
            correlation_id=correlation_id or uuid.uuid4().hex,
            priority=priority,
        )
        self.audit_log.append(msg)
        self.outbox.put_nowait(msg)
        if self._message_bus is not None:
            try:
                self._message_bus.publish(msg)
            except Exception as exc:  # pragma: no cover — defensive
                self._logger.error("failed to publish message: %s", exc)
        self._logger.debug(
            "sent message",
            extra={"target": target, "msg_type": message_type, "cid": msg.correlation_id},
        )

    # ── core lifecycle ─────────────────────────────────────────────────────
    @abstractmethod
    def process(self) -> Optional[AgentMessage]:
        """
        Consume one inbound message (if any) and produce an optional reply.

        Returning None signals "no work done / waiting for more input".
        Implementations MUST be idempotent w.r.t. message ordering within
        the same correlation_id.
        """
        raise NotImplementedError

    def get_state(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of agent state."""
        return {
            "name": self.name,
            "state": self.state.value,
            "inbox_depth": self.inbox.qsize(),
            "outbox_depth": self.outbox.qsize(),
            "audit_log_len": len(self.audit_log),
        }

    def reset(self) -> None:
        """Reset internal state (called between episodes / after errors)."""
        self.state = AgentState.IDLE
        self.inbox = asyncio.Queue()
        self.outbox = asyncio.Queue()
        self.audit_log.clear()
        self._logger.info("agent reset")

    def set_error(self, exc: BaseException) -> None:
        """Mark the agent as errored and log the exception."""
        self.state = AgentState.ERROR
        self._logger.exception("agent entered error state", exc_info=exc)

    def stop(self) -> None:
        """Signal the agent to stop accepting new work."""
        self.state = AgentState.STOPPED

    def __repr__(self) -> str:  # pragma: no cover — debug only
        return f"<{self.__class__.__name__} name={self.name!r} state={self.state.value}>"
