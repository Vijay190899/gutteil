"""Structured JSON logging with a run identifier on every record."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

_RUN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("gutteil_run_id", default=None)

_RESERVED = set(vars(logging.makeLogRecord({})).keys()) | {"message", "asctime"}


def new_run_id() -> str:
    """Return a short random identifier for one pipeline run."""
    return uuid.uuid4().hex[:12]


def current_run_id() -> str | None:
    """Return the run identifier bound to the current context, if any."""
    return _RUN_ID.get()


@contextmanager
def bind_run_id(run_id: str) -> Iterator[str]:
    """Attach ``run_id`` to every log record emitted inside the block."""
    token = _RUN_ID.set(run_id)
    try:
        yield run_id
    finally:
        _RUN_ID.reset(token)


class JsonFormatter(logging.Formatter):
    """Render a log record as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
            "run_id": current_run_id(),
        }
        for key, value in vars(record).items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(level: int = logging.INFO) -> None:
    """Send JSON logs for the ``gutteil`` logger tree to stderr (idempotent)."""
    logger = logging.getLogger("gutteil")
    logger.setLevel(level)
    if not any(getattr(h, "_gutteil", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        handler._gutteil = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a logger below the ``gutteil`` namespace."""
    return logging.getLogger(name if name.startswith("gutteil") else f"gutteil.{name}")
