"""Structured logging and JSONL run metric output."""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


class JSONLMetricWriter:
    """Append structured metric records to a JSON Lines file."""

    def __init__(
        self,
        path: str | Path,
        *,
        run_id: str | None = None,
        encoding: str = "utf-8",
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.encoding = encoding
        self._lock = threading.Lock()

    def write(self, record: Mapping[str, Any]) -> None:
        """Write one JSON object as a line."""

        payload = dict(record)
        if self.run_id is not None:
            payload.setdefault("run_id", self.run_id)
        payload.setdefault(
            "timestamp",
            datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            with self.path.open("a", encoding=self.encoding) as handle:
                handle.write(
                    json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n"
                )

    def log(self, record: Mapping[str, Any] | None = None, **metrics: Any) -> None:
        payload = dict(record or {})
        payload.update(metrics)
        self.write(payload)

    def log_metric(self, step: int | None = None, **metrics: Any) -> None:
        payload = dict(metrics)
        if step is not None:
            payload["step"] = step
        self.write(payload)

    def close(self) -> None:
        return None

    def __enter__(self) -> "JSONLMetricWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        self.close()
        return False


MetricWriter = JSONLMetricWriter


class JsonFormatter(logging.Formatter):
    """Formatter that emits structured JSON log records."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key, value in record.__dict__.items():
            if key not in {
                "name",
                "msg",
                "args",
                "levelname",
                "levelno",
                "pathname",
                "filename",
                "module",
                "exc_info",
                "exc_text",
                "stack_info",
                "lineno",
                "funcName",
                "created",
                "msecs",
                "relativeCreated",
                "thread",
                "threadName",
                "threadTime",
                "processName",
                "process",
                "taskName",
            }:
                payload[key] = value
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def configure_logging(
    level: int | str = logging.INFO,
    *,
    json_format: bool = True,
) -> None:
    """Configure the root logger with human-readable or JSON output."""

    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler()
    handler.setLevel(level)
    if json_format:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
    root.addHandler(handler)


setup_logging = configure_logging


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


__all__ = [
    "JSONLMetricWriter",
    "MetricWriter",
    "JsonFormatter",
    "configure_logging",
    "setup_logging",
    "get_logger",
]