"""Logging for the service, the worker and the commands: one JSON object per line when
``logging.json`` is set (a bank's log pipeline reads them), plain lines otherwise.

A record's ``extra`` fields become keys of its JSON object. Nothing here logs a request
body, a token or a database password: the messages are the service's own.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

from prism import config

# The attributes every LogRecord has; anything else on a record came from ``extra``.
_STANDARD = set(vars(logging.LogRecord("x", logging.INFO, "x", 0, "x", None, None))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """A record as one JSON object: time (UTC), level, logger, message, any extra fields,
    and the exception's text when there is one. json.dumps escapes newlines, so a message
    spanning lines is still one line."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD and not key.startswith("_"):
                entry[key] = value if isinstance(value, (str, int, float, bool)) or value is None else str(value)
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


PLAIN = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def _formatter() -> logging.Formatter:
    return JsonFormatter() if config.get("logging.json", False) else logging.Formatter(PLAIN)


HANDLER_TAG = "_prism_handler"


class _CurrentStdout(logging.StreamHandler):
    """Writes to whatever sys.stdout is when a record arrives, not when the handler was made."""

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    @property
    def stream(self):  # type: ignore[override]
        return sys.stdout

    @stream.setter
    def stream(self, value) -> None:
        pass


def setup() -> None:
    """Send records to standard output, in JSON when logging.json is set. Only Prism's own
    handler is replaced, so a caller's handlers (a test's capture, an embedding
    application's) are left as they are, and calling this twice installs one handler."""
    root = logging.getLogger()
    for existing in [h for h in root.handlers if getattr(h, HANDLER_TAG, False)]:
        root.removeHandler(existing)
    handler = _CurrentStdout()
    setattr(handler, HANDLER_TAG, True)
    handler.setFormatter(_formatter())
    root.addHandler(handler)
    root.setLevel(str(config.get("logging.level", "INFO")).upper())


def uvicorn_log_config() -> dict:
    """uvicorn's own log configuration in the same format as Prism's records."""
    kind = {"()": "prism.logs.JsonFormatter"} if config.get("logging.json", False) else {"format": PLAIN}
    level = str(config.get("logging.level", "INFO")).upper()
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"default": dict(kind), "access": dict(kind)},
        "handlers": {
            "default": {"class": "logging.StreamHandler", "formatter": "default", "stream": "ext://sys.stdout"},
            "access": {"class": "logging.StreamHandler", "formatter": "access", "stream": "ext://sys.stdout"},
        },
        "loggers": {
            "uvicorn": {"handlers": ["default"], "level": level, "propagate": False},
            "uvicorn.error": {"level": level},
            "uvicorn.access": {"handlers": ["access"], "level": level, "propagate": False},
        },
    }
