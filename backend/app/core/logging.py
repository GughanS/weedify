import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from backend.app.core.config import settings


class JSONFormatter(logging.Formatter):
    """
    Structured JSON log formatter.
    Ensures every line carries rover_id, timestamp, component, and severity.
    """

    def format(self, record: logging.LogRecord) -> str:
        log_record: dict[str, Any] = {
            "rover_id": getattr(record, "rover_id", settings.ROVER_ID),
            "timestamp": datetime.now(UTC).isoformat(),
            "component": getattr(record, "component", record.name),
            "severity": record.levelname,
            "message": record.getMessage(),
        }

        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)

        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            log_record.update(record.extra_data)

        return json.dumps(log_record)


def setup_logging(default_level: int = logging.INFO) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())

    root_logger = logging.getLogger()
    root_logger.setLevel(default_level)
    # Clear existing handlers to avoid duplicate output
    root_logger.handlers = [handler]

    # Suppress verbose loggers
    logging.getLogger("uvicorn.access").handlers = [handler]
