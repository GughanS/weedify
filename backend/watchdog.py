"""
Process Watchdog for Edge Weed Backend & Inference Service.

Supervises the FastAPI/uvicorn service.  If the backend process terminates
unexpectedly (non-zero exit code or crash), the watchdog logs a structured
JSON fault record (carrying ``rover_id``, ``timestamp``, ``component``,
``severity``, ``exit_code``, ``cause``) and restarts it with bounded backoff.

On clean shutdown (SIGINT / SIGTERM), forwards termination to the child and exits.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any


def emit_watchdog_log(
    severity: str,
    message: str,
    rover_id: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Emit a structured JSON log line carrying all required AGENTS.md fields."""
    record: dict[str, Any] = {
        "rover_id": rover_id or os.getenv("ROVER_ID", "rover-01"),
        "timestamp": datetime.now(UTC).isoformat(),
        "component": "watchdog",
        "severity": severity,
        "message": message,
        **extra,
    }
    print(json.dumps(record), flush=True)
    return record


class BackendWatchdog:
    """Supervises and auto-restarts a crashed backend/inference child process."""

    def __init__(
        self,
        command: Sequence[str] | None = None,
        backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 15.0,
        max_restarts: int | None = None,
    ) -> None:
        self.command = list(
            command
            or [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.app.main:app",
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
            ]
        )
        self.backoff_seconds = backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self.max_restarts = max_restarts
        self.restart_count = 0
        self.crash_history: list[dict[str, Any]] = []
        self._stop_requested = False
        self._active_proc: subprocess.Popen[bytes] | None = None

    def request_stop(self) -> None:
        """Signal the watchdog to terminate the supervised process and exit."""
        self._stop_requested = True
        if self._active_proc is not None and self._active_proc.poll() is None:
            emit_watchdog_log("INFO", "Forwarding shutdown signal to backend child process.")
            self._active_proc.terminate()

    def run(self) -> int:
        """Run supervision loop until clean stop or max_restarts exhausted."""
        current_backoff = self.backoff_seconds

        while not self._stop_requested:
            emit_watchdog_log(
                "INFO",
                "Launching supervised backend process.",
                command=" ".join(self.command),
                restart_count=self.restart_count,
            )
            self._active_proc = subprocess.Popen(self.command)
            exit_code = self._active_proc.wait()

            if self._stop_requested:
                emit_watchdog_log(
                    "INFO", "Backend stopped cleanly on operator shutdown.", exit_code=exit_code
                )
                return 0

            if exit_code == 0:
                emit_watchdog_log("INFO", "Backend exited normally (code 0).", exit_code=0)
                return 0

            # Unexpected crash / non-zero exit
            cause = f"unexpected_exit_code_{exit_code}"
            crash_entry = emit_watchdog_log(
                "ERROR",
                "Backend process crashed; initiating safe restart.",
                exit_code=exit_code,
                cause=cause,
                restart_count=self.restart_count + 1,
                safe_state_action="hal_drive_stopped_by_default_on_restart",
            )
            self.crash_history.append(crash_entry)
            self.restart_count += 1

            if self.max_restarts is not None and self.restart_count > self.max_restarts:
                emit_watchdog_log(
                    "CRITICAL",
                    "Maximum watchdog restarts exceeded; halting in stopped-and-safe state.",
                    restart_count=self.restart_count,
                    cause=cause,
                )
                return exit_code

            time.sleep(current_backoff)
            current_backoff = min(self.max_backoff_seconds, max(0.05, current_backoff * 2.0))

        return 0


def main() -> int:
    """Entrypoint for running the Edge Weed backend under watchdog supervision."""
    watchdog = BackendWatchdog()

    def _handle_sig(_signum: int, _frame: Any) -> None:
        watchdog.request_stop()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    return watchdog.run()


if __name__ == "__main__":
    sys.exit(main())
