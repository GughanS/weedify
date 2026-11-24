"""
Terrain gate: suppresses novel-species confirmation prompts AND spray
decisions when instantaneous tilt or wheel-slip exceeds thresholds.

Paper requirement (Section IV-B)
---------------------------------
* Suppresses BOTH confirmation prompts AND spray decisions simultaneously.
* Never drops affected frames silently — always queues them for
  re-evaluation once the platform stabilises.
* Logs every suppression event with enough context to reconstruct "why".

Thresholds (from settings)
---------------------------
* ``TERRAIN_TILT_THRESHOLD_DEG``  (default 15°): pitch or roll magnitude
* ``WHEEL_SLIP_THRESHOLD_PCT``    (default 25%): any single wheel's slip %

Slip calculation
----------------
slip_pct = abs(commanded - observed) / (abs(commanded) + ε) × 100

A wheel-slip event is raised if **any** of the four wheels exceeds the
threshold (conservative: one slipping wheel is enough to flag instability).

Queue discipline
----------------
Queued (frame_data, detection) tuples are drained by ``drain_queue()``
when ``evaluate()`` returns ``(False, None)`` — i.e. the platform has
stabilised.  The caller must check ``drain_queue()`` after every evaluation
and re-submit the returned items through the full pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from backend.app.core.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class IMUSnapshot:
    """Minimal IMU fields needed by the terrain gate."""

    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    heading_deg: float = 0.0


@dataclass
class OdomSnapshot:
    """Per-wheel odometry snapshot for slip estimation.

    All four wheels of the independent-drive chassis.
    Speed values are in m/s (can be signed for direction).
    """

    fl_commanded: float = 0.0
    fl_observed: float = 0.0
    fr_commanded: float = 0.0
    fr_observed: float = 0.0
    rl_commanded: float = 0.0
    rl_observed: float = 0.0
    rr_commanded: float = 0.0
    rr_observed: float = 0.0


@dataclass
class QueuedItem:
    """A detection suppressed by the terrain gate, awaiting re-evaluation."""

    frame_data: Any
    detection: Any
    suppression_reason: str


# ---------------------------------------------------------------------------
# TerrainGate
# ---------------------------------------------------------------------------


class TerrainGate:
    """Terrain-aware suppression gate.

    Parameters
    ----------
    tilt_threshold_deg:
        Maximum allowable pitch or roll in degrees.
        Defaults to ``settings.TERRAIN_TILT_THRESHOLD_DEG``.
    slip_threshold_pct:
        Maximum allowable wheel-slip percentage for any single wheel.
        Defaults to ``settings.WHEEL_SLIP_THRESHOLD_PCT``.
    """

    def __init__(
        self,
        tilt_threshold_deg: float | None = None,
        slip_threshold_pct: float | None = None,
    ) -> None:
        self._tilt_thresh = (
            tilt_threshold_deg if tilt_threshold_deg is not None else settings.TERRAIN_TILT_THRESHOLD_DEG
        )
        self._slip_thresh = (
            slip_threshold_pct if slip_threshold_pct is not None else settings.WHEEL_SLIP_THRESHOLD_PCT
        )
        self._queue: list[QueuedItem] = []

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        imu: IMUSnapshot,
        odom: OdomSnapshot,
    ) -> tuple[bool, str | None]:
        """Determine whether the terrain gate should suppress decisions.

        Parameters
        ----------
        imu:
            Current IMU snapshot.
        odom:
            Current wheel odometry snapshot.

        Returns
        -------
        tuple[bool, str | None]
            ``(suppressed, reason)`` — reason is a human-readable string
            when suppressed, None otherwise.
        """
        # Tilt check
        pitch_abs = abs(imu.pitch_deg)
        roll_abs = abs(imu.roll_deg)
        if pitch_abs > self._tilt_thresh:
            reason = f"tilt_suppressed:pitch={pitch_abs:.1f}deg>threshold={self._tilt_thresh:.1f}deg"
            self._log_suppression(reason, imu, odom)
            return (True, reason)
        if roll_abs > self._tilt_thresh:
            reason = f"tilt_suppressed:roll={roll_abs:.1f}deg>threshold={self._tilt_thresh:.1f}deg"
            self._log_suppression(reason, imu, odom)
            return (True, reason)

        # Wheel-slip check
        worst_wheel, worst_slip = self._max_slip(odom)
        if worst_slip > self._slip_thresh:
            reason = (
                f"slip_suppressed:wheel={worst_wheel},slip={worst_slip:.1f}pct"
                f">threshold={self._slip_thresh:.1f}pct"
            )
            self._log_suppression(reason, imu, odom)
            return (True, reason)

        return (False, None)

    # ------------------------------------------------------------------
    # Queue management
    # ------------------------------------------------------------------

    def queue_frame(self, frame_data: Any, detection: Any, reason: str) -> None:
        """Add a suppressed detection to the stabilisation queue.

        Never drops silently — the item stays in the queue until
        ``drain_queue()`` is called after the platform stabilises.

        Parameters
        ----------
        frame_data:
            Arbitrary frame context (e.g. numpy array or frame ID).
        detection:
            Detection payload to re-evaluate.
        reason:
            The suppression reason string from ``evaluate()``.
        """
        item = QueuedItem(frame_data=frame_data, detection=detection, suppression_reason=reason)
        self._queue.append(item)
        logger.info(
            '{"component": "terrain_gate", "severity": "INFO", '
            '"message": "frame queued for re-evaluation", '
            '"reason": "%s", "queue_depth": %d}',
            reason,
            len(self._queue),
        )

    def drain_queue(self) -> list[QueuedItem]:
        """Return and clear all queued items (called when platform stabilises).

        Returns
        -------
        list[QueuedItem]
            Items that were suppressed and must be re-evaluated through the
            full pipeline (novelty gate + spray decision).
        """
        items = list(self._queue)
        self._queue.clear()
        if items:
            logger.info(
                '{"component": "terrain_gate", "severity": "INFO", '
                '"message": "queue drained — re-evaluating %d suppressed frames"}',
                len(items),
            )
        return items

    def queue_depth(self) -> int:
        """Current number of queued items awaiting re-evaluation."""
        return len(self._queue)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _wheel_slip_pct(commanded: float, observed: float) -> float:
        """Compute slip percentage for a single wheel."""
        denom = abs(commanded) + 1e-6
        return abs(commanded - observed) / denom * 100.0

    def _max_slip(self, odom: OdomSnapshot) -> tuple[str, float]:
        """Find the wheel with the worst slip ratio."""
        wheels = {
            "FL": (odom.fl_commanded, odom.fl_observed),
            "FR": (odom.fr_commanded, odom.fr_observed),
            "RL": (odom.rl_commanded, odom.rl_observed),
            "RR": (odom.rr_commanded, odom.rr_observed),
        }
        worst_name = "none"
        worst_slip = 0.0
        for name, (cmd, obs) in wheels.items():
            slip = self._wheel_slip_pct(cmd, obs)
            if slip > worst_slip:
                worst_slip = slip
                worst_name = name
        return worst_name, worst_slip

    def _log_suppression(
        self,
        reason: str,
        imu: IMUSnapshot,
        odom: OdomSnapshot,
    ) -> None:
        """Structured log for every terrain suppression event."""
        logger.warning(
            '{"component": "terrain_gate", "severity": "WARNING", '
            '"message": "terrain gate ACTIVE — suppressing decisions", '
            '"reason": "%s", '
            '"pitch_deg": %.2f, "roll_deg": %.2f}',
            reason,
            imu.pitch_deg,
            imu.roll_deg,
        )
