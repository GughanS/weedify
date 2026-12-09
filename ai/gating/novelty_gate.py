"""
Novelty gate implementing the two-criterion uncertainty check.

Both criteria are **required simultaneously** (Section IV-A of the paper).
Triggering on only one criterion is a safety violation — do not simplify.

Criterion 1 — Semantic novelty
    max cosine similarity between the candidate region embedding and every
    registered class prototype < settings.NOVELTY_COSINE_THRESHOLD (0.65)

Criterion 2 — Temporal consistency
    The same spatial region has been detected across N ≥ 3 consecutive frames
    within a spatial neighbourhood of radius max_spatial_drift (default 0.10
    in normalised [0,1] image coordinates).

Gate behaviour
--------------
* ``register_frame`` must be called on **every** detection, regardless of
  novelty outcome.  This maintains the temporal state correctly.
* ``is_novel`` reads the state built by ``register_frame``.
* Interruptions (a frame where the candidate is NOT seen near the bbox centre)
  reset the consecutive-frame counter for that region.

Thread safety
-------------
Not thread-safe.  Callers must serialise access (the detection service runs
frame processing in a single async loop on the event thread).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from ai.adaptation.prototype_store import PrototypeStore
from backend.app.core.runtime_config import runtime_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal tracking types
# ---------------------------------------------------------------------------


@dataclass
class _RegionTrack:
    """State for a single spatial region across time.

    Parameters
    ----------
    bbox_center:
        ``(cx, cy)`` normalised coordinates of the last confirmed detection.
    consecutive_count:
        Number of consecutive frames where this region was observed within
        ``max_spatial_drift`` of its first bbox center.
    last_frame_id:
        Frame index of the most recent observation.
    """

    bbox_center: tuple[float, float]
    consecutive_count: int = 1
    last_frame_id: int = 0


# ---------------------------------------------------------------------------
# NoveltyGate
# ---------------------------------------------------------------------------


class NoveltyGate:
    """Two-criterion novelty gate (semantic + temporal).

    Parameters
    ----------
    prototype_store:
        Live prototype bank.  Must be the same instance used by the
        adaptation service so that confirmations are reflected immediately.
    novelty_threshold:
        Cosine similarity threshold below which a candidate is semantically
        novel.  Defaults to ``settings.NOVELTY_COSINE_THRESHOLD`` (0.65).
    consistency_frames:
        Minimum consecutive frames required before a candidate is flagged as
        novel.  Defaults to ``settings.TEMPORAL_CONSISTENCY_FRAMES`` (3).
    max_spatial_drift:
        Maximum normalised distance (Euclidean, in [0,1] image coords) the
        bbox centre may drift between frames while still counting as the same
        region.  Default 0.10.
    max_region_age_frames:
        Frames after which an unseen region is evicted from the buffer.
        Default 30 (≈3 s at 10 Hz).
    """

    def __init__(
        self,
        prototype_store: PrototypeStore,
        novelty_threshold: float | None = None,
        consistency_frames: int | None = None,
        max_spatial_drift: float = 0.10,
        max_region_age_frames: int = 30,
    ) -> None:
        self._store = prototype_store
        self._threshold_override = novelty_threshold
        self._n_frames_override = consistency_frames
        self._max_drift = max_spatial_drift
        self._max_age = max_region_age_frames

        # Key: (cx_bin, cy_bin) coarse spatial cell; Value: _RegionTrack
        # We bin the continuous bbox centre into coarse cells to avoid
        # creating a unique track for every sub-pixel shift.
        self._tracks: dict[tuple[int, int], _RegionTrack] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register_frame(
        self,
        bbox_center: tuple[float, float],
        frame_id: int,
    ) -> None:
        """Record that a detection appeared near ``bbox_center`` in ``frame_id``.

        Must be called on **every** detection to keep temporal state correct.
        Does not evaluate novelty.

        Parameters
        ----------
        bbox_center:
            ``(cx, cy)`` normalised to [0, 1].
        frame_id:
            Monotonically increasing frame counter.
        """
        self._evict_stale(frame_id)
        key = self._find_track_key(bbox_center)

        if key is None:
            # New region — start a fresh track
            cell = self._to_cell(bbox_center)
            self._tracks[cell] = _RegionTrack(
                bbox_center=bbox_center,
                consecutive_count=1,
                last_frame_id=frame_id,
            )
        else:
            track = self._tracks[key]
            if frame_id == track.last_frame_id + 1:
                # Consecutive frame — increment counter
                track.consecutive_count += 1
            else:
                # Non-consecutive — reset counter
                track.consecutive_count = 1
            track.bbox_center = bbox_center
            track.last_frame_id = frame_id

    def is_novel(
        self,
        embedding: np.ndarray,
        bbox_center: tuple[float, float],
        frame_id: int,
    ) -> bool:
        """Evaluate the two-criterion novelty gate.

        Returns True **only** if BOTH criteria are satisfied.

        Parameters
        ----------
        embedding:
            512-dim float32 embedding for criterion 1.
        bbox_center:
            ``(cx, cy)`` normalised coordinates for criterion 2.
        frame_id:
            Current frame counter (must match the latest ``register_frame``
            call for this detection).

        Returns
        -------
        bool
            True ↔ semantically novel AND temporally consistent.
        """
        cfg = runtime_config.get_thresholds()
        threshold = (
            self._threshold_override if self._threshold_override is not None else cfg.novelty_cosine_threshold
        )
        n_frames = (
            self._n_frames_override
            if self._n_frames_override is not None
            else cfg.temporal_consistency_frames
        )

        # Criterion 1: semantic novelty
        _, max_sim = self._store.match(embedding)
        semantically_novel = max_sim < threshold

        # Criterion 2: temporal consistency
        key = self._find_track_key(bbox_center)
        if key is not None:
            consecutive = self._tracks[key].consecutive_count
        else:
            consecutive = 0
        temporally_consistent = consecutive >= n_frames

        novel = semantically_novel and temporally_consistent

        logger.debug(
            '{"component": "novelty_gate", "severity": "DEBUG", '
            '"message": "gate evaluated", '
            '"max_sim": %.4f, "threshold": %.2f, "consecutive": %d, '
            '"min_frames": %d, "result": %s, "frame_id": %d}',
            max_sim,
            threshold,
            consecutive,
            n_frames,
            novel,
            frame_id,
        )
        return novel

    def reset_region(self, bbox_center: tuple[float, float]) -> None:
        """Manually reset the temporal track for a region (e.g. after confirmation)."""
        key = self._find_track_key(bbox_center)
        if key is not None:
            del self._tracks[key]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _to_cell(self, bbox_center: tuple[float, float]) -> tuple[int, int]:
        """Map a continuous bbox centre to a coarse grid cell (10×10 grid)."""
        cx, cy = bbox_center
        return (int(cx * 10), int(cy * 10))

    def _find_track_key(self, bbox_center: tuple[float, float]) -> tuple[int, int] | None:
        """Find an existing track whose centre is within max_spatial_drift."""
        cx, cy = bbox_center
        for cell, track in self._tracks.items():
            tcx, tcy = track.bbox_center
            dist = math.sqrt((cx - tcx) ** 2 + (cy - tcy) ** 2)
            if dist <= self._max_drift:
                return cell
        return None

    def _evict_stale(self, current_frame_id: int) -> None:
        """Remove tracks not seen for more than ``max_region_age_frames``."""
        stale = [k for k, t in self._tracks.items() if current_frame_id - t.last_frame_id > self._max_age]
        for k in stale:
            del self._tracks[k]
