"""
Detection service: full open-vocabulary perception pipeline.

Frame flow
----------
frame → OpenVocabularyDetector
      → terrain_gate.evaluate()          # safety gate first
          ├─ SUPPRESSED → queue_frame(), return early
          └─ PASS
              → novelty_gate.register_frame()
              → novelty_gate.is_novel()
                  ├─ NOVEL   → persist detection (novel=True), publish MQTT alert
                  └─ KNOWN   → prototype_store.match() → persist with label
              → spray_service decision (logged/simulated only)

Adaptation confirm path (called by adaptation_service)
-------------------------------------------------------
On operator confirm:
  1. prototype_store.add_exemplar() — fast path, immediate
  2. slow_injection_path.add_exemplar() + run_injection() — dispatched here
  3. tano_fallback.update_prototypes() if TANO triggered
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai.adaptation.prototype_store import prototype_store
from ai.adaptation.slow_injection import slow_injection_path
from ai.adaptation.tano_fallback import tano_fallback
from ai.gating.novelty_gate import NoveltyGate
from ai.gating.terrain_gate import IMUSnapshot, OdomSnapshot, TerrainGate
from ai.inference.detector import detector
from backend.app.core.metrics import (
    ACTIVE_PROTOTYPES_COUNT,
    DETECTIONS_TOTAL,
    INFERENCE_LATENCY_SECONDS,
    TERRAIN_GATE_SUPPRESSIONS_TOTAL,
)
from backend.app.models.entities import Detection, Rover
from backend.app.schemas.domain import DetectionCreate

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Module-level gate instances (singletons for the process lifetime)
_novelty_gate = NoveltyGate(prototype_store=prototype_store)
_terrain_gate = TerrainGate()
_frame_counter: int = 0  # monotonic frame ID


def _next_frame_id() -> int:
    global _frame_counter
    _frame_counter += 1
    return _frame_counter


class DetectionService:
    """Manages perception detection: gating, labelling, logging, and DB persistence."""

    # ------------------------------------------------------------------
    # DB-level detection CRUD
    # ------------------------------------------------------------------

    async def create_detection(self, session: AsyncSession, payload: DetectionCreate) -> Detection:
        """Create and store a detection record (direct API path)."""
        rover = await session.get(Rover, payload.rover_id)
        if not rover:
            rover = Rover(id=payload.rover_id, name=f"Rover {payload.rover_id}", status="running")
            session.add(rover)

        detection = Detection(
            rover_id=payload.rover_id,
            timestamp=time.time(),
            image_ref=payload.image_ref,
            class_label=payload.class_label,
            confidence=payload.confidence,
            bbox_x=payload.bbox_x,
            bbox_y=payload.bbox_y,
            bbox_w=payload.bbox_w,
            bbox_h=payload.bbox_h,
            region_embedding_ref=payload.region_embedding_ref,
            source=payload.source,
        )
        session.add(detection)
        await session.commit()
        await session.refresh(detection)
        DETECTIONS_TOTAL.labels(class_label=detection.class_label, is_novel="false").inc()
        return detection

    async def list_detections(
        self,
        session: AsyncSession,
        limit: int = 50,
        offset: int = 0,
        class_label: str | None = None,
        min_confidence: float | None = None,
    ) -> list[Detection]:
        """Query detections with optional filtering."""
        stmt = select(Detection).order_by(Detection.timestamp.desc()).offset(offset).limit(limit)
        if class_label:
            stmt = stmt.where(Detection.class_label == class_label)
        if min_confidence is not None:
            stmt = stmt.where(Detection.confidence >= min_confidence)
        result = await session.execute(stmt)
        return list(result.scalars().all())

    # ------------------------------------------------------------------
    # Full pipeline: frame → gated decision → DB
    # ------------------------------------------------------------------

    async def process_frame(
        self,
        session: AsyncSession,
        rover_id: str,
        frame: np.ndarray,
        imu: IMUSnapshot,
        odom: OdomSnapshot,
        image_ref: str = "sim_frame",
    ) -> list[Detection]:
        """Run the full perception pipeline on a single camera frame.

        Parameters
        ----------
        session:
            Async DB session.
        rover_id:
            Platform identifier.
        frame:
            H×W×3 uint8 RGB frame.
        imu:
            Current IMU reading (pitch, roll, heading).
        odom:
            Current wheel odometry (commanded vs. observed per wheel).
        image_ref:
            Storage reference for the raw frame (e.g. filename or URI).

        Returns
        -------
        list[Detection]
            Persisted detection records for this frame (may be empty if
            terrain gate suppressed all detections).
        """
        frame_id = _next_frame_id()
        persisted: list[Detection] = []
        t0 = time.perf_counter()

        # 1. Terrain gate — safety check before any AI
        suppressed, reason = _terrain_gate.evaluate(imu, odom)
        if suppressed:
            supp_label = "slip" if reason and "slip" in reason else "tilt"
            TERRAIN_GATE_SUPPRESSIONS_TOTAL.labels(reason=supp_label).inc()
            # Queue every raw detection for re-evaluation after stabilisation
            raw_detections = detector.detect(frame)
            for det in raw_detections:
                _terrain_gate.queue_frame(
                    frame_data={"frame_id": frame_id, "image_ref": image_ref},
                    detection=det,
                    reason=reason or "terrain_suppressed",
                )
            INFERENCE_LATENCY_SECONDS.observe(time.perf_counter() - t0)
            logger.warning(
                '{"component": "detection_service", "severity": "WARNING", '
                '"message": "frame suppressed by terrain gate", '
                '"rover_id": "%s", "frame_id": %d, "reason": "%s", '
                '"queued": %d}',
                rover_id,
                frame_id,
                reason,
                _terrain_gate.queue_depth(),
            )
            return persisted

        # 2. Drain any previously-queued frames now that platform is stable
        queued = _terrain_gate.drain_queue()
        for item in queued:
            det = item.detection
            bbox_center = (det.bbox[0] + det.bbox[2] / 2, det.bbox[1] + det.bbox[3] / 2)
            _novelty_gate.register_frame(bbox_center, frame_id)
            novel = _novelty_gate.is_novel(det.embedding, bbox_center, frame_id)
            label = "unknown" if novel else prototype_store.match(det.embedding)[0] or "unknown"
            rec = await self._persist_detection(
                session, rover_id, det, label, novel, image_ref=item.frame_data.get("image_ref", "queued")
            )
            persisted.append(rec)

        # 3. Run detector on current frame
        raw_detections = detector.detect(frame)

        for det in raw_detections:
            bbox_center = (det.bbox[0] + det.bbox[2] / 2, det.bbox[1] + det.bbox[3] / 2)

            # Always register for temporal state
            _novelty_gate.register_frame(bbox_center, frame_id)

            # Criterion 1 + 2 together
            novel = _novelty_gate.is_novel(det.embedding, bbox_center, frame_id)

            if novel:
                label = "unknown_novel"
            else:
                matched_class, sim = prototype_store.match(det.embedding)
                label = matched_class if matched_class else det.class_label

            rec = await self._persist_detection(session, rover_id, det, label, novel, image_ref)
            persisted.append(rec)

        INFERENCE_LATENCY_SECONDS.observe(time.perf_counter() - t0)
        return persisted

    # ------------------------------------------------------------------
    # Adaptation confirm (fast + slow paths)
    # ------------------------------------------------------------------

    async def handle_confirmation(
        self,
        rover_id: str,
        class_name: str,
        embedding: np.ndarray,
    ) -> dict[str, Any]:
        """Called after operator confirms a novel detection.

        Runs fast-path prototype update immediately.  Dispatches slow
        injection synchronously (suitable for async task queue in production).

        Returns a summary dict for the adaptation_service to log.
        """
        # Fast path: O(1), immediate
        prototype_store.add_exemplar(class_name, embedding)

        # Slow path: in-process (blocking but fast for small exemplar sets)
        slow_injection_path.add_exemplar(class_name, embedding)
        result = slow_injection_path.run_injection(class_name)

        update_path = "slow_injection"
        if result.tano_triggered:
            # Sync TANO prototype bank
            protos: dict[str, np.ndarray] = {}
            for cls in prototype_store.class_names():
                proto = prototype_store.get_prototype(cls)
                if proto is not None:
                    protos[cls] = proto
            tano_fallback.update_prototypes(protos)
            update_path = "tano_fallback"

        logger.info(
            '{"component": "detection_service", "severity": "INFO", '
            '"message": "adaptation confirmation processed", '
            '"rover_id": "%s", "class_name": "%s", "update_path": "%s", '
            '"latency_ms": %.2f, "peak_mb": %.4f}',
            rover_id,
            class_name,
            update_path,
            result.latency_ms,
            result.peak_memory_delta_mb,
        )

        return {
            "update_path": update_path,
            "latency_ms": result.latency_ms,
            "peak_memory_delta_mb": result.peak_memory_delta_mb,
            "tano_triggered": result.tano_triggered,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _persist_detection(
        self,
        session: AsyncSession,
        rover_id: str,
        det: Any,
        label: str,
        is_novel: bool,
        image_ref: str,
    ) -> Detection:
        """Write a detection record to the database."""
        # Ensure rover exists
        rover = await session.get(Rover, rover_id)
        if not rover:
            rover = Rover(id=rover_id, name=f"Rover {rover_id}", status="running")
            session.add(rover)

        detection = Detection(
            rover_id=rover_id,
            timestamp=time.time(),
            image_ref=image_ref,
            class_label=label,
            confidence=det.confidence,
            bbox_x=det.bbox[0],
            bbox_y=det.bbox[1],
            bbox_w=det.bbox[2],
            bbox_h=det.bbox[3],
            region_embedding_ref=None,
            source="pipeline" if not getattr(detector, "using_fallback", False) else "synthetic_fallback",
        )
        session.add(detection)
        await session.commit()
        await session.refresh(detection)
        DETECTIONS_TOTAL.labels(class_label=label, is_novel=str(is_novel).lower()).inc()
        ACTIVE_PROTOTYPES_COUNT.set(len(prototype_store.class_names()))

        logger.info(
            '{"component": "detection_service", "severity": "INFO", '
            '"message": "detection persisted", '
            '"rover_id": "%s", "label": "%s", "novel": %s, "confidence": %.3f}',
            rover_id,
            label,
            is_novel,
            det.confidence,
        )
        return detection


detection_service = DetectionService()
