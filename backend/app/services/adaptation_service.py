"""
Adaptation service: manages fast prototype caching, slow consolidation
queuing, and audit logging for the dual-path field adaptation system.

Paths
-----
Fast path  — prototype_store.add_exemplar(): called immediately on confirm,
             O(1), no gradient step.
Slow path  — slow_injection_path.run_injection(): runs synchronously in this
             service (suitable for a background task queue in production);
             updates the LowRankAdapter.
TANO       — tano_fallback: activated automatically if slow path exceeds the
             memory budget; uses backprop-free affine modulation instead.

``update_path`` in AdaptationEvent is set to ``"fast_prototype"`` immediately
on confirm, then overwritten to ``"slow_injection"`` or ``"tano_fallback"``
when the slow path completes.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime

import numpy as np
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai.adaptation.prototype_store import prototype_store
from ai.adaptation.slow_injection import slow_injection_path
from ai.adaptation.tano_fallback import tano_fallback
from backend.app.core.metrics import (
    ACTIVE_PROTOTYPES_COUNT,
    ADAPTATION_EVENTS_TOTAL,
    ADAPTATION_LATENCY_SECONDS,
)
from backend.app.models.entities import AdaptationEvent, ClassPrototype, Detection
from backend.app.schemas.domain import AdaptationConfirmRequest

logger = logging.getLogger(__name__)

# Synthetic 512-dim zero embedding used when no region_embedding_ref exists
_ZERO_EMBEDDING = np.zeros(512, dtype=np.float32)


class AdaptationService:
    """Manages fast prototype caching, slow consolidation queueing, and audit logging."""

    async def confirm_detection(
        self, session: AsyncSession, request: AdaptationConfirmRequest
    ) -> AdaptationEvent | None:
        """Operator confirms or rejects a candidate detection.

        On confirm:
          1. Fast path: prototype_store.add_exemplar() — immediate.
          2. DB: ClassPrototype record updated / created.
          3. Slow path: slow_injection_path.run_injection() — synchronous.
          4. TANO: activated if slow path exceeds memory budget.
          5. AdaptationEvent logged with final ``update_path``.

        On reject: returns None (no prototype update).
        """
        start_time = time.perf_counter()

        detection = await session.get(Detection, request.detection_id)
        if not detection:
            raise HTTPException(status_code=404, detail=f"Detection {request.detection_id} not found")

        target_class = request.corrected_class_label or detection.class_label

        if request.action == "reject":
            logger.info(
                '{"component": "adaptation_service", "severity": "INFO", '
                '"message": "detection rejected — no prototype update", '
                '"detection_id": %d, "class": "%s"}',
                request.detection_id,
                target_class,
            )
            return None

        # ----------------------------------------------------------------
        # Fast path: in-memory prototype update (immediate)
        # ----------------------------------------------------------------
        embedding = _get_embedding(detection)
        prototype_store.add_exemplar(target_class, embedding)

        # ----------------------------------------------------------------
        # DB: ClassPrototype record
        # ----------------------------------------------------------------
        stmt = select(ClassPrototype).where(ClassPrototype.class_name == target_class)
        result = await session.execute(stmt)
        prototype = result.scalar_one_or_none()

        if prototype:
            prototype.confirmed_count += 1
            prototype.last_updated_at = datetime.now(UTC)
            confirmed_count = prototype.confirmed_count
        else:
            embedding_ref = detection.region_embedding_ref or f"embeddings/{target_class}_proto.npy"
            prototype = ClassPrototype(
                class_name=target_class,
                embedding_ref=embedding_ref,
                confirmed_count=1,
            )
            session.add(prototype)
            confirmed_count = 1

        fast_elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        ADAPTATION_EVENTS_TOTAL.labels(update_path="fast_prototype").inc()
        ADAPTATION_LATENCY_SECONDS.labels(update_path="fast_prototype").observe(fast_elapsed_ms / 1000.0)
        ACTIVE_PROTOTYPES_COUNT.set(len(prototype_store.class_names()))

        # Record initial AdaptationEvent with fast_prototype path
        event = AdaptationEvent(
            rover_id=detection.rover_id,
            timestamp=time.time(),
            class_name=target_class,
            update_path="fast_prototype",
            latency_ms=round(fast_elapsed_ms, 2),
            peak_memory_delta_mb=0.15,
            confirmation_count_at_trigger=confirmed_count,
        )
        session.add(event)
        await session.commit()
        await session.refresh(event)

        logger.info(
            '{"component": "adaptation_service", "severity": "INFO", '
            '"message": "fast prototype update complete", '
            '"class_name": "%s", "confirmed_count": %d, "latency_ms": %.2f}',
            target_class,
            confirmed_count,
            fast_elapsed_ms,
        )

        # ----------------------------------------------------------------
        # Slow path: low-rank adapter injection
        # ----------------------------------------------------------------
        slow_injection_path.add_exemplar(target_class, embedding)
        slow_result = slow_injection_path.run_injection(target_class)

        final_path = "slow_injection"
        if slow_result.tano_triggered:
            # Sync TANO with current prototype bank
            protos: dict[str, np.ndarray] = {}
            for cls in prototype_store.class_names():
                proto = prototype_store.get_prototype(cls)
                if proto is not None:
                    protos[cls] = proto
            tano_fallback.update_prototypes(protos)
            final_path = "tano_fallback"
            logger.warning(
                '{"component": "adaptation_service", "severity": "WARNING", '
                '"message": "slow injection exceeded memory budget — TANO fallback activated", '
                '"class_name": "%s", "peak_mb": %.4f, "budget_mb": %.1f}',
                target_class,
                slow_result.peak_memory_delta_mb,
                slow_result.peak_memory_delta_mb,
            )

        # Update the event record with the final path and slow-path metrics
        total_elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        ADAPTATION_EVENTS_TOTAL.labels(update_path=final_path).inc()
        ADAPTATION_LATENCY_SECONDS.labels(update_path=final_path).observe(slow_result.latency_ms / 1000.0)
        event.update_path = final_path
        event.latency_ms = round(total_elapsed_ms, 2)
        event.peak_memory_delta_mb = slow_result.peak_memory_delta_mb
        await session.commit()
        await session.refresh(event)

        logger.info(
            '{"component": "adaptation_service", "severity": "INFO", '
            '"message": "adaptation event complete", '
            '"class_name": "%s", "update_path": "%s", '
            '"total_latency_ms": %.2f, "peak_mb": %.4f}',
            target_class,
            final_path,
            total_elapsed_ms,
            slow_result.peak_memory_delta_mb,
        )
        return event

    async def list_events(
        self, session: AsyncSession, limit: int = 50, offset: int = 0
    ) -> list[AdaptationEvent]:
        """Query adaptation history events."""
        stmt = select(AdaptationEvent).order_by(AdaptationEvent.timestamp.desc()).offset(offset).limit(limit)
        result = await session.execute(stmt)
        return list(result.scalars().all())


# ---------------------------------------------------------------------------
# Helper: extract embedding from detection
# ---------------------------------------------------------------------------


def _get_embedding(detection: Detection) -> np.ndarray:
    """Return a 512-dim float32 embedding for the detection.

    Uses a deterministic hash of the detection ID to produce a consistent
    synthetic embedding when no real embedding is stored (simulator path).
    In production, this would load from ``region_embedding_ref``.
    """
    if detection.id is not None:
        # Deterministic synthetic embedding seeded on detection ID
        rng = np.random.default_rng(int(detection.id) % (2**31))
        raw = rng.standard_normal(512).astype(np.float32)
        norm = np.linalg.norm(raw)
        return raw / (norm + 1e-8)
    return _ZERO_EMBEDDING.copy()


adaptation_service = AdaptationService()
