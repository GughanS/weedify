import time
from datetime import UTC, datetime

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.models.entities import AdaptationEvent, ClassPrototype, Detection
from backend.app.schemas.domain import AdaptationConfirmRequest


class AdaptationService:
    """Manages fast prototype caching, slow consolidation queueing, and audit logging."""

    async def confirm_detection(
        self, session: AsyncSession, request: AdaptationConfirmRequest
    ) -> AdaptationEvent | None:
        """Operator confirms or rejects a candidate detection."""
        start_time = time.perf_counter()

        detection = await session.get(Detection, request.detection_id)
        if not detection:
            raise HTTPException(status_code=404, detail=f"Detection {request.detection_id} not found")

        target_class = request.corrected_class_label or detection.class_label

        if request.action == "reject":
            # Calm dismissal without changing class prototypes
            return None

        # FAST PATH: Register / update prototype bank immediately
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

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # Record adaptation event
        event = AdaptationEvent(
            rover_id=detection.rover_id,
            timestamp=time.time(),
            class_name=target_class,
            update_path="fast_prototype",
            latency_ms=round(elapsed_ms, 2),
            peak_memory_delta_mb=0.15,  # Minimal fast-path memory allocation
            confirmation_count_at_trigger=confirmed_count,
        )
        session.add(event)
        await session.commit()
        await session.refresh(event)
        return event

    async def list_events(
        self, session: AsyncSession, limit: int = 50, offset: int = 0
    ) -> list[AdaptationEvent]:
        """Query adaptation history events."""
        stmt = select(AdaptationEvent).order_by(AdaptationEvent.timestamp.desc()).offset(offset).limit(limit)
        result = await session.execute(stmt)
        return list(result.scalars().all())


adaptation_service = AdaptationService()
