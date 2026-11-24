import time

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.models.entities import Detection, Rover
from backend.app.schemas.domain import DetectionCreate


class DetectionService:
    """Manages perception detection logging and filtering."""

    async def create_detection(self, session: AsyncSession, payload: DetectionCreate) -> Detection:
        """Create and store a detection."""
        # Ensure rover exists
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
        return detection

    async def list_detections(
        self,
        session: AsyncSession,
        limit: int = 50,
        offset: int = 0,
        class_label: str | None = None,
        min_confidence: float | None = None,
    ) -> list[Detection]:
        """Query detections with filtering."""
        stmt = select(Detection).order_by(Detection.timestamp.desc()).offset(offset).limit(limit)

        if class_label:
            stmt = stmt.where(Detection.class_label == class_label)
        if min_confidence is not None:
            stmt = stmt.where(Detection.confidence >= min_confidence)

        result = await session.execute(stmt)
        return list(result.scalars().all())


detection_service = DetectionService()
