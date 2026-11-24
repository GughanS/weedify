from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.session import get_db
from backend.app.schemas.domain import DetectionCreate, DetectionResponse
from backend.app.services.detection_service import detection_service

router = APIRouter(prefix="/detections", tags=["Detections"])


@router.post("", response_model=DetectionResponse, status_code=status.HTTP_201_CREATED)
async def create_detection(
    payload: DetectionCreate, session: AsyncSession = Depends(get_db)
) -> DetectionResponse:
    """Post an open-vocabulary candidate detection (bbox + embedding reference)."""
    detection = await detection_service.create_detection(session=session, payload=payload)
    return DetectionResponse.model_validate(detection)


@router.get("", response_model=list[DetectionResponse])
async def list_detections(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    class_label: str | None = Query(default=None),
    min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
    session: AsyncSession = Depends(get_db),
) -> list[DetectionResponse]:
    """List and filter historical detections."""
    detections = await detection_service.list_detections(
        session=session,
        limit=limit,
        offset=offset,
        class_label=class_label,
        min_confidence=min_confidence,
    )
    return [DetectionResponse.model_validate(d) for d in detections]
