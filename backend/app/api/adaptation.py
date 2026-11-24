from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.session import get_db
from backend.app.schemas.domain import AdaptationConfirmRequest, AdaptationEventResponse
from backend.app.services.adaptation_service import adaptation_service

router = APIRouter(prefix="/adaptation", tags=["Adaptation"])


class DismissalResponse(BaseModel):
    status: str
    message: str


@router.post("/confirm", status_code=status.HTTP_200_OK)
async def confirm_adaptation(request: AdaptationConfirmRequest, session: AsyncSession = Depends(get_db)):
    """
    Operator confirms or rejects a flagged candidate detection.
    Confirm triggers the fast-path prototype cache immediately and queues slow injection.
    """
    event = await adaptation_service.confirm_detection(session=session, request=request)
    if event:
        return AdaptationEventResponse.model_validate(event)
    return DismissalResponse(
        status="dismissed",
        message=f"Candidate detection {request.detection_id} rejected by operator.",
    )


@router.get("/events", response_model=list[AdaptationEventResponse])
async def list_adaptation_events(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    session: AsyncSession = Depends(get_db),
) -> list[AdaptationEventResponse]:
    """Retrieve history of field adaptation events across fast/slow/TANO paths."""
    events = await adaptation_service.list_events(session=session, limit=limit, offset=offset)
    return [AdaptationEventResponse.model_validate(e) for e in events]
