from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.session import get_db
from backend.app.schemas.domain import (
    SprayDecisionCreate,
    SprayDecisionResponse,
    SprayReportResponse,
)
from backend.app.services.spray_service import spray_service

router = APIRouter(prefix="/spray-decisions", tags=["Spray Decisions"])


@router.get("", response_model=list[SprayDecisionResponse])
async def list_spray_decisions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    session: AsyncSession = Depends(get_db),
) -> list[SprayDecisionResponse]:
    """List recent simulated spray decisions (audit log only, no actuation)."""
    records = await spray_service.list_spray_decisions(session=session, limit=limit, offset=offset)
    return [SprayDecisionResponse.model_validate(r) for r in records]


@router.post("", response_model=SprayDecisionResponse, status_code=status.HTTP_201_CREATED)
async def log_spray_decision(
    payload: SprayDecisionCreate, session: AsyncSession = Depends(get_db)
) -> SprayDecisionResponse:
    """
    Log a spray decision (simulated-only audit log).

    RESEARCH SCOPE BOUNDARY:
    Herbicide application is disabled in this phase.
    This endpoint verifies and audits what WOULD be sprayed.
    """
    record = await spray_service.log_spray_decision(session=session, payload=payload)
    return SprayDecisionResponse.model_validate(record)


@router.get("/report", response_model=SprayReportResponse)
async def get_spray_report(
    session: AsyncSession = Depends(get_db),
) -> SprayReportResponse:
    """Retrieve aggregate decision and suppression report."""
    return await spray_service.generate_report(session=session)
