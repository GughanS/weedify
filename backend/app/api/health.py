from fastapi import APIRouter
from pydantic import BaseModel

from backend.app.core.config import settings

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    status: str
    simulate_hardware: bool


@router.get("/health", response_model=HealthResponse)
async def get_health() -> HealthResponse:
    """Return platform liveness status and hardware simulation mode."""
    return HealthResponse(
        status="ok",
        simulate_hardware=settings.SIMULATE_HARDWARE,
    )
