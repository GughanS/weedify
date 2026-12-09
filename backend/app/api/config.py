from fastapi import APIRouter

from backend.app.core.runtime_config import ThresholdConfig, runtime_config

router = APIRouter(prefix="/config", tags=["Configuration"])


@router.get("/thresholds", response_model=ThresholdConfig)
async def get_thresholds() -> ThresholdConfig:
    """Retrieve currently active gating, terrain, and adaptation thresholds."""
    return runtime_config.get_thresholds()


@router.put("/thresholds", response_model=ThresholdConfig)
async def update_thresholds(payload: ThresholdConfig) -> ThresholdConfig:
    """Update and atomically persist field thresholds without a code deploy."""
    return runtime_config.update_thresholds(payload)
