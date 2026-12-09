from fastapi import APIRouter

from backend.app.schemas.domain import ModelVersionResponse
from backend.app.services.model_registry import model_registry_client

router = APIRouter(prefix="/models", tags=["Models"])


@router.get("/current", response_model=ModelVersionResponse)
async def get_current_model() -> ModelVersionResponse:
    """Fetch currently active student model version from the MLflow registry (or local fallback)."""
    return await model_registry_client.get_active_model()
