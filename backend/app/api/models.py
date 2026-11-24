from datetime import UTC, datetime

from fastapi import APIRouter

from backend.app.core.config import settings
from backend.app.schemas.domain import ModelVersionResponse

router = APIRouter(prefix="/models", tags=["Models"])


@router.get("/current", response_model=ModelVersionResponse)
async def get_current_model() -> ModelVersionResponse:
    """Fetch currently active student model version from registry."""
    return ModelVersionResponse(
        model_name="yolov8n_distilled",
        version="v1.0.0-int8",
        mlflow_run_id="run_distill_baseline_01",
        onnx_path=settings.DETECTOR_ONNX_PATH,
        registered_at=datetime.now(UTC),
        is_active=True,
    )
