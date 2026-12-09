from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.session import get_db
from backend.app.schemas.domain import ModelVersionResponse
from backend.app.services.model_registry import model_registry_client

router = APIRouter(prefix="/models", tags=["Models"])


class ModelRegisterRequest(BaseModel):
    version: str = Field(..., min_length=1, max_length=64)
    onnx_path: str = Field(..., min_length=1, max_length=256)
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    activate: bool = Field(default=True)


class ModelRollbackRequest(BaseModel):
    target_version: str | None = Field(
        default=None,
        max_length=64,
        description="Optional explicit version tag; defaults to most recent previous version.",
    )


@router.get("/current", response_model=ModelVersionResponse)
async def get_current_model(session: AsyncSession = Depends(get_db)) -> ModelVersionResponse:
    """Fetch currently active student model version from the registry (or local fallback)."""
    return await model_registry_client.get_active_model(session=session)


@router.get("/versions", response_model=list[ModelVersionResponse])
async def list_model_versions(session: AsyncSession = Depends(get_db)) -> list[ModelVersionResponse]:
    """List all registered student model versions for audit and rollback."""
    return await model_registry_client.list_versions(session=session)


@router.post("/register", response_model=ModelVersionResponse, status_code=status.HTTP_201_CREATED)
async def register_model_version(
    payload: ModelRegisterRequest, session: AsyncSession = Depends(get_db)
) -> ModelVersionResponse:
    """Register a student ONNX version and optionally promote it active."""
    return await model_registry_client.register_version(
        session=session,
        version=payload.version,
        onnx_path=payload.onnx_path,
        mlflow_run_id=payload.mlflow_run_id,
        activate=payload.activate,
    )


@router.post("/rollback", response_model=ModelVersionResponse)
async def rollback_model_version(
    payload: ModelRollbackRequest, session: AsyncSession = Depends(get_db)
) -> ModelVersionResponse:
    """Roll back the active student model version end-to-end and hot-reload detector."""
    return await model_registry_client.rollback(
        session=session,
        target_version=payload.target_version,
    )
