"""
MLflow Model Registry client with offline local-disk fallback and rollback.

Edge Weed operates fully offline in the field.  When connected to an
MLflow tracking server (e.g., via docker-compose or staging), this client
queries the latest active/Production model version from the registry and
resolves its ONNX artifact path.  When MLflow is unreachable or has no
registered versions yet, it falls back cleanly to the active ``ModelVersion``
DB row or ``settings.DETECTOR_ONNX_PATH``.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ai.inference.detector import detector
from backend.app.core.config import settings
from backend.app.models.entities import ModelVersion
from backend.app.schemas.domain import ModelVersionResponse

logger = logging.getLogger("backend.services.model_registry")

DEFAULT_MODEL_NAME = "yolov8n_distilled"
DEFAULT_MODEL_VERSION = "v1.0.0-int8"


class ModelRegistryClient:
    """Queries MLflow REST API for active student ONNX models with local DB rollback."""

    def __init__(
        self,
        tracking_uri: str | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
        timeout_seconds: float = 2.0,
    ) -> None:
        self.tracking_uri = (tracking_uri or settings.MLFLOW_TRACKING_URI).rstrip("/")
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self._cached_active: ModelVersionResponse | None = None

    def resolve_active_onnx_path(self) -> str:
        """
        Synchronously resolve the active ONNX model path for detector initialization.
        Falls back to ``settings.DETECTOR_ONNX_PATH`` if registry is offline or artifact missing.
        """
        if self._cached_active and Path(self._cached_active.onnx_path).exists():
            return self._cached_active.onnx_path
        return settings.DETECTOR_ONNX_PATH

    async def get_active_model(self, session: AsyncSession | None = None) -> ModelVersionResponse:
        """
        Fetch the active student model version:
          1. Prefer an explicitly pinned active row in ``model_versions`` if present.
          2. Otherwise query the MLflow registry.
          3. Fall back cleanly to cached or local configured metadata.
        """
        if session is not None:
            stmt = (
                select(ModelVersion)
                .where(ModelVersion.is_active.is_(True))
                .order_by(ModelVersion.registered_at.desc(), ModelVersion.id.desc())
                .limit(1)
            )
            db_active = (await session.execute(stmt)).scalar_one_or_none()
            if db_active is not None:
                resp = ModelVersionResponse.model_validate(db_active)
                self._cached_active = resp
                return resp

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.get(
                    f"{self.tracking_uri}/api/2.0/mlflow/model-versions/search",
                    params={"filter": f"name='{self.model_name}'"},
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    versions: list[dict[str, Any]] = payload.get("model_versions", [])
                    selected = self._select_preferred_version(versions)
                    if selected is not None:
                        model_info = self._to_response(selected)
                        self._cached_active = model_info
                        return model_info
        except Exception as exc:  # noqa: BLE001
            logger.info(
                "MLflow registry unavailable at %s (%s); using local fallback path %s.",
                self.tracking_uri,
                str(exc),
                settings.DETECTOR_ONNX_PATH,
            )

        return self._local_fallback()

    async def list_versions(self, session: AsyncSession) -> list[ModelVersionResponse]:
        """List all model versions registered in the local DB registry."""
        stmt = select(ModelVersion).order_by(ModelVersion.id.desc())
        rows = (await session.execute(stmt)).scalars().all()
        return [ModelVersionResponse.model_validate(r) for r in rows]

    async def register_version(
        self,
        session: AsyncSession,
        version: str,
        onnx_path: str,
        mlflow_run_id: str | None = None,
        activate: bool = True,
    ) -> ModelVersionResponse:
        """Register a versioned model entry and optionally promote it atomically."""
        try:
            if activate:
                await session.execute(update(ModelVersion).values(is_active=False))

            row = ModelVersion(
                model_name=self.model_name,
                version=version,
                mlflow_run_id=mlflow_run_id,
                onnx_path=onnx_path,
                registered_at=datetime.now(UTC),
                is_active=activate,
            )
            session.add(row)
            await session.commit()
            await session.refresh(row)
        except Exception:
            await session.rollback()
            raise

        resp = ModelVersionResponse.model_validate(row)
        if activate:
            detector.reload_model(onnx_path)
            self._cached_active = resp
            logger.info("Activated model version %s (%s)", version, onnx_path)
        return resp

    async def rollback(
        self,
        session: AsyncSession,
        target_version: str | None = None,
    ) -> ModelVersionResponse:
        """
        Roll back the active student model to ``target_version`` (or the most
        recent inactive version) atomically and hot-reload the detector.
        """
        stmt = select(ModelVersion).order_by(ModelVersion.id.desc())
        rows = list((await session.execute(stmt)).scalars().all())
        if not rows:
            raise HTTPException(status_code=404, detail="No registered model versions available for rollback")

        target: ModelVersion | None = None
        if target_version is not None:
            for row in rows:
                if row.version == target_version:
                    target = row
                    break
            if target is None:
                raise HTTPException(status_code=404, detail=f"Model version '{target_version}' not found")
        else:
            for row in rows:
                if not row.is_active:
                    target = row
                    break
            if target is None:
                raise HTTPException(
                    status_code=409, detail="No previous inactive model version to roll back to"
                )

        try:
            await session.execute(update(ModelVersion).values(is_active=False))
            target.is_active = True
            await session.commit()
            await session.refresh(target)
        except Exception:
            await session.rollback()
            raise

        detector.reload_model(target.onnx_path)
        resp = ModelVersionResponse.model_validate(target)
        self._cached_active = resp
        logger.warning(
            "Model rollback executed: active version is now %s (%s)",
            target.version,
            target.onnx_path,
        )
        return resp

    @staticmethod
    def _select_preferred_version(versions: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Pick Production stage first, else Staging, else highest version integer."""
        if not versions:
            return None

        for stage in ("Production", "Staging"):
            staged = [v for v in versions if v.get("current_stage") == stage]
            if staged:
                return max(staged, key=lambda v: int(v.get("version", 0)))

        return max(versions, key=lambda v: int(v.get("version", 0)))

    def _to_response(self, raw: dict[str, Any]) -> ModelVersionResponse:
        ts_ms = raw.get("creation_timestamp")
        registered_at = (
            datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)
            if isinstance(ts_ms, (int, float))
            else datetime.now(UTC)
        )
        source = raw.get("source") or settings.DETECTOR_ONNX_PATH
        version_str = f"v{raw.get('version', '1')}"
        return ModelVersionResponse(
            model_name=raw.get("name", self.model_name),
            version=version_str,
            mlflow_run_id=raw.get("run_id"),
            onnx_path=str(source),
            registered_at=registered_at,
            is_active=True,
        )

    def _local_fallback(self) -> ModelVersionResponse:
        if self._cached_active is not None:
            return self._cached_active

        return ModelVersionResponse(
            model_name=self.model_name,
            version=DEFAULT_MODEL_VERSION,
            mlflow_run_id="local_fallback",
            onnx_path=settings.DETECTOR_ONNX_PATH,
            registered_at=datetime.now(UTC),
            is_active=True,
        )


model_registry_client = ModelRegistryClient()
