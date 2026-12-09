"""
Externalized runtime threshold configuration for Edge Weed.

Allows field operators or deployment configs to adjust gating and terrain
thresholds via ``config/thresholds.json`` or ``PUT /api/config/thresholds``
without modifying code or redeploying containers.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

from pydantic import BaseModel, Field

from backend.app.core.config import settings
from backend.app.core.persistence import atomic_write_json

logger = logging.getLogger("backend.core.runtime_config")


class ThresholdConfig(BaseModel):
    """Pydantic-validated gating, terrain, and adaptation budget thresholds."""

    novelty_cosine_threshold: float = Field(default=settings.NOVELTY_COSINE_THRESHOLD, ge=0.0, le=1.0)
    temporal_consistency_frames: int = Field(default=settings.TEMPORAL_CONSISTENCY_FRAMES, ge=3, le=60)
    terrain_tilt_threshold_deg: float = Field(default=settings.TERRAIN_TILT_THRESHOLD_DEG, gt=0.0, le=45.0)
    wheel_slip_threshold_pct: float = Field(default=settings.WHEEL_SLIP_THRESHOLD_PCT, gt=0.0, le=100.0)
    slow_injection_memory_budget_mb: float = Field(
        default=settings.SLOW_INJECTION_MEMORY_BUDGET_MB, ge=0.0, le=8192.0
    )


class RuntimeConfigManager:
    """Thread-safe hot-reloadable configuration manager backed by JSON file."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        env_path = os.getenv("RUNTIME_CONFIG_PATH", "config/thresholds.json")
        self._path = Path(config_path or env_path)
        self._lock = threading.Lock()
        self._thresholds = ThresholdConfig()
        self.reload()

    @property
    def config_path(self) -> Path:
        return self._path

    def get_thresholds(self) -> ThresholdConfig:
        """Return a snapshot of the active runtime thresholds."""
        with self._lock:
            return self._thresholds.model_copy()

    def reload(self) -> ThresholdConfig:
        """Load thresholds from external config file if present, else defaults."""
        with self._lock:
            if self._path.exists():
                try:
                    raw = json.loads(self._path.read_text(encoding="utf-8"))
                    self._thresholds = ThresholdConfig.model_validate(raw)
                    logger.info("Loaded externalized runtime thresholds from %s", self._path)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Invalid runtime config %s (%s); keeping active defaults.", self._path, exc
                    )
            return self._thresholds.model_copy()

    def update_thresholds(self, updated: ThresholdConfig, persist: bool = True) -> ThresholdConfig:
        """Validate, apply immediately in memory, and optionally persist atomically."""
        with self._lock:
            self._thresholds = updated.model_copy()
            if persist:
                atomic_write_json(self._path, updated.model_dump())
            logger.info("Runtime thresholds updated: %s", updated.model_dump())
            return self._thresholds.model_copy()


runtime_config = RuntimeConfigManager()
