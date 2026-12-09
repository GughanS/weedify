from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TelemetryReadingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    rover_id: str
    timestamp: float
    pos_x: float
    pos_y: float
    heading_deg: float
    tilt_deg: float
    wheel_slip_pct: float
    terrain_gate_active: bool
    connectivity_status: str


class TelemetryHistoryQuery(BaseModel):
    limit: int = Field(default=50, ge=1, le=500, description="Page limit")
    offset: int = Field(default=0, ge=0, description="Page offset")
    rover_id: str | None = Field(default=None, description="Optional filter by rover ID")


class TerrainStateResponse(BaseModel):
    tilt_deg: float = Field(..., description="Current composite pitch/roll tilt in degrees")
    wheel_slip_pct: float = Field(..., description="Current wheel slip percentage")
    terrain_gate_active: bool = Field(..., description="Whether terrain gate is suppressing decisions")
    suppression_reason: str | None = Field(default=None, description="Explanation when gate is active")


class DetectionCreate(BaseModel):
    rover_id: str = Field(..., min_length=1, max_length=64)
    image_ref: str = Field(..., min_length=1, max_length=256)
    class_label: str = Field(..., min_length=1, max_length=128)
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_x: float = Field(..., ge=0.0, le=1.0, description="Normalized bounding box top-left X")
    bbox_y: float = Field(..., ge=0.0, le=1.0, description="Normalized bounding box top-left Y")
    bbox_w: float = Field(..., gt=0.0, le=1.0, description="Normalized bounding box width")
    bbox_h: float = Field(..., gt=0.0, le=1.0, description="Normalized bounding box height")
    region_embedding_ref: str | None = Field(default=None, max_length=256)
    source: Literal["student", "fast_prototype", "slow_injection", "teacher"] = Field(default="student")


class DetectionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    rover_id: str
    timestamp: float
    image_ref: str
    class_label: str
    confidence: float
    bbox_x: float
    bbox_y: float
    bbox_w: float
    bbox_h: float
    region_embedding_ref: str | None = None
    source: str


class AdaptationConfirmRequest(BaseModel):
    detection_id: int = Field(..., gt=0, description="ID of flagged novel detection to adapt on")
    action: Literal["confirm", "reject"] = Field(..., description="Operator decision")
    corrected_class_label: str | None = Field(
        default=None, max_length=128, description="Class label confirmed by operator"
    )


class AdaptationEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    rover_id: str
    timestamp: float
    class_name: str
    update_path: Literal["fast_prototype", "slow_injection", "tano_fallback"]
    latency_ms: float
    peak_memory_delta_mb: float
    confirmation_count_at_trigger: int


class RoverCommandRequest(BaseModel):
    command: Literal["start", "pause", "e_stop", "resume"] = Field(
        ..., description="Command to issue to rover platform"
    )
    reason: str | None = Field(default=None, max_length=256)
    terrain_profile: Literal["flat", "rutted", "muddy"] | None = Field(
        default=None, description="Optional simulated terrain profile switch"
    )


class RoverStatusResponse(BaseModel):
    rover_id: str
    status: str
    active_profile: str
    last_command: str
    timestamp: float


class SprayDecisionCreate(BaseModel):
    rover_id: str = Field(..., min_length=1, max_length=64)
    detection_id: int | None = Field(default=None, gt=0)
    decision: Literal["spray", "ignore"] = Field(..., description="Logged spray decision (simulated-only)")
    confidence_at_decision: float = Field(..., ge=0.0, le=1.0)
    terrain_gate_state: bool = Field(default=False)
    pos_x: float = Field(...)
    pos_y: float = Field(...)


class SprayDecisionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    rover_id: str
    detection_id: int | None
    timestamp: float
    decision: str
    confidence_at_decision: float
    terrain_gate_state: bool
    pos_x: float
    pos_y: float


class SprayReportResponse(BaseModel):
    total_decisions: int
    spray_count: int
    ignore_count: int
    terrain_suppressed_count: int
    average_confidence: float


class ModelVersionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    model_name: str
    version: str
    mlflow_run_id: str | None = None
    onnx_path: str
    registered_at: datetime
    is_active: bool
