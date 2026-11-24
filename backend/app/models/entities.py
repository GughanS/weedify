from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base


class Rover(Base):
    """Rover platform entity."""

    __tablename__ = "rovers"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="idle", nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )

    telemetry_readings: Mapped[list["TelemetryReading"]] = relationship(
        "TelemetryReading", back_populates="rover", cascade="all, delete-orphan"
    )
    detections: Mapped[list["Detection"]] = relationship(
        "Detection", back_populates="rover", cascade="all, delete-orphan"
    )


class TelemetryReading(Base):
    """
    Historical dead-reckoned telemetry readings.
    Scope: purely odometry-derived position, no GPS/GNSS.
    """

    __tablename__ = "telemetry_readings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rover_id: Mapped[str] = mapped_column(String(64), ForeignKey("rovers.id"), index=True, nullable=False)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    pos_x: Mapped[float] = mapped_column(Float, nullable=False)
    pos_y: Mapped[float] = mapped_column(Float, nullable=False)
    heading_deg: Mapped[float] = mapped_column(Float, nullable=False)
    tilt_deg: Mapped[float] = mapped_column(Float, nullable=False)
    wheel_slip_pct: Mapped[float] = mapped_column(Float, nullable=False)
    terrain_gate_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    connectivity_status: Mapped[str] = mapped_column(String(32), default="online", nullable=False)

    rover: Mapped["Rover"] = relationship("Rover", back_populates="telemetry_readings")


class Detection(Base):
    """Perception detection bounding boxes and embeddings."""

    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rover_id: Mapped[str] = mapped_column(String(64), ForeignKey("rovers.id"), index=True, nullable=False)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    image_ref: Mapped[str] = mapped_column(String(256), nullable=False)
    class_label: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_w: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_h: Mapped[float] = mapped_column(Float, nullable=False)
    region_embedding_ref: Mapped[str | None] = mapped_column(String(256), nullable=True)
    source: Mapped[str] = mapped_column(String(64), default="student", nullable=False)

    rover: Mapped["Rover"] = relationship("Rover", back_populates="detections")


class ClassPrototype(Base):
    """Class prototypes cached for the fast adaptation path."""

    __tablename__ = "class_prototypes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    class_name: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    embedding_ref: Mapped[str] = mapped_column(String(256), nullable=False)
    confirmed_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )
    last_updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
        nullable=False,
    )


class AdaptationEvent(Base):
    """Audit log of field adaptation occurrences across fast/slow/TANO paths."""

    __tablename__ = "adaptation_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rover_id: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    class_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    update_path: Mapped[str] = mapped_column(
        String(64), nullable=False
    )  # fast_prototype | slow_injection | tano_fallback
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    peak_memory_delta_mb: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    confirmation_count_at_trigger: Mapped[int] = mapped_column(Integer, default=1, nullable=False)


class SprayDecision(Base):
    """
    Log of spray decisions.

    CRITICAL RESEARCH SCOPE BOUNDARY:
    'spray' in this table is a LOGGED DECISION, NOT an actuation.
    Per ethics section, physical actuation is disabled.
    """

    __tablename__ = "spray_decisions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rover_id: Mapped[str] = mapped_column(String(64), nullable=False)
    detection_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("detections.id"), nullable=True)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)  # spray | ignore
    confidence_at_decision: Mapped[float] = mapped_column(Float, nullable=False)
    terrain_gate_state: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    pos_x: Mapped[float] = mapped_column(Float, nullable=False)
    pos_y: Mapped[float] = mapped_column(Float, nullable=False)


class ModelVersion(Base):
    """Registered student model versions from MLflow."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    onnx_path: Mapped[str] = mapped_column(String(256), nullable=False)
    registered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
