import logging
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import settings
from backend.app.core.metrics import (
    MQTT_CONNECTED,
    TELEMETRY_LOOP_HZ,
    TERRAIN_GATE_ACTIVE,
    TERRAIN_GATE_SUPPRESSIONS_TOTAL,
    TILT_DEGREES,
    WHEEL_SLIP_PCT,
)
from backend.app.core.runtime_config import runtime_config
from backend.app.models.entities import Rover, TelemetryReading
from backend.app.schemas.domain import TerrainStateResponse
from backend.app.services.hal_manager import hal_manager
from backend.app.services.mqtt_service import mqtt_service
from backend.app.services.websocket_manager import websocket_manager

logger = logging.getLogger("backend.services.telemetry")


class TelemetryService:
    """Telemetry collection, terrain-gate evaluation, and streaming service."""

    def __init__(self) -> None:
        self.last_reading: dict[str, Any] | None = None
        self._last_sample_ts: float | None = None
        self._last_gate_active: bool = False

    def evaluate_terrain_gate(self, tilt_deg: float, wheel_slip_pct: float) -> tuple[bool, str | None]:
        """
        Evaluate terrain-aware gate criteria:
        Suppresses confirmation and spray when tilt or wheel slip exceeds configured threshold.
        """
        cfg = runtime_config.get_thresholds()
        reasons = []
        is_active = False

        if tilt_deg >= cfg.terrain_tilt_threshold_deg:
            is_active = True
            msg = (
                f"Instantaneous tilt ({tilt_deg:.1f}°) exceeds "
                f"safety threshold ({cfg.terrain_tilt_threshold_deg:.1f}°)"
            )
            reasons.append(msg)

        if wheel_slip_pct >= cfg.wheel_slip_threshold_pct:
            is_active = True
            msg = (
                f"Wheel slip ({wheel_slip_pct:.1f}%) exceeds "
                f"traction threshold ({cfg.wheel_slip_threshold_pct:.1f}%)"
            )
            reasons.append(msg)

        reason = " & ".join(reasons) if reasons else None
        return is_active, reason

    def get_current_terrain_state(self) -> TerrainStateResponse:
        """Fetch current terrain state directly from HAL sensors."""
        imu_data = hal_manager.imu.read_imu()
        odom_data = hal_manager.odometry.read_odometry()

        gate_active, reason = self.evaluate_terrain_gate(
            tilt_deg=imu_data.tilt_deg,
            wheel_slip_pct=odom_data.wheel_slip_pct,
        )

        return TerrainStateResponse(
            tilt_deg=imu_data.tilt_deg,
            wheel_slip_pct=odom_data.wheel_slip_pct,
            terrain_gate_active=gate_active,
            suppression_reason=reason,
        )

    def sample_live_telemetry(self) -> dict[str, Any]:
        """Sample latest physical sensor data from HAL and advance simulation step."""
        now = time.perf_counter()
        if self._last_sample_ts is not None:
            dt_measured = now - self._last_sample_ts
            if dt_measured > 0:
                TELEMETRY_LOOP_HZ.set(round(min(100.0, 1.0 / dt_measured), 2))
        self._last_sample_ts = now

        hal_manager.tick_simulation(dt=0.1)

        imu_data = hal_manager.imu.read_imu()
        odom_data = hal_manager.odometry.read_odometry()

        gate_active, reason = self.evaluate_terrain_gate(
            tilt_deg=imu_data.tilt_deg,
            wheel_slip_pct=odom_data.wheel_slip_pct,
        )

        # Update Prometheus gauges
        WHEEL_SLIP_PCT.set(odom_data.wheel_slip_pct)
        TILT_DEGREES.labels(axis="pitch").set(imu_data.pitch_deg)
        TILT_DEGREES.labels(axis="roll").set(imu_data.roll_deg)
        TILT_DEGREES.labels(axis="composite").set(imu_data.tilt_deg)
        TERRAIN_GATE_ACTIVE.set(1.0 if gate_active else 0.0)
        MQTT_CONNECTED.set(1.0 if mqtt_service.is_connected else 0.0)

        if gate_active and not self._last_gate_active:
            cfg = runtime_config.get_thresholds()
            supp_label = "slip" if odom_data.wheel_slip_pct >= cfg.wheel_slip_threshold_pct else "tilt"
            TERRAIN_GATE_SUPPRESSIONS_TOTAL.labels(reason=supp_label).inc()
        self._last_gate_active = gate_active

        terrain_profile = hal_manager.sim.terrain_model.profile.value if hal_manager.sim else "flat"

        reading = {
            "rover_id": settings.ROVER_ID,
            "timestamp": time.time(),
            "pos_x": odom_data.pos_x,
            "pos_y": odom_data.pos_y,
            "heading_deg": imu_data.heading_deg,
            "pitch_deg": imu_data.pitch_deg,
            "roll_deg": imu_data.roll_deg,
            "tilt_deg": imu_data.tilt_deg,
            "wheel_slip_pct": odom_data.wheel_slip_pct,
            "terrain_profile": terrain_profile,
            "terrain_gate_active": gate_active,
            "terrain_gate_suppressed": gate_active,
            "estop_active": hal_manager.estop.is_triggered(),
            "rover_status": hal_manager.status,
            "battery_pct": 94,
            "connectivity_status": ("online" if mqtt_service.is_connected else "local_only"),
            "suppression_reason": reason,
        }
        self.last_reading = reading
        return reading

    async def step_and_broadcast(self, db_session: AsyncSession | None = None) -> dict[str, Any]:
        """Perform one telemetry step, record to DB, publish to MQTT, and broadcast to WebSocket."""
        data = self.sample_live_telemetry()

        # Broadcast to WebSocket subscribers
        await websocket_manager.broadcast_telemetry(data)

        # Publish to authenticated MQTT broker
        mqtt_service.publish_telemetry(data)

        # Persist to database if session provided
        if db_session:
            try:
                rover = await db_session.get(Rover, data["rover_id"])
                if not rover:
                    rover = Rover(
                        id=data["rover_id"],
                        name=f"Edge Weed {data['rover_id'].capitalize()}",
                        status=hal_manager.status,
                    )
                    db_session.add(rover)

                db_reading = TelemetryReading(
                    rover_id=data["rover_id"],
                    timestamp=data["timestamp"],
                    pos_x=data["pos_x"],
                    pos_y=data["pos_y"],
                    heading_deg=data["heading_deg"],
                    tilt_deg=data["tilt_deg"],
                    wheel_slip_pct=data["wheel_slip_pct"],
                    terrain_gate_active=data["terrain_gate_active"],
                    connectivity_status=data["connectivity_status"],
                )
                db_session.add(db_reading)
                await db_session.commit()
            except Exception as e:  # noqa: BLE001
                await db_session.rollback()
                logger.error("Failed to persist telemetry to DB: %s", str(e))

        return data

    async def get_history(
        self,
        session: AsyncSession,
        limit: int = 50,
        offset: int = 0,
        rover_id: str | None = None,
    ):
        """Retrieve paginated telemetry history."""
        stmt = (
            select(TelemetryReading).order_by(TelemetryReading.timestamp.desc()).offset(offset).limit(limit)
        )
        if rover_id:
            stmt = stmt.where(TelemetryReading.rover_id == rover_id)

        result = await session.execute(stmt)
        return result.scalars().all()


telemetry_service = TelemetryService()
