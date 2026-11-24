import logging
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import settings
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

    def evaluate_terrain_gate(self, tilt_deg: float, wheel_slip_pct: float) -> tuple[bool, str | None]:
        """
        Evaluate terrain-aware gate criteria:
        Suppresses confirmation and spray when tilt or wheel slip exceeds configured threshold.
        """
        reasons = []
        is_active = False

        if tilt_deg >= settings.TERRAIN_TILT_THRESHOLD_DEG:
            is_active = True
            msg = (
                f"Instantaneous tilt ({tilt_deg:.1f}°) exceeds "
                f"safety threshold ({settings.TERRAIN_TILT_THRESHOLD_DEG:.1f}°)"
            )
            reasons.append(msg)

        if wheel_slip_pct >= settings.WHEEL_SLIP_THRESHOLD_PCT:
            is_active = True
            msg = (
                f"Wheel slip ({wheel_slip_pct:.1f}%) exceeds "
                f"traction threshold ({settings.WHEEL_SLIP_THRESHOLD_PCT:.1f}%)"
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
        hal_manager.tick_simulation(dt=0.1)

        imu_data = hal_manager.imu.read_imu()
        odom_data = hal_manager.odometry.read_odometry()

        gate_active, reason = self.evaluate_terrain_gate(
            tilt_deg=imu_data.tilt_deg,
            wheel_slip_pct=odom_data.wheel_slip_pct,
        )

        reading = {
            "rover_id": settings.ROVER_ID,
            "timestamp": time.time(),
            "pos_x": odom_data.pos_x,
            "pos_y": odom_data.pos_y,
            "heading_deg": imu_data.heading_deg,
            "tilt_deg": imu_data.tilt_deg,
            "wheel_slip_pct": odom_data.wheel_slip_pct,
            "terrain_gate_active": gate_active,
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
                # Ensure rover exists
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
