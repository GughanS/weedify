import logging
import math
import time

from backend.app.core.config import settings
from hal.interfaces import (
    CameraSensor,
    DriveActuator,
    EStop,
    IMUSensor,
    SprayActuator,
    WheelOdometrySensor,
)
from hal.real import (
    RealCameraSensor,
    RealDriveActuator,
    RealEStop,
    RealIMUSensor,
    RealSprayActuator,
    RealWheelOdometrySensor,
)
from hal.simulator import (
    HALSimulator,
    TerrainProfile,
)

logger = logging.getLogger("backend.services.hal_manager")


class HALManager:
    """
    Coordinates access to the Hardware Abstraction Layer.
    Selects between HALSimulator and Real HAL bindings based on SIMULATE_HARDWARE.
    """

    def __init__(self) -> None:
        self.simulate_hardware = settings.SIMULATE_HARDWARE
        self.status = "idle"  # idle | running | paused | e_stopped
        self.last_command = "none"
        self._sim_elapsed = 0.0

        if self.simulate_hardware:
            logger.info("Initializing HAL in SIMULATED mode.")
            self.sim = HALSimulator(profile=TerrainProfile.FLAT, seed=42)
            self.camera: CameraSensor = self.sim.camera
            self.imu: IMUSensor = self.sim.imu
            self.odometry: WheelOdometrySensor = self.sim.odometry
            self.drive: DriveActuator = self.sim.drive
            self.spray: SprayActuator = self.sim.spray
            self.estop: EStop = self.sim.estop
        else:
            logger.info("Initializing HAL in REAL hardware mode for NVIDIA Jetson.")
            self.sim = None
            self.estop: EStop = RealEStop()
            self.drive: DriveActuator = RealDriveActuator(estop=self.estop)
            self.camera: CameraSensor = RealCameraSensor()
            self.imu: IMUSensor = RealIMUSensor()
            self.odometry: WheelOdometrySensor = RealWheelOdometrySensor()
            self.spray: SprayActuator = RealSprayActuator()

    def set_terrain_profile(self, profile_name: str) -> bool:
        """Switch simulated terrain profile (flat | rutted | muddy)."""
        if not self.sim:
            return False
        profile = TerrainProfile(profile_name)
        self.sim.set_terrain_profile(profile)
        logger.info("Switched simulated terrain profile to %s", profile.value)
        return True

    def command_rover(
        self,
        command: str,
        reason: str | None = None,
        terrain_profile: str | None = None,
    ) -> bool:
        """
        Execute platform command (start, pause, e_stop, resume).
        Applies safety rules: stopped-and-safe on uncertainty or E-stop.
        """
        self.last_command = command
        logger.info("Command received: %s (reason: %s)", command, reason)

        if terrain_profile is not None:
            self.set_terrain_profile(terrain_profile)

        if command == "e_stop":
            self.status = "e_stopped"
            self.estop.trigger(reason=reason or "Operator E-Stop")
            self.drive.stop()
            return True

        elif command == "resume":
            if self.estop.is_triggered():
                self.estop.release()
            self.status = "idle"
            return True

        elif command == "start":
            if self.estop.is_triggered():
                logger.warning("Cannot start while E-Stop is active.")
                return False
            self.status = "running"
            if self.sim:
                self.sim.command_drive(forward_speed=1.0)
            return True

        elif command == "pause":
            self.status = "paused"
            self.drive.stop()
            return True

        return False

    def tick_simulation(self, dt: float = 0.1) -> None:
        """Advance simulator physics by dt seconds if in simulation mode."""
        if self.sim and self.status == "running":
            self._sim_elapsed += dt
            # Gentle field-row traversal curve so dead-reckoned map stays inside local plot
            yaw_rate = math.sin(self._sim_elapsed * 0.25) * 22.0 + 10.0
            self.sim.step(dt=dt, yaw_rate_deg_s=yaw_rate)
            self._last_tick = time.time()


hal_manager = HALManager()
