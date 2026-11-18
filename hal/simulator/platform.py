from hal.simulator.actuators import (
    SimulatedDriveActuator,
    SimulatedEStop,
    SimulatedSprayActuator,
)
from hal.simulator.sensors import (
    SimulatedCameraSensor,
    SimulatedIMUSensor,
    SimulatedWheelOdometrySensor,
)
from hal.simulator.terrain import TerrainModel, TerrainProfile


class HALSimulator:
    """
    Unified Hardware Abstraction Layer simulator coordinator.
    Synchronizes sensors, actuators, and terrain dynamics for the 4-wheel
    rocker-suspension chassis.
    """

    def __init__(
        self, profile: TerrainProfile = TerrainProfile.FLAT, seed: int = 42
    ) -> None:
        self.terrain_model = TerrainModel(profile=profile, seed=seed)
        self.camera = SimulatedCameraSensor(seed=seed)
        self.imu = SimulatedIMUSensor(terrain_model=self.terrain_model, seed=seed)
        self.odometry = SimulatedWheelOdometrySensor(
            terrain_model=self.terrain_model,
            imu=self.imu,
            seed=seed,
        )
        self.estop = SimulatedEStop()
        self.drive = SimulatedDriveActuator(estop=self.estop)
        self.spray = SimulatedSprayActuator()

    def set_terrain_profile(self, profile: TerrainProfile) -> None:
        """Switch active terrain profile (flat, rutted, muddy)."""
        self.terrain_model.set_profile(profile)

    def command_drive(
        self, forward_speed: float, turn_yaw_rate_deg_s: float = 0.0
    ) -> bool:
        """
        Command rover locomotion.
        Calculates differential wheel speeds for 4 independent drives.
        """
        # Skid/differential steering mapping for 4 independent wheels
        # Left wheels: front_left, rear_left; Right wheels: front_right, rear_right
        turn_offset = (turn_yaw_rate_deg_s / 360.0) * 0.5
        v_left = forward_speed - turn_offset
        v_right = forward_speed + turn_offset

        speeds = {
            "front_left": v_left,
            "rear_left": v_left,
            "front_right": v_right,
            "rear_right": v_right,
        }
        success = self.drive.set_wheel_speeds(speeds)
        if success:
            self.odometry.set_commanded_speeds(self.drive.current_speeds)
        return success

    def step(self, dt: float, yaw_rate_deg_s: float = 0.0) -> None:
        """Advance physical simulation step by dt seconds."""
        self.imu.update(dt=dt, yaw_rate_deg_s=yaw_rate_deg_s)
        self.odometry.set_commanded_speeds(self.drive.current_speeds)
        self.odometry.update(dt=dt)
