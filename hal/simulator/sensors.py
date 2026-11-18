import math
import time

import numpy as np

from hal.interfaces import (
    CameraSensor,
    FrameData,
    IMUData,
    IMUSensor,
    OdometryData,
    WheelOdometrySensor,
)
from hal.simulator.terrain import TerrainModel


class SimulatedCameraSensor(CameraSensor):
    """
    Simulated RGB Camera generating synthetic agricultural field frames.
    Produces deterministic soil patterns with green weed foliage clusters.
    """

    def __init__(
        self, width: int = 640, height: int = 480, fps: float = 30.0, seed: int = 42
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_id = 0
        self.rng = np.random.RandomState(seed)
        self._start_time = time.time()

    def read_frame(self) -> FrameData | None:
        """Generate the next synthetic RGB frame."""
        self.frame_id += 1
        current_time = self._start_time + (self.frame_id / self.fps)

        # Baseline soil background (dark warm brownish-green soil texture)
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:, :, 0] = self.rng.randint(
            40, 60, size=(self.height, self.width), dtype=np.uint8
        )  # R
        frame[:, :, 1] = self.rng.randint(
            50, 75, size=(self.height, self.width), dtype=np.uint8
        )  # G
        frame[:, :, 2] = self.rng.randint(
            30, 45, size=(self.height, self.width), dtype=np.uint8
        )  # B

        # Draw furrow lines (vertical-ish perspective)
        for x_furrow in range(50, self.width, 140):
            frame[:, max(0, x_furrow - 8) : min(self.width, x_furrow + 8), :] = (
                frame[:, max(0, x_furrow - 8) : min(self.width, x_furrow + 8), :] // 2
            )

        # Periodically place a synthetic green weed patch
        if self.frame_id % 3 == 0:
            cx, cy = 320 + int(40 * math.sin(self.frame_id * 0.2)), 240 + int(
                30 * math.cos(self.frame_id * 0.15)
            )
            radius = 35
            y_indices, x_indices = np.ogrid[: self.height, : self.width]
            dist_from_center = (x_indices - cx) ** 2 + (y_indices - cy) ** 2
            mask = dist_from_center <= radius**2
            frame[mask, 0] = 30  # R low
            frame[mask, 1] = 160  # G high foliage green
            frame[mask, 2] = 40  # B low

        return FrameData(
            timestamp=current_time,
            frame_id=self.frame_id,
            data=frame,
            width=self.width,
            height=self.height,
        )


class SimulatedIMUSensor(IMUSensor):
    """
    Simulated IMU providing roll, pitch, composite tilt, and dead-reckoned heading.
    Applies real-time terrain perturbations based on active terrain profile.
    """

    def __init__(self, terrain_model: TerrainModel, seed: int = 42) -> None:
        self.terrain_model = terrain_model
        self.heading_deg = 0.0
        self._sim_time = 0.0
        self.rng = np.random.RandomState(seed)

    def update(self, dt: float, yaw_rate_deg_s: float = 0.0) -> None:
        """Advance internal IMU simulation state."""
        self._sim_time += dt
        self.heading_deg = (self.heading_deg + yaw_rate_deg_s * dt) % 360.0

    def read_imu(self) -> IMUData:
        """Fetch current pitch, roll, composite tilt, and heading."""
        pert = self.terrain_model.sample_perturbation(self._sim_time)
        pitch = pert.pitch_perturbation_deg
        roll = pert.roll_perturbation_deg
        tilt = math.sqrt(pitch**2 + roll**2)

        return IMUData(
            timestamp=time.time(),
            pitch_deg=round(pitch, 2),
            roll_deg=round(roll, 2),
            tilt_deg=round(tilt, 2),
            heading_deg=round(self.heading_deg, 2),
        )


class SimulatedWheelOdometrySensor(WheelOdometrySensor):
    """
    Simulated 4-wheel independent odometry sensor.
    Models traction loss (wheel slip) and dead-reckons position (x, y)
    solely from odometry integration and heading (no GNSS/GPS).
    """

    WHEEL_KEYS = ("front_left", "front_right", "rear_left", "rear_right")

    def __init__(
        self, terrain_model: TerrainModel, imu: SimulatedIMUSensor, seed: int = 42
    ) -> None:
        self.terrain_model = terrain_model
        self.imu = imu
        self.rng = np.random.RandomState(seed)

        self.pos_x = 0.0  # meters
        self.pos_y = 0.0  # meters
        self.commanded_speeds: dict[str, float] = {k: 0.0 for k in self.WHEEL_KEYS}
        self.observed_speeds: dict[str, float] = {k: 0.0 for k in self.WHEEL_KEYS}
        self.wheel_slip_pct = 0.0
        self._last_time = time.time()
        self._sim_time = 0.0

    def set_commanded_speeds(self, speeds: dict[str, float]) -> None:
        """Update commanded speeds received from DriveActuator."""
        for k in self.WHEEL_KEYS:
            if k in speeds:
                self.commanded_speeds[k] = float(speeds[k])

    def update(self, dt: float) -> None:
        """
        Advance odometry physics by dt seconds.
        Calculates observed wheel speeds with terrain slip and dead-reckons (x, y).
        """
        self._sim_time += dt
        pert = self.terrain_model.sample_perturbation(self._sim_time)

        # Calculate observed speeds per wheel
        total_cmd = 0.0
        total_obs = 0.0

        for idx, wheel in enumerate(self.WHEEL_KEYS):
            cmd_v = self.commanded_speeds[wheel]
            total_cmd += abs(cmd_v)

            if abs(cmd_v) < 1e-4:
                obs_v = 0.0
            else:
                # Per-wheel slip variance
                wheel_noise = self.rng.normal(0.0, pert.slip_variation)
                wheel_slip = np.clip(pert.slip_ratio_base + wheel_noise, 0.0, 0.95)
                obs_v = cmd_v * (1.0 - wheel_slip)

            self.observed_speeds[wheel] = float(obs_v)
            total_obs += abs(obs_v)

        # Average commanded vs observed forward velocity
        avg_cmd = total_cmd / 4.0
        avg_obs = total_obs / 4.0

        # Calculate wheel slip percentage
        if avg_cmd > 1e-3:
            self.wheel_slip_pct = float(
                np.clip(((avg_cmd - avg_obs) / avg_cmd) * 100.0, 0.0, 100.0)
            )
        else:
            self.wheel_slip_pct = 0.0

        # Dead-reckoning integration along current heading angle (No GNSS/GPS)
        heading_rad = math.radians(self.imu.heading_deg)
        dist = avg_obs * dt
        self.pos_x += dist * math.cos(heading_rad)
        self.pos_y += dist * math.sin(heading_rad)

    def read_odometry(self) -> OdometryData:
        """Fetch current per-wheel speeds, slip percentage, and dead-reckoned position."""
        return OdometryData(
            timestamp=time.time(),
            commanded_speeds=dict(self.commanded_speeds),
            observed_speeds=dict(self.observed_speeds),
            wheel_slip_pct=round(self.wheel_slip_pct, 2),
            pos_x=round(self.pos_x, 3),
            pos_y=round(self.pos_y, 3),
        )
