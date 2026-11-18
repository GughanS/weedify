from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import numpy as np


@dataclass(frozen=True)
class FrameData:
    """RGB frame and capture metadata from camera."""
    timestamp: float
    frame_id: int
    data: np.ndarray  # HxWxC uint8
    width: int
    height: int


@dataclass(frozen=True)
class IMUData:
    """Inertial measurement data."""
    timestamp: float
    pitch_deg: float
    roll_deg: float
    tilt_deg: float  # Composite pitch/roll tilt
    heading_deg: float  # Dead-reckoned yaw 0-360 deg


@dataclass(frozen=True)
class OdometryData:
    """
    Per-wheel commanded vs observed speed and dead-reckoned spatial position.
    4 independent wheels: front_left, front_right, rear_left, rear_right.
    """
    timestamp: float
    commanded_speeds: Dict[str, float]  # m/s
    observed_speeds: Dict[str, float]   # m/s
    wheel_slip_pct: float               # Instantaneous slip percentage
    pos_x: float                        # Odometry-derived local X (meters)
    pos_y: float                        # Odometry-derived local Y (meters)


class CameraSensor(ABC):
    """Camera sensor interface providing RGB image frames."""

    @abstractmethod
    def read_frame(self) -> Optional[FrameData]:
        """Fetch the next RGB frame or None if sensor unavailable."""
        pass


class IMUSensor(ABC):
    """IMU sensor interface providing tilt (pitch/roll) and heading."""

    @abstractmethod
    def read_imu(self) -> IMUData:
        """Fetch current pitch, roll, composite tilt, and heading."""
        pass


class WheelOdometrySensor(ABC):
    """
    Wheel odometry sensor interface measuring 4-wheel independent speeds,
    calculating slip ratio, and computing dead-reckoned platform coordinates.
    """

    @abstractmethod
    def read_odometry(self) -> OdometryData:
        """Fetch current per-wheel speeds, slip percentage, and dead-reckoned position."""
        pass


class DriveActuator(ABC):
    """
    Drive actuator interface controlling 4 independent wheel drives
    matching the rocker-suspension chassis.
    """

    @abstractmethod
    def set_wheel_speeds(self, speeds: Dict[str, float]) -> bool:
        """Command target speeds (m/s) per wheel: fl, fr, rl, rr."""
        pass

    @abstractmethod
    def stop(self) -> bool:
        """Command all 4 wheels to stop immediately."""
        pass


class SprayActuator(ABC):
    """
    Spray actuator interface.
    SCOPE BOUNDARY: Simulated and logged-only in this research phase in both
    hal/simulator/ and hal/real/. Never wires to real actuation hardware.
    """

    @abstractmethod
    def record_spray_decision(
        self,
        class_label: str,
        confidence: float,
        pos_x: float,
        pos_y: float,
        timestamp: float,
    ) -> bool:
        """Log spray decision into simulated actuator registry."""
        pass


class EStop(ABC):
    """Emergency Stop interface: halts drive immediately from any platform state."""

    @abstractmethod
    def trigger(self, reason: str = "Operator Triggered") -> bool:
        """Trigger emergency stop."""
        pass

    @abstractmethod
    def release(self) -> bool:
        """Release emergency stop after clearing safety conditions."""
        pass

    @abstractmethod
    def is_triggered(self) -> bool:
        """Check if E-stop is active."""
        pass

