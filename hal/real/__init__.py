"""Real Hardware Abstraction Layer implementation for embedded hardware (e.g. Jetson Orin Nano)."""

from hal.real.actuators import (
    LoggedSprayDecision,
    RealDriveActuator,
    RealEStop,
    RealSprayActuator,
)
from hal.real.sensors import (
    RealCameraSensor,
    RealIMUSensor,
    RealWheelOdometrySensor,
)

__all__ = [
    "LoggedSprayDecision",
    "RealCameraSensor",
    "RealDriveActuator",
    "RealEStop",
    "RealIMUSensor",
    "RealSprayActuator",
    "RealWheelOdometrySensor",
]
