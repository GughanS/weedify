"""Simulated Hardware Abstraction Layer implementation."""

from hal.simulator.actuators import (
    LoggedSprayDecision,
    SimulatedDriveActuator,
    SimulatedEStop,
    SimulatedSprayActuator,
)
from hal.simulator.platform import HALSimulator
from hal.simulator.sensors import (
    SimulatedCameraSensor,
    SimulatedIMUSensor,
    SimulatedWheelOdometrySensor,
)
from hal.simulator.terrain import (
    TerrainModel,
    TerrainPerturbation,
    TerrainProfile,
)

__all__ = [
    "HALSimulator",
    "LoggedSprayDecision",
    "SimulatedCameraSensor",
    "SimulatedDriveActuator",
    "SimulatedEStop",
    "SimulatedIMUSensor",
    "SimulatedSprayActuator",
    "SimulatedWheelOdometrySensor",
    "TerrainModel",
    "TerrainPerturbation",
    "TerrainProfile",
]
