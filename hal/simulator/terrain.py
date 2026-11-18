from dataclasses import dataclass
from enum import Enum

import numpy as np


class TerrainProfile(str, Enum):
    """
    Agricultural terrain profiles affecting platform tilt and wheel traction.
    Matches the paper's characterization of farmland conditions:
    - FLAT: Smooth field transit, minimal pitch/roll, high traction.
    - RUTTED: Mechanical chassis rocking over dried ruts/furrows, high pitch/roll tilt.
    - MUDDY: Waterlogged, seasonally saturated farmland; severe wheel slip on low-pressure tires.
    """

    FLAT = "flat"
    RUTTED = "rutted"
    MUDDY = "muddy"


@dataclass(frozen=True)
class TerrainPerturbation:
    """Instantaneous terrain perturbation values applied to sensors."""

    pitch_perturbation_deg: float
    roll_perturbation_deg: float
    slip_ratio_base: float  # Base slip ratio (0.0 to 1.0)
    slip_variation: float  # Per-wheel differential slip factor


class TerrainModel:
    """
    Generates deterministic or stochastic terrain perturbations
    governed by the active TerrainProfile.
    """

    def __init__(
        self, profile: TerrainProfile = TerrainProfile.FLAT, seed: int = 42
    ) -> None:
        self.profile = profile
        self.rng = np.random.RandomState(seed)

    def set_profile(self, profile: TerrainProfile) -> None:
        """Switch active terrain profile."""
        self.profile = profile

    def sample_perturbation(self, t: float) -> TerrainPerturbation:
        """
        Sample terrain perturbations at time t.
        Combines low-frequency spatial undulation with stochastic micro-roughness.
        """
        noise = self.rng.normal(0.0, 0.2, size=3)

        if self.profile == TerrainProfile.FLAT:
            # Flat terrain: mild undulations, minimal slip
            pitch = 0.8 * np.sin(0.5 * t) + noise[0] * 0.3
            roll = 0.6 * np.cos(0.4 * t) + noise[1] * 0.3
            base_slip = 0.02 + 0.01 * np.abs(noise[2])
            slip_diff = 0.005

        elif self.profile == TerrainProfile.RUTTED:
            # Rutted terrain: sharp pitch/roll rocker excursions (exceeding 15 deg)
            pitch = 12.0 * np.sin(1.8 * t) + 5.0 * np.sin(3.5 * t) + noise[0] * 2.0
            roll = 10.0 * np.cos(1.5 * t) + 4.5 * np.cos(2.8 * t) + noise[1] * 2.0
            base_slip = 0.08 + 0.04 * np.abs(noise[2])
            slip_diff = 0.04

        elif self.profile == TerrainProfile.MUDDY:
            # Muddy terrain: waterlogged soil, severe wheel slip (25% - 45%)
            pitch = 3.5 * np.sin(0.8 * t) + noise[0] * 0.8
            roll = 4.0 * np.cos(0.7 * t) + noise[1] * 0.8
            # Base slip intentionally crosses 25% threshold
            base_slip = 0.32 + 0.10 * np.sin(0.5 * t) + np.abs(noise[2]) * 0.05
            slip_diff = 0.08

        else:
            pitch, roll, base_slip, slip_diff = 0.0, 0.0, 0.02, 0.005

        return TerrainPerturbation(
            pitch_perturbation_deg=float(pitch),
            roll_perturbation_deg=float(roll),
            slip_ratio_base=float(np.clip(base_slip, 0.0, 0.95)),
            slip_variation=float(slip_diff),
        )
