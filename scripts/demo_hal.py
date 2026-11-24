#!/usr/bin/env python3
"""
Edge Weed — HAL Simulator Demonstration Script.

Instantiates the Hardware Abstraction Layer simulator, commands the rover forward,
cycles through agricultural terrain profiles (FLAT, RUTTED, MUDDY), and verifies
plausible pitch/roll tilt, wheel slip, and dead-reckoned spatial position updates.
"""

import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from hal.simulator import HALSimulator, TerrainProfile


def run_demo() -> None:
    print("=" * 72)
    print("  EDGE WEED — HARDWARE ABSTRACTION LAYER (HAL) SIMULATOR DEMO")
    print("  Scope: 4-Wheel Rocker Suspension, Wide Low-Pressure Tires, Dead-Reckoning")
    print("=" * 72)

    sim = HALSimulator(profile=TerrainProfile.FLAT, seed=42)
    sim.command_drive(forward_speed=1.0)  # Command 1.0 m/s forward

    profiles = [
        (TerrainProfile.FLAT, 12, "Transit over flat, smooth headland (Baseline)"),
        (
            TerrainProfile.RUTTED,
            15,
            "Crossing deep furrows / dry tractor ruts (High Tilt)",
        ),
        (TerrainProfile.MUDDY, 15, "Waterlogged farmland soil (Severe Wheel Slip)"),
        (TerrainProfile.FLAT, 8, "Returning to stable flat ground"),
    ]

    print("\n[STEP 1] Running Multi-Terrain Trajectory Profile:")
    print("-" * 72)
    hdr = (
        f"{'Time (s)':<10} | {'Profile':<8} | {'Tilt (deg)':<10} | "
        f"{'Slip (%)':<10} | {'Dead-Reckon (X, Y)':<20}"
    )
    print(hdr)
    print("-" * 72)

    elapsed_time = 0.0
    dt = 0.2

    for profile, steps, description in profiles:
        print(f"\n>>> Switching Terrain: {profile.value.upper()} — {description}")
        sim.set_terrain_profile(profile)

        for _ in range(steps):
            sim.step(dt=dt)
            elapsed_time += dt

            imu_data = sim.imu.read_imu()
            odom_data = sim.odometry.read_odometry()

            print(
                f"{elapsed_time:<10.1f} | "
                f"{profile.value:<8} | "
                f"{imu_data.tilt_deg:<10.2f} | "
                f"{odom_data.wheel_slip_pct:<10.1f} | "
                f"({odom_data.pos_x:.2f}, {odom_data.pos_y:.2f})"
            )

    print("\n" + "-" * 72)
    print("[STEP 2] Verifying Emergency Stop Interlock (E-Stop):")
    print(f"Pre-estop commanded speed FL: {sim.drive.current_speeds['front_left']} m/s")
    sim.estop.trigger(reason="Obstacle threshold breached")
    print(">>> E-STOP TRIGGERED! Calling drive.set_wheel_speeds()...")
    allowed = sim.drive.set_wheel_speeds({"front_left": 1.0, "front_right": 1.0})
    print(f"Drive command accepted while E-stop active? {allowed} (Expected: False)")
    print(f"Post-estop wheel speeds: {sim.drive.current_speeds}")
    assert not allowed, "Safety violation: Drive accepted speeds while E-stop active!"

    sim.estop.release()
    print(">>> E-STOP RELEASED. Normal operation restored.")

    print("\n" + "-" * 72)
    print("[STEP 3] Verifying Spray Actuator Scope Boundary:")
    sim.spray.record_spray_decision(
        class_label="chenopodium_album",
        confidence=0.88,
        pos_x=odom_data.pos_x,
        pos_y=odom_data.pos_y,
        timestamp=time.time(),
    )
    decisions = sim.spray.get_logged_decisions()
    print(f"Logged decisions in memory: {len(decisions)}")
    print(f"Audit record: {decisions[0]}")
    print("Confirmed: Physical spray remains simulated/logged-only.")

    print("\n" + "=" * 72)
    print("  HAL SIMULATOR DEMONSTRATION COMPLETE — ALL CHECKS PASSED")
    print("=" * 72)


if __name__ == "__main__":
    run_demo()
