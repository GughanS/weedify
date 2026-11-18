import math

import numpy as np

from hal.simulator import (
    HALSimulator,
    LoggedSprayDecision,
    SimulatedCameraSensor,
    SimulatedDriveActuator,
    SimulatedEStop,
    SimulatedIMUSensor,
    SimulatedSprayActuator,
    SimulatedWheelOdometrySensor,
    TerrainModel,
    TerrainProfile,
)


def test_terrain_profiles_deterministic():
    """Verify deterministic and plausible perturbations for flat, rutted, and muddy profiles."""
    model_flat = TerrainModel(profile=TerrainProfile.FLAT, seed=42)
    model_rutted = TerrainModel(profile=TerrainProfile.RUTTED, seed=42)
    model_muddy = TerrainModel(profile=TerrainProfile.MUDDY, seed=42)

    # Sample across 10 time points
    flat_tilts = []
    rutted_tilts = []
    muddy_slips = []
    flat_slips = []

    for t in np.linspace(0.1, 5.0, 20):
        p_flat = model_flat.sample_perturbation(t)
        p_rut = model_rutted.sample_perturbation(t)
        p_mud = model_muddy.sample_perturbation(t)

        tilt_flat = math.sqrt(
            p_flat.pitch_perturbation_deg**2 + p_flat.roll_perturbation_deg**2
        )
        tilt_rut = math.sqrt(
            p_rut.pitch_perturbation_deg**2 + p_rut.roll_perturbation_deg**2
        )

        flat_tilts.append(tilt_flat)
        rutted_tilts.append(tilt_rut)
        muddy_slips.append(p_mud.slip_ratio_base)
        flat_slips.append(p_flat.slip_ratio_base)

    avg_flat_tilt = float(np.mean(flat_tilts))
    avg_rutted_tilt = float(np.mean(rutted_tilts))
    avg_muddy_slip = float(np.mean(muddy_slips))
    avg_flat_slip = float(np.mean(flat_slips))

    # Rutted terrain must have substantially higher tilt than flat
    assert avg_rutted_tilt > avg_flat_tilt * 3.0
    # Rutted terrain should reach high tilt values (> 10 deg)
    assert max(rutted_tilts) > 10.0

    # Muddy terrain must have substantially higher slip than flat (> 25% on average)
    assert avg_muddy_slip > avg_flat_slip * 5.0
    assert avg_muddy_slip > 0.25


def test_camera_sensor_output():
    """Verify simulated camera generates RGB frame data with sequential IDs."""
    camera = SimulatedCameraSensor(width=640, height=480, fps=30.0, seed=42)
    frame1 = camera.read_frame()
    frame2 = camera.read_frame()

    assert frame1 is not None
    assert frame2 is not None
    assert frame1.frame_id == 1
    assert frame2.frame_id == 2
    assert frame1.width == 640
    assert frame1.height == 480
    assert frame1.data.shape == (480, 640, 3)
    assert frame1.data.dtype == np.uint8
    assert frame2.timestamp > frame1.timestamp


def test_imu_sensor_tilt_and_heading():
    """Verify IMU calculates tilt correctly and updates heading with yaw rate."""
    terrain = TerrainModel(profile=TerrainProfile.FLAT, seed=42)
    imu = SimulatedIMUSensor(terrain_model=terrain, seed=42)

    # Initial state
    imu_data = imu.read_imu()
    expected_tilt = round(math.sqrt(imu_data.pitch_deg**2 + imu_data.roll_deg**2), 2)
    assert abs(imu_data.tilt_deg - expected_tilt) <= 0.05
    assert imu_data.heading_deg == 0.0

    # Turn by 90 degrees/sec for 1 second
    imu.update(dt=1.0, yaw_rate_deg_s=90.0)
    imu_data_after = imu.read_imu()
    assert abs(imu_data_after.heading_deg - 90.0) < 0.1


def test_wheel_odometry_dead_reckoning():
    """
    Verify dead-reckoning position (x, y) updates purely from odometry and heading.
    Ensures NO GPS/GNSS is used.
    """
    terrain = TerrainModel(profile=TerrainProfile.FLAT, seed=42)
    imu = SimulatedIMUSensor(terrain_model=terrain, seed=42)
    odom = SimulatedWheelOdometrySensor(terrain_model=terrain, imu=imu, seed=42)

    # Command forward speed of 1.0 m/s across all 4 wheels
    speeds = {k: 1.0 for k in odom.WHEEL_KEYS}
    odom.set_commanded_speeds(speeds)

    # Advance 2 seconds with heading=0 deg (along positive X axis)
    for _ in range(20):
        odom.update(dt=0.1)

    data = odom.read_odometry()
    # In flat terrain, slip is minimal (~2-3%), so distance traveled should be close to 2.0 * (1 - 0.02) ~= 1.95m
    assert 1.8 < data.pos_x < 2.05
    assert abs(data.pos_y) < 0.05
    assert data.wheel_slip_pct < 10.0

    # Now turn heading to 90 degrees (along positive Y axis)
    imu.heading_deg = 90.0
    x_before = odom.pos_x

    # Advance 2 seconds along heading=90
    for _ in range(20):
        odom.update(dt=0.1)

    data_after = odom.read_odometry()
    # X should remain unchanged, Y should increase by ~1.95m
    assert abs(data_after.pos_x - x_before) < 0.05
    assert 1.8 < data_after.pos_y < 2.05


def test_estop_drive_lockout():
    """Verify E-stop immediately halts drive actuator and locks out new commands."""
    estop = SimulatedEStop()
    drive = SimulatedDriveActuator(estop=estop)

    assert not estop.is_triggered()
    speeds = {
        "front_left": 1.2,
        "front_right": 1.2,
        "rear_left": 1.2,
        "rear_right": 1.2,
    }
    success = drive.set_wheel_speeds(speeds)
    assert success is True
    assert drive.current_speeds["front_left"] == 1.2

    # Trigger E-stop
    estop.trigger(reason="Test Safety Condition")
    assert estop.is_triggered()

    # Attempt to command drive while E-stop is triggered
    new_speeds = {
        "front_left": 0.8,
        "front_right": 0.8,
        "rear_left": 0.8,
        "rear_right": 0.8,
    }
    success_blocked = drive.set_wheel_speeds(new_speeds)
    assert success_blocked is False
    # Wheel speeds must be forced to 0.0
    for v in drive.current_speeds.values():
        assert v == 0.0

    # Release E-stop
    estop.release()
    assert not estop.is_triggered()
    success_resumed = drive.set_wheel_speeds(new_speeds)
    assert success_resumed is True
    assert drive.current_speeds["front_left"] == 0.8


def test_spray_actuator_logging_scope_boundary():
    """
    Verify SprayActuator strictly logs spray decisions without physical actuation,
    preserving the ethical research scope boundary.
    """
    spray = SimulatedSprayActuator()
    assert len(spray.get_logged_decisions()) == 0

    success = spray.record_spray_decision(
        class_label="amaranthus_retroflexus",
        confidence=0.92,
        pos_x=12.4,
        pos_y=5.8,
        timestamp=100.5,
    )
    assert success is True

    decisions = spray.get_logged_decisions()
    assert len(decisions) == 1
    assert isinstance(decisions[0], LoggedSprayDecision)
    assert decisions[0].class_label == "amaranthus_retroflexus"
    assert decisions[0].confidence == 0.92
    assert decisions[0].pos_x == 12.4
    assert decisions[0].pos_y == 5.8
    assert decisions[0].timestamp == 100.5


def test_hal_simulator_integration_cycle():
    """Verify HALSimulator cycles terrain profiles and coordinates all subsystems."""
    sim = HALSimulator(profile=TerrainProfile.FLAT, seed=42)

    # Command forward motion
    assert sim.command_drive(forward_speed=1.0) is True

    # 1. FLAT pass: low tilt, low slip
    for _ in range(10):
        sim.step(dt=0.1)
    flat_imu = sim.imu.read_imu()
    flat_odom = sim.odometry.read_odometry()
    assert flat_imu.tilt_deg < 5.0
    assert flat_odom.wheel_slip_pct < 10.0

    # 2. RUTTED pass: high tilt excursions
    sim.set_terrain_profile(TerrainProfile.RUTTED)
    max_rut_tilt = 0.0
    for _ in range(25):
        sim.step(dt=0.1)
        max_rut_tilt = max(max_rut_tilt, sim.imu.read_imu().tilt_deg)
    assert max_rut_tilt > 12.0

    # 3. MUDDY pass: high wheel slip (> 25%)
    sim.set_terrain_profile(TerrainProfile.MUDDY)
    max_mud_slip = 0.0
    for _ in range(25):
        sim.step(dt=0.1)
        max_mud_slip = max(max_mud_slip, sim.odometry.read_odometry().wheel_slip_pct)
    assert max_mud_slip > 25.0

    # Check dead-reckoning position traveled
    final_odom = sim.odometry.read_odometry()
    assert final_odom.pos_x > 3.0
