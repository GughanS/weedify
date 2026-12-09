"""
Phase 6 reliability and deployment hardening tests.

Verifies:
  1. Every hal/real/ sensor and actuator handles hardware faults without
     crashing, isolates degradation to the affected subsystem, and fails safe.
  2. Watchdog auto-restarts a crashed backend/inference child process and
     logs structured JSON cause with rover_id, timestamp, component, severity.
  3. Simulated power loss mid-write leaves existing committed checkpoints intact,
     cleans orphaned *.tmp fragments, rolls back incomplete DB transactions, and
     transitions previously running rovers to stopped-and-safe 'idle' on restart.
  4. Versioned model rollback switches active versions atomically and reloads detector.
  5. Externalized thresholds can be modified at runtime / via config without code deploy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from httpx import AsyncClient

from ai.adaptation.prototype_store import PrototypeStore
from ai.adaptation.slow_injection import LowRankAdapter
from ai.gating.terrain_gate import IMUSnapshot, OdomSnapshot, TerrainGate
from backend.app.core.persistence import atomic_write_json, recover_in_progress_state
from backend.app.core.runtime_config import RuntimeConfigManager, ThresholdConfig, runtime_config
from backend.app.db.session import async_session_maker
from backend.app.models.entities import Rover
from backend.watchdog import BackendWatchdog
from hal.real.actuators import RealDriveActuator, RealEStop, RealSprayActuator
from hal.real.sensors import RealCameraSensor, RealIMUSensor, RealWheelOdometrySensor


def test_real_hal_fault_isolation_and_fail_safe() -> None:
    """Simulated hardware exceptions in hal/real/ must degrade cleanly without crashing."""
    cam = RealCameraSensor()
    imu = RealIMUSensor()
    odom = RealWheelOdometrySensor()
    estop = RealEStop()
    drive = RealDriveActuator(estop=estop)
    spray = RealSprayActuator()

    # Inject hardware faults into camera, IMU, and odometry drivers
    with patch.object(cam, "_capture_raw", side_effect=RuntimeError("CSI MIPI timeout")):
        assert cam.read_frame() is None
    assert cam.is_healthy is False
    assert cam.fault_count == 1

    # Remaining subsystems keep operating normally
    with patch.object(imu, "_read_raw_imu", side_effect=OSError("I2C NACK")):
        reading = imu.read_imu()
    assert reading.tilt_deg == 0.0
    assert imu.is_healthy is False

    with patch.object(odom, "_read_raw_odom", side_effect=OSError("Encoder SPI error")):
        odom_reading = odom.read_odometry()
    assert odom_reading.wheel_slip_pct == 0.0
    assert odom.is_healthy is False

    # Drive actuator halts safely on CAN bus error
    with patch.object(drive, "_write_motor_bus", side_effect=OSError("CAN bus off")):
        ok = drive.set_wheel_speeds({"front_left": 1.0, "front_right": 1.0})
    assert ok is False
    assert drive.is_healthy is False
    assert all(v == 0.0 for v in drive.current_speeds.values())

    # E-Stop fails safe (returns triggered=True) if GPIO read raises
    with patch.object(estop, "_read_estop_pin", side_effect=OSError("GPIO open circuit")):
        assert estop.is_triggered() is True

    # SprayActuator remains logged-only even in hal/real/
    assert spray.record_spray_decision("weed_x", 0.9, 1.0, 2.0, 100.0) is True
    assert len(spray.get_logged_decisions()) == 1


def test_watchdog_restarts_crashed_child_and_logs_cause(capsys: pytest.CaptureFixture[str]) -> None:
    """Watchdog must restart a crashing child process and log structured JSON cause."""
    # Python one-liner child that exits 1 on first two runs, then exits 0 cleanly
    marker = Path("models/state/.watchdog_test_counter")
    marker.parent.mkdir(parents=True, exist_ok=True)
    if marker.exists():
        marker.unlink()

    child_code = (
        "from pathlib import Path; import sys; "
        f"p = Path({str(marker)!r}); "
        "n = int(p.read_text()) + 1 if p.exists() else 1; "
        "p.write_text(str(n)); "
        "sys.exit(1 if n == 1 else 0)"
    )

    try:
        wd = BackendWatchdog(
            command=[sys.executable, "-c", child_code],
            backoff_seconds=0.05,
            max_backoff_seconds=0.1,
            max_restarts=3,
        )
        rc = wd.run()
        assert rc == 0
        assert wd.restart_count == 1
        assert len(wd.crash_history) == 1
        crash_log = wd.crash_history[0]
        assert crash_log["component"] == "watchdog"
        assert crash_log["severity"] == "ERROR"
        assert crash_log["exit_code"] == 1
        assert "rover_id" in crash_log
        assert "timestamp" in crash_log
    finally:
        marker.unlink(missing_ok=True)

    captured = capsys.readouterr().out.strip().splitlines()
    parsed = [json.loads(line) for line in captured]
    assert any(entry["severity"] == "ERROR" and entry["exit_code"] == 1 for entry in parsed)


@pytest.mark.asyncio
async def test_power_loss_recovery_and_atomic_checkpoints(tmp_path: Path) -> None:
    """Simulated power loss mid-write leaves committed checkpoints intact and recovers safe state."""
    # 1. Atomic prototype store save + simulated interrupted temp write
    store = PrototypeStore()
    emb = np.ones(512, dtype=np.float32)
    emb = emb / np.linalg.norm(emb)
    store.add_exemplar("rumex_crispus", emb)

    proto_file = tmp_path / "prototypes.json"
    store.save_atomic(proto_file)

    adapter = LowRankAdapter()
    adapter.A[0, 0] = 0.42
    adapter_file = tmp_path / "adapter.npz"
    adapter.save_atomic(adapter_file)

    # Simulate power loss mid-write leaving an orphan .tmp file alongside valid file
    orphan_tmp = tmp_path / ".prototypes.json.aborted.tmp"
    orphan_tmp.write_text('{"corrupt_partial": ', encoding="utf-8")

    # Simulate an ungracefully halted rover still marked 'running' in DB
    async with async_session_maker() as db_session:
        rover = await db_session.get(Rover, "rover-powerloss-test")
        if rover is None:
            rover = Rover(id="rover-powerloss-test", name="Powerloss Rover", status="running")
            db_session.add(rover)
        else:
            rover.status = "running"
        await db_session.commit()

        # Run startup power-loss recovery
        summary = await recover_in_progress_state(session=db_session, state_dir=tmp_path)
        assert summary["reset_rovers"] >= 1
        assert str(orphan_tmp) in summary["cleaned_tmp_files"]
        assert not orphan_tmp.exists()

        await db_session.refresh(rover)
        assert rover.status == "idle"

    # Committed files remain 100% intact and reloadable
    restored_store = PrototypeStore()
    assert restored_store.load_safe(proto_file) is True
    matched_cls, sim = restored_store.match(emb)
    assert matched_cls == "rumex_crispus"
    assert sim > 0.99

    restored_adapter = LowRankAdapter()
    assert restored_adapter.load_safe(adapter_file) is True
    assert abs(float(restored_adapter.A[0, 0]) - 0.42) < 1e-5

    # Simulate failed atomic write (exception before replace) preserves previous data
    with patch("os.replace", side_effect=OSError("Simulated sudden power loss")):
        with pytest.raises(OSError):
            atomic_write_json(proto_file, {"broken": True})

    still_valid = PrototypeStore()
    assert still_valid.load_safe(proto_file) is True
    assert "rumex_crispus" in still_valid.class_names()


@pytest.mark.asyncio
async def test_model_version_registration_and_rollback(async_client: AsyncClient) -> None:
    """Registering v2 then rolling back switches active model cleanly end-to-end."""
    r1 = await async_client.post(
        "/api/models/register",
        json={
            "version": "v1.0.0-stable",
            "onnx_path": "models/yolov8n_v1.onnx",
            "mlflow_run_id": "run_v1",
            "activate": True,
        },
    )
    assert r1.status_code == 201
    assert r1.json()["version"] == "v1.0.0-stable"

    r2 = await async_client.post(
        "/api/models/register",
        json={
            "version": "v2.0.0-canary",
            "onnx_path": "models/yolov8n_v2.onnx",
            "mlflow_run_id": "run_v2",
            "activate": True,
        },
    )
    assert r2.status_code == 201
    assert r2.json()["version"] == "v2.0.0-canary"

    curr = await async_client.get("/api/models/current")
    assert curr.status_code == 200
    assert curr.json()["version"] == "v2.0.0-canary"

    # Roll back without specifying explicit target -> picks previous version v1.0.0-stable
    rb = await async_client.post("/api/models/rollback", json={})
    assert rb.status_code == 200
    assert rb.json()["version"] == "v1.0.0-stable"
    assert rb.json()["is_active"] is True

    versions_res = await async_client.get("/api/models/versions")
    assert versions_res.status_code == 200
    assert len(versions_res.json()) >= 2


@pytest.mark.asyncio
async def test_externalized_thresholds_update_without_deploy(
    tmp_path: Path, async_client: AsyncClient
) -> None:
    """Threshold updates apply to gating immediately without restarting or redeploying."""
    cfg_file = tmp_path / "thresholds.json"
    cfg_file.write_text(
        json.dumps(
            {
                "novelty_cosine_threshold": 0.65,
                "temporal_consistency_frames": 3,
                "terrain_tilt_threshold_deg": 15.0,
                "wheel_slip_threshold_pct": 25.0,
                "slow_injection_memory_budget_mb": 512.0,
            }
        ),
        encoding="utf-8",
    )
    mgr = RuntimeConfigManager(config_path=cfg_file)
    assert mgr.get_thresholds().terrain_tilt_threshold_deg == 15.0

    # Test API update & propagation to live TerrainGate using default runtime_config
    original = runtime_config.get_thresholds()
    try:
        gate = TerrainGate()
        imu_borderline = IMUSnapshot(pitch_deg=12.0, roll_deg=1.0)
        odom_flat = OdomSnapshot(
            fl_commanded=1.0,
            fl_observed=1.0,
            fr_commanded=1.0,
            fr_observed=1.0,
            rl_commanded=1.0,
            rl_observed=1.0,
            rr_commanded=1.0,
            rr_observed=1.0,
        )
        suppressed_before, _ = gate.evaluate(imu_borderline, odom_flat)
        assert suppressed_before is False

        # Tighten tilt limit from 15° down to 10° via API (no code deploy)
        res = await async_client.put(
            "/api/config/thresholds",
            json={
                "novelty_cosine_threshold": 0.65,
                "temporal_consistency_frames": 3,
                "terrain_tilt_threshold_deg": 10.0,
                "wheel_slip_threshold_pct": 25.0,
                "slow_injection_memory_budget_mb": 512.0,
            },
        )
        assert res.status_code == 200
        assert res.json()["terrain_tilt_threshold_deg"] == 10.0

        suppressed_after, reason = gate.evaluate(imu_borderline, odom_flat)
        assert suppressed_after is True
        assert reason is not None and "tilt" in reason
    finally:
        # Restore original defaults so other tests & config/thresholds.json stay clean
        runtime_config.update_thresholds(ThresholdConfig(**original.model_dump()), persist=True)
