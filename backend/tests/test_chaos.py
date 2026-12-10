"""
Phase 7 Repeatable Chaos Test Suite.

Covers every safety and reliability chaos requirement from SPEC.md Section C & E:
  1. Backend crash mid-request -> watchdog restarts & logs structured cause.
  2. MQTT disconnect mid-adaptation-event -> safe local operation, intact state.
  3. Simulated camera dropout mid-frame -> isolated degradation, zero crash.
  4. Simulated power loss mid-spray-decision-write -> rollback, zero partial rows.
  5. E-stop halts drive immediately from any state (idle, running, paused).
  6. Terrain gate suppresses BOTH spray decisions AND novelty confirmation prompts.
  7. Stopped-and-safe defaults on HAL fault, lost connectivity, or watchdog exhaustion.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from ai.adaptation.prototype_store import prototype_store
from ai.gating.terrain_gate import IMUSnapshot, OdomSnapshot
from backend.app.core.persistence import recover_in_progress_state
from backend.app.db.session import async_session_maker
from backend.app.models.entities import Rover, SprayDecision
from backend.app.schemas.domain import AdaptationConfirmRequest, SprayDecisionCreate
from backend.app.services.adaptation_service import adaptation_service
from backend.app.services.detection_service import _terrain_gate, detection_service
from backend.app.services.hal_manager import hal_manager
from backend.app.services.mqtt_service import mqtt_service
from backend.app.services.spray_service import spray_service
from backend.app.services.telemetry_service import telemetry_service
from backend.watchdog import BackendWatchdog
from hal.real.actuators import RealDriveActuator, RealEStop
from hal.real.sensors import RealCameraSensor


def test_chaos_backend_crash_mid_request_watchdog_recovery(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Simulated backend crash mid-request (exit 137) is recovered by watchdog with structured cause."""
    counter_file = tmp_path / "crash_counter.txt"
    worker_script = (
        "import sys; from pathlib import Path; "
        f"p = Path({str(counter_file)!r}); "
        "c = int(p.read_text()) + 1 if p.exists() else 1; "
        "p.write_text(str(c)); "
        "sys.exit(137 if c == 1 else 0)"
    )

    wd = BackendWatchdog(
        command=[sys.executable, "-c", worker_script],
        backoff_seconds=0.05,
        max_backoff_seconds=0.1,
        max_restarts=2,
    )
    rc = wd.run()
    assert rc == 0
    assert wd.restart_count == 1
    assert wd.crash_history[0]["exit_code"] == 137
    assert wd.crash_history[0]["cause"] == "unexpected_exit_code_137"

    logs = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert any(
        entry["component"] == "watchdog"
        and entry["severity"] == "ERROR"
        and entry["exit_code"] == 137
        and "rover_id" in entry
        and "timestamp" in entry
        for entry in logs
    )


@pytest.mark.asyncio
async def test_chaos_mqtt_disconnect_mid_adaptation_event(async_client: AsyncClient) -> None:
    """MQTT disconnect mid-adaptation leaves prototype bank intact and degrades telemetry safely."""
    det_res = await async_client.post(
        "/api/detections",
        json={
            "rover_id": "rover-01",
            "image_ref": "frames/chaos_mqtt.jpg",
            "class_label": "galium_aparine",
            "confidence": 0.77,
            "bbox_x": 0.2,
            "bbox_y": 0.3,
            "bbox_w": 0.2,
            "bbox_h": 0.2,
            "source": "student",
        },
    )
    assert det_res.status_code == 201
    det_id = det_res.json()["id"]

    # Force MQTT disconnect state during adaptation confirmation
    was_connected = mqtt_service.is_connected
    try:
        mqtt_service._on_disconnect(mqtt_service.client, None, None, rc=7)
        assert mqtt_service.is_connected is False
        assert mqtt_service.publish_telemetry({"ping": 1}) is False

        async with async_session_maker() as session:
            event = await adaptation_service.confirm_detection(
                session=session,
                request=AdaptationConfirmRequest(
                    detection_id=det_id,
                    action="confirm",
                    corrected_class_label="galium_aparine",
                ),
            )
            assert event is not None
            assert event.class_name == "galium_aparine"
            assert "galium_aparine" in prototype_store.class_names()

        sample = telemetry_service.sample_live_telemetry()
        assert sample["connectivity_status"] == "local_only"
    finally:
        mqtt_service.is_connected = was_connected


@pytest.mark.asyncio
async def test_chaos_camera_dropout_mid_frame() -> None:
    """Camera dropout mid-frame returns None safely without crashing telemetry or drive E-stop."""
    cam = RealCameraSensor()
    assert cam.read_frame() is not None

    with patch.object(cam, "_capture_raw", side_effect=RuntimeError("MIPI CSI-2 frame sync lost")):
        dropped = cam.read_frame()

    assert dropped is None
    assert cam.is_healthy is False
    assert cam.fault_count == 1
    # Subsequent reads stay degraded safely without throwing
    assert cam.read_frame() is None

    # Rover safety controls keep operating normally during camera dropout
    assert hal_manager.command_rover("e_stop", reason="Camera dropout chaos check") is True
    assert hal_manager.estop.is_triggered() is True
    assert hal_manager.command_rover("resume") is True


@pytest.mark.asyncio
async def test_chaos_power_loss_mid_spray_decision_write(tmp_path: Path) -> None:
    """Simulated power loss mid-spray-decision commit rolls back cleanly with zero partial rows."""
    unique_pos_x = 9876.543
    payload = SprayDecisionCreate(
        rover_id="rover-01",
        detection_id=None,
        decision="spray",
        confidence_at_decision=0.92,
        terrain_gate_state=False,
        pos_x=unique_pos_x,
        pos_y=-123.45,
    )

    # Orphan temporary file left behind by simulated power outage
    orphan_tmp = tmp_path / ".spray_checkpoint.tmp"
    orphan_tmp.write_text('{"half_written": ', encoding="utf-8")

    async with async_session_maker() as session:
        rover = await session.get(Rover, "rover-01")
        if rover is None:
            rover = Rover(id="rover-01", name="Edge Weed Rover", status="running")
            session.add(rover)
        else:
            rover.status = "running"
        await session.commit()

        with patch.object(session, "commit", new=AsyncMock(side_effect=OSError("Sudden power cut"))):
            with pytest.raises(OSError, match="Sudden power cut"):
                await spray_service.log_spray_decision(session=session, payload=payload)

    # Verify zero half-written rows persisted and startup recovery cleans orphan state
    async with async_session_maker() as verify_session:
        rows = (
            (await verify_session.execute(select(SprayDecision).where(SprayDecision.pos_x == unique_pos_x)))
            .scalars()
            .all()
        )
        assert len(rows) == 0

        recovery = await recover_in_progress_state(session=verify_session, state_dir=tmp_path)
        assert recovery["reset_rovers"] >= 1
        assert not orphan_tmp.exists()

        refreshed_rover = await verify_session.get(Rover, "rover-01")
        assert refreshed_rover is not None
        assert refreshed_rover.status == "idle"


def test_chaos_estop_halts_drive_from_any_state() -> None:
    """E-Stop halts all 4 drive wheels immediately from idle, running, and paused states."""
    assert hal_manager.sim is not None

    for initial_cmd in ("resume", "start", "pause"):
        if initial_cmd != "resume":
            assert hal_manager.command_rover("resume") is True
        assert hal_manager.command_rover(initial_cmd) is True
        if initial_cmd == "start":
            assert any(abs(v) > 0.0 for v in hal_manager.sim.drive.current_speeds.values())

        assert hal_manager.command_rover("e_stop", reason=f"Chaos E-stop from {initial_cmd}") is True
        assert hal_manager.status == "e_stopped"
        assert hal_manager.estop.is_triggered() is True
        assert all(v == 0.0 for v in hal_manager.sim.drive.current_speeds.values())
        # Cannot start while E-stop is latched
        assert hal_manager.command_rover("start") is False

    # Restore clean idle state
    assert hal_manager.command_rover("resume") is True


@pytest.mark.asyncio
async def test_chaos_terrain_gate_suppresses_spray_and_novelty() -> None:
    """High tilt or high wheel slip suppresses BOTH spray decisions AND novelty prompts, queuing frames."""
    _terrain_gate.drain_queue()
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    # 1. Muddy high-slip condition -> process_frame suppresses novelty prompts & queues frame
    imu_ok = IMUSnapshot(pitch_deg=3.0, roll_deg=2.0)
    odom_muddy = OdomSnapshot(
        fl_commanded=1.0,
        fl_observed=0.2,  # 80% slip > 25% threshold
        fr_commanded=1.0,
        fr_observed=0.95,
        rl_commanded=1.0,
        rl_observed=0.95,
        rr_commanded=1.0,
        rr_observed=0.95,
    )

    async with async_session_maker() as session:
        suppressed_dets = await detection_service.process_frame(
            session=session,
            rover_id="rover-01",
            frame=frame,
            imu=imu_ok,
            odom=odom_muddy,
            image_ref="chaos_muddy.jpg",
        )
        assert suppressed_dets == []
        assert _terrain_gate.queue_depth() >= 1

        # Also verify SprayService suppresses spray decisions when terrain gate is active
        spray_rec = await spray_service.log_spray_decision(
            session=session,
            payload=SprayDecisionCreate(
                rover_id="rover-01",
                detection_id=None,
                decision="spray",
                confidence_at_decision=0.95,
                terrain_gate_state=True,
                pos_x=2.0,
                pos_y=3.0,
            ),
        )
        assert spray_rec.decision == "ignore"
        assert spray_rec.terrain_gate_state is True

        # Stabilize to flat terrain -> queued frames drain & evaluate cleanly
        odom_flat = OdomSnapshot(
            fl_commanded=1.0,
            fl_observed=0.99,
            fr_commanded=1.0,
            fr_observed=0.99,
            rl_commanded=1.0,
            rl_observed=0.99,
            rr_commanded=1.0,
            rr_observed=0.99,
        )
        drained_dets = await detection_service.process_frame(
            session=session,
            rover_id="rover-01",
            frame=frame,
            imu=imu_ok,
            odom=odom_flat,
            image_ref="chaos_recovered.jpg",
        )
        assert len(drained_dets) >= 1
        assert _terrain_gate.queue_depth() == 0


def test_chaos_stopped_and_safe_defaults(capsys: pytest.CaptureFixture[str]) -> None:
    """HAL faults and watchdog exhaustion both default cleanly to stopped-and-safe."""
    estop = RealEStop()
    drive = RealDriveActuator(estop=estop)

    with patch.object(estop, "_read_estop_pin", side_effect=OSError("Disconnected safety loop")):
        assert estop.is_triggered() is True
        assert drive.set_wheel_speeds({"front_left": 1.5, "front_right": 1.5}) is False
        assert all(v == 0.0 for v in drive.current_speeds.values())

    wd = BackendWatchdog(
        command=[sys.executable, "-c", "import sys; sys.exit(42)"],
        backoff_seconds=0.01,
        max_backoff_seconds=0.02,
        max_restarts=1,
    )
    rc = wd.run()
    assert rc == 42
    logs = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert any(entry["severity"] == "CRITICAL" and "stopped-and-safe" in entry["message"] for entry in logs)
