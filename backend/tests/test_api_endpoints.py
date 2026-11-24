import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_telemetry_history_happy_and_validation(async_client: AsyncClient):
    # Happy path
    res = await async_client.get("/api/telemetry/history?limit=10&offset=0")
    assert res.status_code == 200
    assert isinstance(res.json(), list)

    # Validation error path: limit out of bounds (ge=1, le=500)
    res_err_zero = await async_client.get("/api/telemetry/history?limit=0")
    assert res_err_zero.status_code == 422

    res_err_large = await async_client.get("/api/telemetry/history?limit=1000")
    assert res_err_large.status_code == 422


@pytest.mark.asyncio
async def test_rover_terrain_state_and_command(async_client: AsyncClient):
    # Happy path: terrain state
    res_terrain = await async_client.get("/api/rover/terrain-state")
    assert res_terrain.status_code == 200
    data = res_terrain.json()
    assert "tilt_deg" in data
    assert "wheel_slip_pct" in data
    assert "terrain_gate_active" in data
    assert isinstance(data["terrain_gate_active"], bool)

    # Happy path: valid command (e_stop)
    res_cmd = await async_client.post(
        "/api/rover/command",
        json={"command": "e_stop", "reason": "Operator safety test"},
    )
    assert res_cmd.status_code == 200
    cmd_data = res_cmd.json()
    assert cmd_data["status"] == "e_stopped"
    assert cmd_data["last_command"] == "e_stop"

    # Validation error path: illegal command literal
    res_err = await async_client.post(
        "/api/rover/command",
        json={"command": "fly_to_orbit"},
    )
    assert res_err.status_code == 422

    # Clean up: resume
    await async_client.post("/api/rover/command", json={"command": "resume"})


@pytest.mark.asyncio
async def test_detections_happy_and_validation(async_client: AsyncClient):
    # Happy path: create detection
    payload = {
        "rover_id": "rover-01",
        "image_ref": "frames/frame_001.jpg",
        "class_label": "amaranthus_retroflexus",
        "confidence": 0.88,
        "bbox_x": 0.25,
        "bbox_y": 0.35,
        "bbox_w": 0.20,
        "bbox_h": 0.15,
        "source": "student",
    }
    res_create = await async_client.post("/api/detections", json=payload)
    assert res_create.status_code == 201
    created = res_create.json()
    assert created["class_label"] == "amaranthus_retroflexus"
    assert created["confidence"] == 0.88
    detection_id = created["id"]

    # Happy path: list detections
    res_list = await async_client.get("/api/detections?limit=10")
    assert res_list.status_code == 200
    assert len(res_list.json()) >= 1

    # Validation error path 1: confidence > 1.0
    bad_conf = dict(payload, confidence=1.5)
    res_err1 = await async_client.post("/api/detections", json=bad_conf)
    assert res_err1.status_code == 422

    # Validation error path 2: negative bbox coordinates
    bad_bbox = dict(payload, bbox_x=-0.5)
    res_err2 = await async_client.post("/api/detections", json=bad_bbox)
    assert res_err2.status_code == 422

    # Validation error path 3: query with invalid min_confidence (> 1.0)
    res_err3 = await async_client.get("/api/detections?min_confidence=2.5")
    assert res_err3.status_code == 422

    return detection_id


@pytest.mark.asyncio
async def test_adaptation_confirm_and_events(async_client: AsyncClient):
    # Create detection first
    det_res = await async_client.post(
        "/api/detections",
        json={
            "rover_id": "rover-01",
            "image_ref": "frames/candidate_42.jpg",
            "class_label": "convolvulus_arvensis",
            "confidence": 0.54,
            "bbox_x": 0.1,
            "bbox_y": 0.2,
            "bbox_w": 0.3,
            "bbox_h": 0.3,
            "source": "student",
        },
    )
    det_id = det_res.json()["id"]

    # Happy path: confirm candidate (triggers fast prototype cache)
    res_confirm = await async_client.post(
        "/api/adaptation/confirm",
        json={
            "detection_id": det_id,
            "action": "confirm",
            "corrected_class_label": "convolvulus_arvensis",
        },
    )
    assert res_confirm.status_code == 200
    confirm_data = res_confirm.json()
    assert confirm_data["class_name"] == "convolvulus_arvensis"
    assert confirm_data["update_path"] in ["fast_prototype", "slow_injection", "tano_fallback"]
    assert confirm_data["latency_ms"] >= 0.0

    # Happy path: list adaptation events
    res_events = await async_client.get("/api/adaptation/events?limit=10")
    assert res_events.status_code == 200
    events = res_events.json()
    assert len(events) >= 1
    assert any(e["class_name"] == "convolvulus_arvensis" for e in events)

    # Happy path: reject candidate
    res_reject = await async_client.post(
        "/api/adaptation/confirm",
        json={"detection_id": det_id, "action": "reject"},
    )
    assert res_reject.status_code == 200
    assert res_reject.json()["status"] == "dismissed"

    # Validation error path 1: illegal action
    res_bad_action = await async_client.post(
        "/api/adaptation/confirm",
        json={"detection_id": det_id, "action": "maybe"},
    )
    assert res_bad_action.status_code == 422

    # Validation error path 2: invalid detection_id (le=0)
    res_bad_id = await async_client.post(
        "/api/adaptation/confirm",
        json={"detection_id": 0, "action": "confirm"},
    )
    assert res_bad_id.status_code == 422


@pytest.mark.asyncio
async def test_spray_decisions_happy_and_validation(async_client: AsyncClient):
    # Happy path: record spray decision (logged only, no physical actuation)
    spray_payload = {
        "rover_id": "rover-01",
        "decision": "spray",
        "confidence_at_decision": 0.91,
        "terrain_gate_state": False,
        "pos_x": 4.5,
        "pos_y": 1.2,
    }
    res_spray = await async_client.post("/api/spray-decisions", json=spray_payload)
    assert res_spray.status_code == 201
    decision_data = res_spray.json()
    assert decision_data["decision"] == "spray"
    assert decision_data["confidence_at_decision"] == 0.91

    # Happy path: aggregate report
    res_report = await async_client.get("/api/spray-decisions/report")
    assert res_report.status_code == 200
    report = res_report.json()
    assert report["total_decisions"] >= 1
    assert report["spray_count"] >= 1

    # Validation error path 1: invalid decision enum
    bad_decision = dict(spray_payload, decision="nuke")
    res_bad_dec = await async_client.post("/api/spray-decisions", json=bad_decision)
    assert res_bad_dec.status_code == 422

    # Validation error path 2: confidence < 0.0
    bad_conf = dict(spray_payload, confidence_at_decision=-0.2)
    res_bad_conf = await async_client.post("/api/spray-decisions", json=bad_conf)
    assert res_bad_conf.status_code == 422


@pytest.mark.asyncio
async def test_models_current_endpoint(async_client: AsyncClient):
    res = await async_client.get("/api/models/current")
    assert res.status_code == 200
    model = res.json()
    assert model["model_name"] == "yolov8n_distilled"
    assert model["is_active"] is True
    assert "onnx_path" in model
