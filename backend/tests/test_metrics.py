"""
Phase 5 tests: Prometheus /metrics exposition, service metric instrumentation,
and MLflow model registry client (online + offline fallback).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient

from backend.app.services.model_registry import ModelRegistryClient


@pytest.mark.asyncio
async def test_prometheus_metrics_endpoint_exposes_required_series(async_client: AsyncClient) -> None:
    """GET /metrics must expose all required Edge Weed observability metrics."""
    # Trigger a detection, adaptation confirm, spray decision, and telemetry sample
    det_res = await async_client.post(
        "/api/detections",
        json={
            "rover_id": "rover-01",
            "image_ref": "frames/metrics_probe.jpg",
            "class_label": "sinapis_arvensis",
            "confidence": 0.85,
            "bbox_x": 0.2,
            "bbox_y": 0.2,
            "bbox_w": 0.2,
            "bbox_h": 0.2,
            "source": "student",
        },
    )
    assert det_res.status_code == 201
    det_id = det_res.json()["id"]

    confirm_res = await async_client.post(
        "/api/adaptation/confirm",
        json={"detection_id": det_id, "action": "confirm", "corrected_class_label": "sinapis_arvensis"},
    )
    assert confirm_res.status_code == 200

    spray_res = await async_client.post(
        "/api/spray-decisions",
        json={
            "rover_id": "rover-01",
            "detection_id": det_id,
            "decision": "spray",
            "confidence_at_decision": 0.85,
            "terrain_gate_state": False,
            "pos_x": 1.0,
            "pos_y": 2.0,
        },
    )
    assert spray_res.status_code == 201

    list_res = await async_client.get("/api/spray-decisions?limit=5")
    assert list_res.status_code == 200
    assert len(list_res.json()) >= 1

    metrics_res = await async_client.get("/metrics")
    assert metrics_res.status_code == 200
    body = metrics_res.text

    expected_metrics = [
        "edge_weed_inference_latency_seconds",
        "edge_weed_detections_total",
        "edge_weed_spray_decisions_total",
        "edge_weed_terrain_gate_suppressions_total",
        "edge_weed_adaptation_events_total",
        "edge_weed_adaptation_latency_seconds",
        "edge_weed_active_prototypes_count",
        "edge_weed_wheel_slip_pct",
        "edge_weed_tilt_degrees",
        "edge_weed_terrain_gate_active",
        "edge_weed_mqtt_connected",
    ]
    for metric_name in expected_metrics:
        assert metric_name in body, f"Expected Prometheus metric {metric_name} in /metrics output"


@pytest.mark.asyncio
async def test_model_registry_offline_fallback() -> None:
    """When MLflow server is unreachable, client returns clean local fallback metadata."""
    client = ModelRegistryClient(tracking_uri="http://127.0.0.1:59999", timeout_seconds=0.2)
    active = await client.get_active_model()

    assert active.model_name == "yolov8n_distilled"
    assert active.is_active is True
    assert active.mlflow_run_id == "local_fallback"
    assert active.onnx_path


@pytest.mark.asyncio
async def test_model_registry_prefers_production_stage() -> None:
    """When MLflow returns multiple versions, Production stage is selected."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "model_versions": [
            {
                "name": "yolov8n_distilled",
                "version": "1",
                "current_stage": "Archived",
                "run_id": "run_1",
                "source": "models/v1.onnx",
                "creation_timestamp": 1700000000000,
            },
            {
                "name": "yolov8n_distilled",
                "version": "2",
                "current_stage": "Production",
                "run_id": "run_2",
                "source": "models/v2.onnx",
                "creation_timestamp": 1700001000000,
            },
        ]
    }

    mock_http = AsyncMock()
    mock_http.__aenter__.return_value.get = AsyncMock(return_value=mock_response)

    client = ModelRegistryClient(tracking_uri="http://mlflow:5000")
    with patch("backend.app.services.model_registry.httpx.AsyncClient", return_value=mock_http):
        active = await client.get_active_model()

    assert active.version == "v2"
    assert active.mlflow_run_id == "run_2"
    assert active.onnx_path == "models/v2.onnx"


def test_grafana_dashboard_json_is_valid() -> None:
    """Provisioned Grafana dashboard JSON must parse cleanly and match Prometheus uid."""
    dash_path = Path("mlops/grafana/dashboards/edgeweed_overview.json")
    data = json.loads(dash_path.read_text(encoding="utf-8"))
    assert data["uid"] == "edgeweed-overview"
    assert len(data["panels"]) >= 10
    for panel in data["panels"]:
        assert panel["datasource"]["uid"] == "prometheus"
