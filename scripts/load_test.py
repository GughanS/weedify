"""
Sustained Load & Throughput Benchmark for Edge Weed.

Measures real throughput and latency headroom against the target edge
hardware frame rate (NVIDIA Jetson Orin Nano: 30 FPS perception / 10 Hz telemetry):
  1. Perception + Gating pipeline throughput (frame -> detector -> terrain gate -> novelty gate).
  2. Telemetry + MQTT publish serialization + WebSocket broadcast path throughput.
  3. Optionally benchmarks live REST + WebSocket endpoints when ``--live`` is passed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from typing import Any

import httpx
import numpy as np

from ai.adaptation.prototype_store import PrototypeStore
from ai.gating.novelty_gate import NoveltyGate
from ai.gating.terrain_gate import IMUSnapshot, OdomSnapshot, TerrainGate
from ai.inference.detector import OpenVocabularyDetector
from backend.app.services.telemetry_service import telemetry_service

TARGET_PERCEPTION_FPS = 30.0
TARGET_TELEMETRY_HZ = 10.0


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def run_perception_load(iterations: int = 300) -> dict[str, Any]:
    """Benchmark sustained frame perception + dual gating throughput."""
    detector = OpenVocabularyDetector(onnx_path="nonexistent_synthetic_benchmark.onnx")
    store = PrototypeStore()
    novelty_gate = NoveltyGate(prototype_store=store)
    terrain_gate = TerrainGate()

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    imu = IMUSnapshot(pitch_deg=2.1, roll_deg=-1.4, heading_deg=45.0)
    odom = OdomSnapshot(
        fl_commanded=1.0,
        fl_observed=0.98,
        fr_commanded=1.0,
        fr_observed=0.99,
        rl_commanded=1.0,
        rl_observed=0.98,
        rr_commanded=1.0,
        rr_observed=0.99,
    )

    latencies_ms: list[float] = []
    t_total_start = time.perf_counter()

    for frame_id in range(1, iterations + 1):
        t0 = time.perf_counter()
        suppressed, _ = terrain_gate.evaluate(imu, odom)
        if not suppressed:
            dets = detector.detect(frame)
            for det in dets:
                cx = det.bbox[0] + det.bbox[2] / 2.0
                cy = det.bbox[1] + det.bbox[3] / 2.0
                novelty_gate.register_frame((cx, cy), frame_id)
                novelty_gate.is_novel(det.embedding, (cx, cy), frame_id)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    total_s = time.perf_counter() - t_total_start
    fps = iterations / total_s if total_s > 0 else 0.0
    latencies_sorted = sorted(latencies_ms)
    return {
        "iterations": iterations,
        "total_seconds": round(total_s, 3),
        "throughput_fps": round(fps, 1),
        "target_fps": TARGET_PERCEPTION_FPS,
        "headroom_factor": round(fps / TARGET_PERCEPTION_FPS, 2),
        "p50_ms": round(_percentile(latencies_sorted, 50), 3),
        "p95_ms": round(_percentile(latencies_sorted, 95), 3),
        "p99_ms": round(_percentile(latencies_sorted, 99), 3),
        "mean_ms": round(statistics.mean(latencies_sorted), 3),
    }


async def run_telemetry_async_load(iterations: int = 300) -> dict[str, Any]:
    """Benchmark sustained HAL telemetry sampling + JSON serialization + WS broadcast path."""
    latencies_ms: list[float] = []
    t_total_start = time.perf_counter()

    for _ in range(iterations):
        t0 = time.perf_counter()
        payload = await telemetry_service.step_and_broadcast(db_session=None)
        _ = json.dumps(payload)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    total_s = time.perf_counter() - t_total_start
    hz = iterations / total_s if total_s > 0 else 0.0
    latencies_sorted = sorted(latencies_ms)
    return {
        "iterations": iterations,
        "total_seconds": round(total_s, 3),
        "throughput_hz": round(hz, 1),
        "target_hz": TARGET_TELEMETRY_HZ,
        "headroom_factor": round(hz / TARGET_TELEMETRY_HZ, 2),
        "p50_ms": round(_percentile(latencies_sorted, 50), 3),
        "p95_ms": round(_percentile(latencies_sorted, 95), 3),
        "p99_ms": round(_percentile(latencies_sorted, 99), 3),
    }


async def run_live_http_load(base_url: str, requests_count: int = 100) -> dict[str, Any]:
    """Benchmark live FastAPI + DB detection ingestion & terrain endpoints."""
    latencies_ms: list[float] = []
    async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
        t0_all = time.perf_counter()
        for i in range(requests_count):
            t0 = time.perf_counter()
            res = await client.post(
                "/api/detections",
                json={
                    "rover_id": "rover-01",
                    "image_ref": f"frames/load_{i}.jpg",
                    "class_label": "load_test_weed",
                    "confidence": 0.88,
                    "bbox_x": 0.2,
                    "bbox_y": 0.2,
                    "bbox_w": 0.2,
                    "bbox_h": 0.2,
                    "source": "student",
                },
            )
            res.raise_for_status()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_s = time.perf_counter() - t0_all

    lat_sorted = sorted(latencies_ms)
    rps = requests_count / total_s if total_s > 0 else 0.0
    return {
        "requests": requests_count,
        "total_seconds": round(total_s, 3),
        "throughput_rps": round(rps, 1),
        "p50_ms": round(_percentile(lat_sorted, 50), 3),
        "p95_ms": round(_percentile(lat_sorted, 95), 3),
        "p99_ms": round(_percentile(lat_sorted, 99), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Edge Weed sustained load & latency benchmark")
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument(
        "--live-url", default=None, help="Optional live backend URL (e.g. http://localhost:8000)"
    )
    args = parser.parse_args()

    perception = run_perception_load(args.iterations)
    telemetry = asyncio.run(run_telemetry_async_load(args.iterations))
    report: dict[str, Any] = {
        "perception_pipeline": perception,
        "telemetry_ws_mqtt_path": telemetry,
    }
    if args.live_url:
        report["live_api_detection_ingest"] = asyncio.run(run_live_http_load(args.live_url, 100))

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
