"""
Phase 7 sustained throughput & latency verification test.
"""

from __future__ import annotations

import pytest

from scripts.load_test import run_perception_load, run_telemetry_async_load


@pytest.mark.asyncio
async def test_sustained_perception_and_telemetry_throughput_headroom() -> None:
    """Measured pipeline and telemetry throughput must exceed target hardware frame rates."""
    perception_stats = run_perception_load(iterations=150)
    telemetry_stats = await run_telemetry_async_load(iterations=150)

    assert perception_stats["throughput_fps"] >= 30.0
    assert perception_stats["headroom_factor"] >= 1.0
    assert telemetry_stats["throughput_hz"] >= 10.0
    assert telemetry_stats["headroom_factor"] >= 1.0
