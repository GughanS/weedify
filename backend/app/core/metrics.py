"""
Prometheus observability metrics for the Edge Weed platform.

Exposes the minimum required metrics defined in AGENTS.md:
- Inference latency histogram
- Detections rate / count
- Spray-decision rate / count (logged decisions only, no actuation)
- Terrain-gate suppression rate / count
- Adaptation-event rate and latency by path (fast_prototype / slow_injection / tano_fallback)
- Live rover attitude, wheel slip, active prototype count, and telemetry loop frequency
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# Inference & perception pipeline
INFERENCE_LATENCY_SECONDS = Histogram(
    "edge_weed_inference_latency_seconds",
    "Latency of open-vocabulary perception pipeline per frame",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0),
)

DETECTIONS_TOTAL = Counter(
    "edge_weed_detections_total",
    "Total weed detections persisted by the pipeline",
    labelnames=("class_label", "is_novel"),
)

# Simulated spray decisions (scope boundary: logged decisions only, never physical actuation)
SPRAY_DECISIONS_TOTAL = Counter(
    "edge_weed_spray_decisions_total",
    "Total spray decisions evaluated and logged (simulated-only)",
    labelnames=("decision", "terrain_state"),
)

# Terrain-aware suppression gate
TERRAIN_GATE_SUPPRESSIONS_TOTAL = Counter(
    "edge_weed_terrain_gate_suppressions_total",
    "Total frame batches or decisions suppressed by the terrain gate",
    labelnames=("reason",),
)

TERRAIN_GATE_ACTIVE = Gauge(
    "edge_weed_terrain_gate_active",
    "1 if terrain gate is currently suppressing decisions and prompts, 0 otherwise",
)

# Dual-path field adaptation
ADAPTATION_EVENTS_TOTAL = Counter(
    "edge_weed_adaptation_events_total",
    "Total field adaptation confirmations processed",
    labelnames=("update_path",),
)

ADAPTATION_LATENCY_SECONDS = Histogram(
    "edge_weed_adaptation_latency_seconds",
    "Latency of field adaptation events by update path",
    labelnames=("update_path",),
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

ACTIVE_PROTOTYPES_COUNT = Gauge(
    "edge_weed_active_prototypes_count",
    "Number of distinct weed species prototypes registered in the fast-path store",
)

# Live rover kinematics & health
WHEEL_SLIP_PCT = Gauge(
    "edge_weed_wheel_slip_pct",
    "Current instantaneous wheel slip percentage",
)

TILT_DEGREES = Gauge(
    "edge_weed_tilt_degrees",
    "Current instantaneous platform tilt in degrees",
    labelnames=("axis",),
)

TELEMETRY_LOOP_HZ = Gauge(
    "edge_weed_telemetry_loop_hz",
    "Measured telemetry polling loop frequency in Hz",
)

MQTT_CONNECTED = Gauge(
    "edge_weed_mqtt_connected",
    "1 if connected to the authenticated MQTT broker, 0 otherwise",
)
