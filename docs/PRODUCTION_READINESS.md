# Edge Weed — Production Readiness Report

**Assessment Date**: 2026-12-10  
**Target Hardware**: NVIDIA Jetson Orin Nano (8 GB, 67 TOPS INT8)  
**Evaluation Mode**: Software-in-the-loop (`SIMULATE_HARDWARE=true`) via Docker Compose + local pytest / load / security suites.

---

| Category | Item | Status | Verification Evidence & Notes |
|---|---|---|---|
| **Scope integrity** | `SprayActuator` remains simulated/logged-only in `hal/real/` | [x] | Verified by code review of `hal/real/actuators.py` (`RealSprayActuator.record_spray_decision` logs `NO PHYSICAL ACTUATION` audit records only, zero hardware GPIO calls) and `test_real_hal_fault_isolation_and_fail_safe`. |
| **Safety** | E-stop halts drive immediately from any state | [x] | Verified by `backend/tests/test_chaos.py::test_chaos_estop_halts_drive_from_any_state` triggering `e_stop` from `idle`, `running`, and `paused`, confirming all 4 wheel speeds zero and `start` lockout. |
| **Safety** | Terrain gate suppresses spray decisions/confirmation prompts under simulated high tilt/slip | [x] | Verified by `backend/tests/test_chaos.py::test_chaos_terrain_gate_suppresses_spray_and_novelty` and `ai/tests/test_perception_pipeline.py::TestFullPipelineTerrain::test_muddy_terrain_suppresses_all_detections`; suppressed frames queue and drain on stabilization. |
| **Safety** | System defaults to stopped-and-safe on lost connectivity, HAL fault, or watchdog timeout | [x] | Verified by `test_chaos_mqtt_disconnect_mid_adaptation_event`, `test_chaos_camera_dropout_mid_frame`, and `test_chaos_stopped_and_safe_defaults` (GPIO fault latches `RealEStop`, bus fault zeroes `RealDriveActuator`, restart exhaustion exits `CRITICAL` stopped-and-safe). |
| **Security** | No secrets in code, logs, or git history | [x] | Verified via `zricethezav/gitleaks:latest git /repo -v` (`9 commits scanned`, `941.70 KB`, `no leaks found`) and `git ls-files` confirming `.env` is excluded; `.github/workflows/ci.yml` also runs `gitleaks/gitleaks-action@v2`. (Dev fallback strings remain in `config.py`/`docker-compose.yml` for local sim mode.) |
| **Security** | No open high/critical dependency vulnerabilities | [x] | Verified in session: after upgrading `filelock` to `4.4.2`, both `pip-audit --local` and `pip-audit -r backend/requirements.txt` reported `No known vulnerabilities found`; `cd frontend && npm audit --audit-level=high` reported `found 0 vulnerabilities`. |
| **Security** | MQTT and API traffic authenticated and encrypted outside local dev | [ ] | **Incomplete**: Config review confirms `mosquitto.conf` enforces `allow_anonymous false` password auth, **but** lacks a TLS `8883` listener/certificates, and FastAPI REST/WebSocket routes do not yet enforce JWT bearer auth middleware outside `SIMULATE_HARDWARE=true`. |
| **Reliability** | Backend/inference auto-restarts on crash with logged cause | [x] | Verified by `test_chaos_backend_crash_mid_request_watchdog_recovery` and `test_watchdog_restarts_crashed_child_and_logs_cause`; `backend/Dockerfile` runs `python -m backend.watchdog` in production container. |
| **Reliability** | In-progress writes recover safely from simulated power loss | [x] | Verified by `test_chaos_power_loss_mid_spray_decision_write` and `test_power_loss_recovery_and_atomic_checkpoints` (SQLAlchemy rollback on failed commit, `os.fsync`+`os.replace` preserving checkpoints, orphan `*.tmp` cleanup, and `running`->`idle` startup reset). |
| **Observability** | Structured logs carry `rover_id`, `timestamp`, `component`, `severity` | [x] | Verified by `backend/app/core/logging.py` (`JSONFormatter`), `backend/watchdog.py`, and live `docker logs edgeweed-backend` output showing all 4 mandatory JSON fields. |
| **Observability** | Metrics and alerting configured for detection-pipeline uptime and MQTT delivery rate at minimum | [x] | Verified by `test_prometheus_metrics_endpoint_exposes_required_series`, `mlops/prometheus/alerts.yml` (`EdgeWeedBackendDown`, `EdgeWeedMQTTDisconnected`, `EdgeWeedTelemetryLoopStalled`), live Prometheus target `up`, and Grafana API HTTP 200 on `edgeweed-overview`. |
| **Deployment** | Model/firmware rollback tested end-to-end | [x] | Verified by `test_model_version_registration_and_rollback` (`POST /api/models/register` v1/v2 -> `POST /api/models/rollback` -> `GET /api/models/current` returning `v1.0.0-stable` and hot-reloading detector; physical firmware OTA is out of scope). |
| **Deployment** | Gating/terrain thresholds changeable via config, no code deploy | [x] | Verified by `test_externalized_thresholds_update_without_deploy` updating `terrain_tilt_threshold_deg` (`15.0°` -> `10.0°`) via `PUT /api/config/thresholds` + `config/thresholds.json`, taking immediate effect in `TerrainGate`. |
| **Performance** | Load test throughput/latency meets target hardware's expected frame rate, headroom reported | [x] | Measured via `python -m scripts.load_test --iterations 300 --live-url http://localhost:8000` (`55 passed, 1 skipped` incl. `test_load.py`): perception+gating `7184.0 FPS` (`239.47x` headroom over 30 FPS target, `p95=0.339 ms`); telemetry WS/JSON `41009.4 Hz` (`p95=0.026 ms`); live HTTP ingest `15.6 RPS` (`p95=64.6 ms`). *Caveat*: measured using synthetic detector fallback (real INT8 ONNX latency on Jetson Orin Nano pending distilled weights). |
| **Frontend** | Every shadcn/ui component re-themed per Section B; nothing left in default styling | [ ] | **Divergence / not verified visually**: `frontend/src/components/console/` implements all Section B tokens (`#121B16`, `#1C2920`, `#E3A23C`, `#6FBF8B`, `#C9594A`, `#F1EEE3`, `Space Grotesk` + `IBM Plex Sans`), **but** `shadcn/ui` primitives (`components/ui/`) were never installed (custom components built directly), and no visual browser screenshot check was performed. |
| **Frontend** | Reduced-motion and keyboard-navigation paths verified for the confirmation sequence | [ ] | **Code-verified only (manual browser test pending)**: `@media (prefers-reduced-motion: reduce)` (`globals.css`), `<MotionConfig reducedMotion="user">`, keyboard handlers (`Enter`/`C`, `Esc`/`R`), and `focus:ring-2` styles exist in `SpeciesConfirmation.tsx`, but interactive browser keyboard/a11y testing was not executed. |

---

## Summary of Measured Headroom (`scripts/load_test.py`)

| Path | Iterations / Requests | Measured Throughput | Target Rate | Headroom | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Perception + Dual Gating (synthetic fallback) | 300 frames | 7,184.0 FPS | 30.0 FPS | 239.47x | 0.090 | 0.339 | 0.701 |
| Telemetry + JSON + WS Broadcast Path | 300 ticks | 41,009.4 Hz | 10.0 Hz | 4,100.94x | 0.021 | 0.026 | 0.059 |
| Live FastAPI + PostgreSQL Detection Ingest | 100 POSTs | 15.6 RPS | — | — | 56.800 | 64.616 | 68.269 |
