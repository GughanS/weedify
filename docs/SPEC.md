# Edge Weed — Full Specification

> Field-Adaptive Open-Vocabulary Weed Detection: Closed-Loop, Connectivity-Free
> Learning of Novel Species on Edge Hardware

**Scope boundary**: Per the paper's Ethical Considerations section, this research
phase involves no herbicide application and no autonomous machinery actuation.
The system detects, decides, and logs what it *would* spray — the physical spray
actuator stays simulated/logged-only even in `hal/real/`, for this phase.

---

## Section A — Agent Instructions

See [AGENTS.md](../AGENTS.md) at the project root.

---

## Section B — Frontend Design Brief

The subject is a rover, operating alone, deciding what to spray in real time.
Design this as a **field-robotics mission console** — closer in spirit to a
rover ground-control display than a SaaS admin dashboard — because that's
genuinely what this product is, not a stylistic affectation.

### Color (four to six tokens, named, used consistently)

| Token          | Value     | Usage                                                                 |
|----------------|-----------|-----------------------------------------------------------------------|
| `--bg-deep`    | `#121B16` | Near-black deep forest green, the base canvas (field-at-dusk)         |
| `--panel`      | `#1C2920` | Panel surface, one step up from the base                              |
| `--accent-amber` | `#E3A23C` | Primary interactive accent (soil/sun amber). Used sparingly.        |
| `--signal-green` | `#6FBF8B` | Living/healthy state: confirmed species, good telemetry, stable terrain |
| `--alert-clay` | `#C9594A` | Muted clay-red for e-stop, critical alerts, terrain-gate-suppressed state |
| `--text-warm`  | `#F1EEE3` | Warm off-white for text, not pure white                               |

### Type

Two families, clearly distinct roles:
- **Space Grotesk** — headings, numerals, telemetry readouts (geometric quirks
  read as instrumentation)
- **IBM Plex Sans** — body copy and UI labels (legible, slightly technical)

No third typeface. Set a real type scale with intentional weights.

### Layout

Left-aligned, dense grid, instrumentation-panel composition — not centered
marketing blocks.

**Hero**: a live split view — the camera feed with detection boxes overlaid on
one side, the field map with the rover's live (odometry-derived) position and
path on the other. Watching the rover see and move IS the most characteristic
thing — that's the hero.

### The One Deliberate Animated/Interactive Sequence

The **species-confirmation interaction** is where animation effort goes — the
single-tap confirmation is the paper's actual novel contribution.

1. A flagged detection enters with a calm, deliberate transition (not bouncy) —
   the cropped region, its live confidence, and a two-button Confirm/Reject.
2. **On Confirm**: a short, purposeful sequence — the crop visibly moves toward
   a small prototype-bank indicator, which increments, and a brief, specific
   confirmation state appears ("Learned: [species]") — not a generic toast.
3. **On Reject**: an equally calm dismissal, no apology language, no re-prompt.

### Everything else: animated only when it reflects something real

- Map rover marker: smooth interpolation along actual dead-reckoned path.
- Tilt/stability instrument: reflects live IMU pitch/roll — meaningful motion.
- Detection boxes: fade in proportional to confidence, fade out as they age out.
- Terrain-gate "suppressed" state: calm dim-and-explain treatment
  ("Spray and confirmation suppressed — high wheel slip"), not a flashing alarm.
- Charts: animate transitions on real new data, not on every re-render/scroll.

### Explicitly Avoid

- Generic identical-rounded-card grids with soft grey shadows on everything
- ALL-CAPS section eyebrows
- Big-number-plus-small-label stat cards as the default treatment
- Gradient-wash backgrounds
- Hover-pop effects on every card
- Arrow-suffixed button labels
- Middle-dot-joined meta text (A · B · C)

If a component looks like it could belong to any dashboard for any product,
it hasn't been designed for this one yet — revise it.

### Accessibility Floor (non-negotiable)

- Responsive down to mobile
- Visible keyboard focus on every interactive element
- `prefers-reduced-motion` respected (confirmation sequence still works,
  just without motion)
- Sufficient color contrast on `--text-warm` over `--bg-deep`/`--panel`

---

## Section C — Master Task Prompt

See the phase-by-phase build plan managed by the agent.

---

## Section D — API and Database Reference

### API

| Method | Path                        | Purpose                                              |
|--------|-----------------------------|------------------------------------------------------|
| GET    | `/api/health`               | Liveness + simulate/real mode                        |
| GET    | `/api/telemetry/live`       | WebSocket — tilt, slip, dead-reckoned position, gate state |
| GET    | `/api/telemetry/history`    | Paginated historical telemetry                       |
| POST   | `/api/detections`           | Post a detection (bbox + region embedding ref)       |
| GET    | `/api/detections`           | List/filter detections                               |
| POST   | `/api/adaptation/confirm`   | Operator confirms/rejects a flagged detection        |
| GET    | `/api/adaptation/events`    | History of adaptation events                         |
| GET    | `/api/rover/terrain-state`  | Current tilt/slip and terrain gate state              |
| POST   | `/api/spray-decisions`      | Log a spray decision (not an actuation)              |
| GET    | `/api/spray-decisions/report` | Aggregated decision report                         |
| POST   | `/api/rover/command`        | start / pause / e_stop / resume                      |
| GET    | `/api/models/current`       | Active model version (MLflow registry)               |
| GET    | `/metrics`                  | Prometheus scrape endpoint                           |

Every endpoint requires authentication outside local dev; every payload is
Pydantic-validated.

### Database Schema

```
telemetry_readings
  id, rover_id, timestamp, pos_x, pos_y, heading_deg,
  tilt_deg, wheel_slip_pct, terrain_gate_active, connectivity_status

detections
  id, rover_id, timestamp, image_ref, class_label, confidence,
  bbox_x, bbox_y, bbox_w, bbox_h, region_embedding_ref, source

class_prototypes
  id, class_name, embedding_ref, confirmed_count, created_at, last_updated_at

adaptation_events
  id, rover_id, timestamp, class_name,
  update_path ("fast_prototype" | "slow_injection" | "tano_fallback"),
  latency_ms, peak_memory_delta_mb, confirmation_count_at_trigger

spray_decisions
  id, rover_id, detection_id (nullable), timestamp, decision ("spray" |
  "ignore"), confidence_at_decision, terrain_gate_state, pos_x, pos_y

rovers
  id, name, status, last_seen_at

model_versions
  id, model_name, version, mlflow_run_id, onnx_path, registered_at, is_active
```

### Environment Variables

```
DATABASE_URL
MQTT_BROKER_HOST
MQTT_BROKER_PORT
MQTT_USERNAME
MQTT_PASSWORD
MLFLOW_TRACKING_URI
SIMULATE_HARDWARE
DETECTOR_ONNX_PATH
NOVELTY_COSINE_THRESHOLD
TEMPORAL_CONSISTENCY_FRAMES  (default 3)
TERRAIN_TILT_THRESHOLD_DEG
WHEEL_SLIP_THRESHOLD_PCT
SLOW_INJECTION_MEMORY_BUDGET_MB
JWT_SECRET
NEXT_PUBLIC_API_URL
NEXT_PUBLIC_WS_URL
```

---

## Section E — Production Readiness Checklist

| Category         | Item                                                                   | Evidence required        |
|------------------|------------------------------------------------------------------------|--------------------------|
| Scope integrity  | SprayActuator remains simulated/logged-only in `hal/real/`             | Code review              |
| Safety           | E-stop halts drive immediately from any state                          | Chaos test               |
| Safety           | Terrain gate suppresses spray decisions/confirmation prompts under high tilt/slip | Chaos test     |
| Safety           | System defaults to stopped-and-safe on lost connectivity/HAL fault/watchdog timeout | Chaos test   |
| Security         | No secrets in code, logs, or git history                               | CI secret scan           |
| Security         | No open high/critical dependency vulnerabilities                       | CI dependency scan       |
| Security         | MQTT and API traffic authenticated and encrypted outside local dev     | Config review            |
| Reliability      | Backend/inference auto-restarts on crash with logged cause             | Chaos test               |
| Reliability      | In-progress writes recover safely from simulated power loss            | Chaos test               |
| Observability    | Structured logs carry rover_id, timestamp, component, severity         | Log sample review        |
| Observability    | Metrics and alerting configured for detection-pipeline and MQTT        | Prometheus/Grafana config review |
| Deployment       | Model/firmware rollback tested end-to-end                              | Manual test log          |
| Deployment       | Gating/terrain thresholds changeable via config, no code deploy        | Manual test              |
| Performance      | Load test meets target hardware's expected frame rate                   | Load test report         |
| Frontend         | Every shadcn/ui component re-themed per Section B                      | Visual review            |
| Frontend         | Reduced-motion and keyboard-navigation paths verified                  | Manual accessibility check |

---

## Notes

- Everything here is software-buildable; the physical chassis is outside scope.
- If/when a later phase adds real spray actuation, that is a deliberate scope
  change — a new, explicitly-approved phase, not an incidental addition.
- The SprayActuator stays simulated/logged-only per the paper's ethics section.

