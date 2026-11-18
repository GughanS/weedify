# Edge Weed — Agent Instructions

## Project
Edge Weed: an open-vocabulary weed detector, distilled from a CLIP ViT-B/16 +
Grounding DINO teacher into a quantized YOLOv8n student, that runs fully
offline on embedded edge hardware (target: NVIDIA Jetson Orin Nano, 8GB,
67 TOPS INT8) and learns previously unseen weed species in the field via
single-tap, non-expert operator confirmation — no cloud, no full retraining,
no manual bounding-box annotation. Deployed on a low-cost, terrain-adaptive
chassis (4-wheel independent rocker suspension + wide low-pressure tires) so
it stays operable on uneven, muddy, and seasonally waterlogged farmland.

## Tech stack (do not substitute without asking)
- Backend: Python 3.11+, FastAPI, SQLAlchemy, Pydantic v2, PostgreSQL
  (SQLite for local dev), Alembic migrations
- Messaging: MQTT (paho-mqtt, Mosquitto broker via Docker), authenticated
  (never an open broker, even in a demo)
- AI/inference: PyTorch for training, ONNX Runtime for inference, CLIP
  ViT-B/16 + Grounding DINO as the offline distillation teacher, YOLOv8n as
  the student backbone, INT8 post-training quantization
- Field adaptation: a fast path (prototype-embedding cache, no gradient step)
  and a slow path (NoIn-Det-style parameter-efficient text-branch injection
  via a low-rank adapter matrix, frozen visual backbone), with a TANO-style
  backpropagation-free fallback if the slow path exceeds the target board's
  memory budget
- MLOps: MLflow (model registry), Prometheus + Grafana (metrics)
- Frontend: Next.js (App Router), TypeScript, Tailwind CSS, shadcn/ui
  (customized per Section B — never left in default styling), Framer Motion
  (for the one deliberate interactive sequence in Section B — not scattered
  hover effects), Recharts or visx for telemetry charts
- Containerization: Docker + docker-compose; CI/CD: GitHub Actions

## Coding standards
- Python: PEP 8, full type hints, docstrings on public functions/classes,
  `black` formatting, `ruff` linting
- TypeScript: strict mode, no `any` without a justifying comment
- Every new backend module ships with at least one pytest test
- No hardcoded secrets anywhere — `.env` + `pydantic-settings`, `.env` in
  `.gitignore` from the first commit, `.env.example` always current
- Commit messages: conventional commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`)

## Hardware abstraction rule
Nothing in `backend/` or `ai/` imports a hardware-specific library directly —
everything goes through `hal/interfaces.py`. A working `hal/simulator/`
must always exist, selected via `SIMULATE_HARDWARE`. The sensor/actuator set
is exactly what the paper describes — no more:
- `CameraSensor` (RGB frames for detection)
- `IMUSensor` (pitch/roll tilt, heading)
- `WheelOdometrySensor` (per-wheel commanded vs. observed speed — used for
  both slip estimation and dead-reckoning position; there is no GNSS/RTK
  in this paper's scope, so position is odometry-derived, not GPS-derived)
- `DriveActuator` (per-wheel speed command — 4 independently driven wheels,
  not a simple left/right pair, per the rocker-suspension chassis)
- `SprayActuator` — **simulated/logged-only in this phase, per the scope
  boundary above, in both `hal/simulator/` and `hal/real/`**
- `EStop`

## Safety- and research-scope-relevant logic
- Any code path that would trigger a real spray decision must log the
  decision (what, where in the field, confidence, timestamp) and call only
  the simulated actuator — never wire this to real actuation hardware in
  this phase.
- The uncertainty gate is exactly two criteria, both required, per the
  paper: (1) semantic novelty — max cosine similarity between the candidate
  region embedding and every registered class prototype falls below a tuned
  threshold, and (2) temporal consistency — the candidate is detected across
  N ≥ 3 consecutive frames within a bounded spatial neighborhood. Don't
  simplify this to one criterion.
- The terrain-aware extension suppresses BOTH novel-species confirmation
  prompts AND spray-trigger decisions when instantaneous tilt or wheel-slip
  exceeds a tuned threshold, queuing the affected frame for re-evaluation
  once the platform stabilizes — never dropping it silently.
- Default behavior on any uncertainty (lost MQTT connection, HAL fault,
  watchdog timeout) is stopped-and-safe, never "continue and hope."

## Security (built in from Phase 2 onward, not retrofitted)
- Every API endpoint validates and bounds-checks input via Pydantic.
- MQTT and the dashboard/API are authenticated and TLS-only outside local
  `SIMULATE_HARDWARE=true` dev.
- CI runs dependency vulnerability scanning (`pip-audit`, `npm audit`) and
  secret scanning (e.g. gitleaks) on every push; high/critical findings fail
  the build.

## Reliability
- Every `hal/real/` sensor/actuator call handles a hardware fault without
  crashing the process — degrade that one subsystem, keep the rest running.
- A watchdog restarts a crashed backend/inference service automatically and
  logs the cause.
- Power-loss recovery: the system must come back up in a safe, consistent
  state after power loss mid-spray-decision or mid-adaptation-event — no
  half-written rows, no corrupted model/adapter files.

## Observability
- Structured (JSON) logs only — every line carries rover_id, timestamp,
  component, severity.
- Every adaptation event, spray decision, and terrain-gate suppression logs
  enough context to reconstruct "why did it do that" afterward.
- Prometheus metrics include at minimum: inference latency, detections/min,
  spray-decision rate, terrain-gate suppression rate, adaptation-event rate
  and latency by path (fast/slow/TANO-fallback).

## Definition of done (every phase)
- `docker-compose up` with `SIMULATE_HARDWARE=true` runs the full stack, no
  manual steps.
- Tests pass (pytest for backend/ai, the frontend's own runner for UI).
- A README in the relevant subfolder explains how to run/test it in isolation.
- No silent TODOs — implemented, or logged in `docs/BACKLOG.md`.

