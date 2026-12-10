# Edge Weed

**Field-Adaptive Open-Vocabulary Weed Detection: Closed-Loop, Connectivity-Free Learning of Novel Species on Edge Hardware**

Edge Weed is an offline-first embedded perception and rover control platform targeting the **NVIDIA Jetson Orin Nano (8 GB, 67 TOPS INT8)** mounted on a 4-wheel independent rocker-suspension agricultural chassis. An open-vocabulary teacher (**CLIP ViT-B/16 + Grounding DINO**) is distilled offline into a lightweight **YOLOv8n** student projection head, allowing the rover to detect known species, flag novel plants via a dual-criterion uncertainty gate, and learn previously unseen species in the field through **single-tap, non-expert operator confirmation** — without cloud connectivity, full retraining, or manual bounding-box annotation.

---

## Ethical & Research Scope Boundary

> **No Physical Herbicide Application or Autonomous Actuation**  
> Per the paper's Ethical Considerations section, this research phase performs **detection, uncertainty gating, decision evaluation, and audit logging only**. `SprayActuator` remains strictly **simulated/logged-only** in both `hal/simulator/` and `hal/real/`. No physical spray solenoid, pump, or herbicide hardware is wired or actuated.

---

## System Architecture

```mermaid
flowchart LR
    subgraph FieldHardware ["HAL (hal/interfaces.py -> simulator/ | real/)"]
        CAM[CameraSensor RGB]
        IMU[IMUSensor Pitch/Roll/Heading]
        ODOM[4-Wheel Odometry Dead-Reckoning]
        DRIVE[4-Wheel DriveActuator + EStop]
        SPRAY[SprayActuator Logged-Only Audit]
    end

    subgraph PerceptionAndAdaptation ["AI Perception & Dual-Path Adaptation (ai/)"]
        DET[OpenVocabularyDetector YOLOv8n ONNX]
        TG[TerrainGate Tilt > 15° or Slip > 25%]
        NG[NoveltyGate Cosine < 0.65 AND N >= 3 Frames]
        FAST[Fast Path: PrototypeStore O1]
        SLOW[Slow Path: Rank-8 Adapter + TANO Fallback]
    end

    subgraph EdgeBackend ["Backend & Watchdog (backend/)"]
        WD[Watchdog Auto-Restart + JSON Logs]
        API[FastAPI REST + WebSocket 10 Hz]
        DB[(PostgreSQL / SQLite)]
        MQTT[Authenticated Mosquitto MQTT]
    end

    subgraph ConsoleAndMLOps ["Mission Console & MLOps (frontend/, mlops/)"]
        UI[Next.js Field-Robotics Console]
        MLF[MLflow Model Registry]
        PROM[Prometheus + Grafana]
    end

    CAM --> DET --> TG
    IMU --> TG
    ODOM --> TG
    TG -->|Stable| NG
    TG -->|Unstable: Suppress & Queue| API
    NG -->|Known Class| SPRAY
    NG -->|Novel Candidate| UI
    UI -->|Single-Tap Confirm| API
    API --> FAST --> NG
    API --> SLOW
    WD --> API --> DB
    API --> MQTT
    API --> UI
    API --> PROM
    MLF --> DET
```

---

## Tech Stack

- **Backend**: Python 3.11+, FastAPI, SQLAlchemy 2.0 (async), Pydantic v2, PostgreSQL (production/Docker) / SQLite (local tests)
- **Messaging**: Authenticated Mosquitto MQTT (`paho-mqtt`, anonymous access disabled) + 10 Hz WebSocket bridge
- **AI / Perception**: PyTorch (offline Colab/Kaggle teacher distillation), ONNX Runtime (edge student inference), `PrototypeStore` (fast path), rank-8 ridge-regression `SlowInjectionPath`, backprop-free `TANOFallback`
- **Hardware Abstraction (`hal/`)**: Strictly decoupled sensor/actuator interfaces with deterministic `TerrainProfile` simulator (`flat`, `rutted`, `muddy`), odometry-derived dead-reckoning (no GPS/GNSS), and fault-isolated `hal/real/` Jetson stubs
- **Frontend**: Next.js 16 (App Router), TypeScript (strict), Tailwind CSS v4, Framer Motion (dedicated species-confirmation transition), custom field-robotics instrumentation UI
- **MLOps & Reliability**: MLflow registry client with version rollback, Prometheus `/metrics` + alert rules, Grafana provisioned as code, `backend.watchdog` auto-restart supervisor, `fsync` + `os.replace` atomic checkpoints

---

## Simulated vs. Real Components

| Subsystem | Simulated Mode (`SIMULATE_HARDWARE=true`) | Real Hardware Mode (`SIMULATE_HARDWARE=false`) |
|---|---|---|
| `CameraSensor` | Deterministic synthetic RGB frames (`hal/simulator/`) | `RealCameraSensor` V4L2/GStreamer hook with fault degradation (`hal/real/`) |
| `IMUSensor` | Terrain-perturbed pitch, roll, tilt, heading | `RealIMUSensor` I2C hook returning last-known good data on fault |
| `WheelOdometrySensor` | 4-wheel slip model + dead-reckoning `(x, y)` (no GPS) | `RealWheelOdometrySensor` encoder hook with fault degradation |
| `DriveActuator` & `EStop` | 4-wheel speed clamp + E-stop lockout | `RealDriveActuator` / `RealEStop` failing safe (`EStop=True`) on fault |
| `SprayActuator` | **Simulated / logged-only audit records** | **Simulated / logged-only audit records (no physical actuation)** |
| `OpenVocabularyDetector` | Deterministic synthetic fallback when `.onnx` is absent | ONNX Runtime inference on exported `yolov8n_distilled.onnx` |

---

## Quick Start (Full Stack)

1. **Configure environment**:
   ```bash
   cp .env.example .env
   ```
2. **Launch all 7 services (`postgres`, `mosquitto`, `mlflow`, `backend`, `prometheus`, `grafana`, `frontend`)**:
   ```bash
   docker compose up -d --build
   ```
3. **Open interfaces**:
   - **Mission Console**: http://localhost:3000
   - **FastAPI Swagger Docs**: http://localhost:8000/docs
   - **Health Check**: http://localhost:8000/api/health
   - **Prometheus Metrics**: http://localhost:8000/metrics
   - **Prometheus UI**: http://localhost:9090
   - **Grafana Dashboard** (`admin` / `admin`): http://localhost:3001
   - **MLflow Registry**: http://localhost:5000

---

## Offline Distillation Workflow (Colab / Kaggle)

Student training runs offline on GPU nodes (not on the Jetson rover) via [ai/training/distill.py](ai/training/distill.py):

1. Extract crop bounding boxes with Grounding DINO and 512-d target embeddings $z_t$ with CLIP ViT-B/16, paired with YOLOv8n bottleneck features.
2. Train the linear projection head using the paper's combined $L_1$ + cosine loss:
   $$\mathcal{L}_{\text{distill}} = \|z_s - z_t\|_1 + (1 - \cos(z_s, z_t))$$
3. Export opset-17 ONNX and optionally log/register to MLflow:
   ```bash
   python -m ai.training.distill \
     --data_dir /data/weed_crops \
     --output_dir models/ \
     --epochs 50 \
     --mlflow_uri http://localhost:5000
   ```
4. Deploy/promote the exported `yolov8n_distilled.onnx` via MLflow or `POST /api/models/register` (and roll back anytime via `POST /api/models/rollback`).

---

## Verification & Testing

- **Full test suite (API, HAL, AI, reliability, chaos, load)**:
  ```bash
  pytest -v
  ```
- **Staging Docker integration profile**:
  ```bash
  docker compose --profile staging run --rm staging-integration
  ```
- **Sustained load benchmark**:
  ```bash
  python -m scripts.load_test --iterations 300 --live-url http://localhost:8000
  ```
- **Linters & security scans**:
  ```bash
  black --check backend ai hal scripts
  ruff check backend ai hal scripts
  pip-audit -r backend/requirements.txt
  cd frontend && npx tsc --noEmit && npm audit --audit-level=high
  ```
- **Production Readiness Audit**: See [docs/PRODUCTION_READINESS.md](docs/PRODUCTION_READINESS.md).
