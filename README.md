# Edge Weed

> **Field-Adaptive Open-Vocabulary Weed Detection: Closed-Loop, Connectivity-Free Learning of Novel Species on Edge Hardware**

Edge Weed is an embedded AI perception and field-adaptation platform designed for low-power edge compute (NVIDIA Jetson Orin Nano, 8GB, 67 TOPS INT8). It distills an open-vocabulary teacher (CLIP ViT-B/16 + Grounding DINO) into a quantized YOLOv8n student and enables single-tap, non-expert operator confirmation of previously unseen weed species directly in the field without cloud connectivity or retraining.

---

## Scope Boundary & Research Ethics

Per the paper's Ethical Considerations section:
- This research phase involves **no herbicide application** and **no autonomous machinery actuation**.
- The system evaluates, decides, and logs what it would spray.
- The physical `SprayActuator` remains **simulated/logged-only** in both `hal/simulator/` and `hal/real/`.

---

## Platform Architecture

```
edge-weed/
├── backend/            # FastAPI, SQLAlchemy, Pydantic v2, PostgreSQL / SQLite, Alembic
├── ai/                 # Student ONNX inference, dual-path adaptation (fast prototype + slow LoRA), gating
├── hal/                # Hardware Abstraction Layer (sensors, actuators, terrain profiles)
├── frontend/           # Next.js App Router, TypeScript, Tailwind CSS, Space Grotesk / IBM Plex Sans
├── mlops/              # MLflow model registry, Prometheus metrics, Grafana dashboards
├── mosquitto/          # Authenticated MQTT broker
└── docs/               # Architecture specification (SPEC.md) and backlog (BACKLOG.md)
```

---

## Quick Start (Local Development)

### 1. Prerequisites
- Docker & Docker Compose
- Python 3.11+ (or `uv`)
- Node.js 20+

### 2. Environment Setup
```bash
cp .env.example .env
```

### 3. Run with Docker Compose
```bash
docker-compose up --build
```

Services exposed:
- **Mission Console**: [http://localhost:3000](http://localhost:3000)
- **API Documentation**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Endpoint**: [http://localhost:8000/api/health](http://localhost:8000/api/health)
- **Prometheus Metrics**: [http://localhost:8000/metrics](http://localhost:8000/metrics)
- **MLflow Tracking**: [http://localhost:5000](http://localhost:5000)
- **Grafana Dashboard**: [http://localhost:3001](http://localhost:3001) (admin / admin)
- **MQTT Broker**: `localhost:1883` (authenticated)

---

## Testing & Verification

Run backend unit tests:
```bash
pytest backend/tests -v
```

Lint and formatting checks:
```bash
black --check backend
ruff check backend
```

