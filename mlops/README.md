# Edge Weed — MLOps & Observability

This directory contains pre-provisioned observability and model lifecycle
configuration for Edge Weed.

## Components

- **Prometheus** (`prometheus/prometheus.yml`, `prometheus/alerts.yml`):
  Scrapes `GET /metrics` from the FastAPI backend every 5 seconds and evaluates
  alerts for pipeline uptime, MQTT broker connectivity, and telemetry polling
  frequency.
- **Grafana** (`grafana/provisioning/`, `grafana/dashboards/edgeweed_overview.json`):
  Provisioned as code with a default Prometheus datasource (`uid: prometheus`)
  and the *Edge Weed Platform Overview* dashboard (no manual UI setup needed).
- **MLflow** (`docker-compose.yml` service `mlflow`):
  Tracks offline teacher-student distillation runs from `ai/training/distill.py`
  and registers exported ONNX student versions (`yolov8n_distilled`).

## Running in Isolation

```bash
docker compose up -d mlflow prometheus grafana
```

- **MLflow UI**: http://localhost:5000
- **Prometheus UI**: http://localhost:9090
- **Grafana UI**: http://localhost:3001 (`admin` / `admin`)
