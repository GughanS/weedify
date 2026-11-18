# Edge Weed — Backend

FastAPI backend service running the edge platform API, database access, telemetry streaming, and decision logging.

## Requirements
- Python 3.11+
- Virtual environment (`venv` or `uv`)

## Local Setup & Run

1. Create and activate a virtual environment:
   ```bash
   uv venv --python 3.11
   .venv\Scripts\activate   # Windows
   # or: source .venv/bin/activate  # Linux/macOS
   ```

2. Install dependencies:
   ```bash
   uv pip install -r requirements.txt
   ```

3. Ensure `.env` is configured (copy from `.env.example` at root if needed):
   ```bash
   cp ../.env.example .env
   ```

4. Run the development server:
   ```bash
   uvicorn backend.app.main:app --reload --port 8000
   ```

5. Access interactive API documentation:
   - OpenAPI Swagger UI: `http://localhost:8000/docs`
   - Health check: `http://localhost:8000/api/health`
   - Prometheus metrics: `http://localhost:8000/metrics`

## Running Tests

Run the test suite with pytest:
```bash
pytest backend/tests -v
```

Linting and code style checks:
```bash
ruff check backend
black --check backend
```

