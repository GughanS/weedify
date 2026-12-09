FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ /app/backend/
COPY hal/ /app/hal/
COPY ai/ /app/ai/
COPY config/ /app/config/
COPY pytest.ini /app/pytest.ini

EXPOSE 8000

CMD ["python", "-m", "backend.watchdog"]

