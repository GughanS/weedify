import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ai.adaptation.prototype_store import prototype_store
from ai.adaptation.slow_injection import slow_injection_path
from backend.app.api import (
    adaptation_router,
    config_router,
    detections_router,
    health_router,
    models_router,
    rover_router,
    spray_router,
    telemetry_router,
)
from backend.app.core.config import settings
from backend.app.core.logging import setup_logging
from backend.app.core.persistence import recover_in_progress_state
from backend.app.core.runtime_config import runtime_config
from backend.app.db.base import Base
from backend.app.db.session import async_session_maker, engine
from backend.app.services.mqtt_service import mqtt_service
from backend.app.services.telemetry_service import telemetry_service

logger = logging.getLogger("backend.main")


async def background_telemetry_loop() -> None:
    """Background task continuously sampling HAL, streaming to WebSockets, and publishing to MQTT."""
    logger.info("Starting background telemetry polling loop at 10 Hz.")
    while True:
        try:
            async with async_session_maker() as session:
                await telemetry_service.step_and_broadcast(db_session=session)
        except asyncio.CancelledError:
            break
        except Exception as e:  # noqa: BLE001
            logger.error("Error in background telemetry loop: %s", str(e))

        await asyncio.sleep(0.1)  # 10 Hz


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    # Startup: configure structured logging
    setup_logging()
    logger.info("Starting Edge Weed Backend (Rover ID: %s)", settings.ROVER_ID)

    # Load externalized runtime thresholds
    runtime_config.reload()

    # Initialize database tables and execute power-loss state recovery
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    state_dir = Path("models/state")
    async with async_session_maker() as session:
        await recover_in_progress_state(session=session, state_dir=state_dir)

    prototype_store.load_safe(state_dir / "prototypes.json")
    slow_injection_path.adapter.load_safe(state_dir / "adapter.npz")

    # Connect to authenticated MQTT broker
    mqtt_service.start()

    # Launch background telemetry polling task
    telemetry_task = asyncio.create_task(background_telemetry_loop())

    yield

    # Shutdown
    logger.info("Shutting down Edge Weed Backend...")
    telemetry_task.cancel()
    try:
        await telemetry_task
    except asyncio.CancelledError:
        pass

    mqtt_service.stop()
    await engine.dispose()


app = FastAPI(
    title="Edge Weed API",
    description=(
        "Field-Adaptive Open-Vocabulary Weed Detection edge platform API. "
        "Strictly adheres to research scope: spray decisions are simulated/logged-only."
    ),
    version="0.2.0",
    lifespan=lifespan,
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Prometheus metrics scrape endpoint
@app.get("/metrics", tags=["Observability"], include_in_schema=True)
async def prometheus_metrics() -> Response:
    """Expose Prometheus metrics in OpenMetrics/text exposition format."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# Register API routers under /api
app.include_router(health_router, prefix="/api")
app.include_router(telemetry_router, prefix="/api")
app.include_router(rover_router, prefix="/api")
app.include_router(detections_router, prefix="/api")
app.include_router(adaptation_router, prefix="/api")
app.include_router(spray_router, prefix="/api")
app.include_router(models_router, prefix="/api")
app.include_router(config_router, prefix="/api")
