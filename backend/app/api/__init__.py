from backend.app.api.adaptation import router as adaptation_router
from backend.app.api.config import router as config_router
from backend.app.api.detections import router as detections_router
from backend.app.api.health import router as health_router
from backend.app.api.models import router as models_router
from backend.app.api.rover import router as rover_router
from backend.app.api.spray import router as spray_router
from backend.app.api.telemetry import router as telemetry_router

__all__ = [
    "adaptation_router",
    "config_router",
    "detections_router",
    "health_router",
    "models_router",
    "rover_router",
    "spray_router",
    "telemetry_router",
]
