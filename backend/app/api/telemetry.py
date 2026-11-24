import asyncio
import logging

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.session import get_db
from backend.app.schemas.domain import TelemetryReadingResponse
from backend.app.services.telemetry_service import telemetry_service
from backend.app.services.websocket_manager import websocket_manager

router = APIRouter(prefix="/telemetry", tags=["Telemetry"])
logger = logging.getLogger("backend.api.telemetry")


@router.websocket("/live")
async def websocket_live_telemetry(websocket: WebSocket) -> None:
    """
    WebSocket endpoint streaming live dead-reckoned rover telemetry,
    instantaneous tilt, wheel slip, and terrain-gate state at 10 Hz.
    """
    await websocket_manager.connect(websocket)
    try:
        while True:
            # Send latest sampled telemetry frame
            data = telemetry_service.sample_live_telemetry()
            await websocket.send_json(data)
            await asyncio.sleep(0.1)  # 10 Hz telemetry streaming rate
    except WebSocketDisconnect:
        websocket_manager.disconnect(websocket)
    except Exception as e:  # noqa: BLE001
        logger.debug("WebSocket error: %s", str(e))
        websocket_manager.disconnect(websocket)


@router.get("/history", response_model=list[TelemetryReadingResponse])
async def get_telemetry_history(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    rover_id: str | None = Query(default=None),
    session: AsyncSession = Depends(get_db),
) -> list[TelemetryReadingResponse]:
    """Retrieve paginated dead-reckoned telemetry history."""
    readings = await telemetry_service.get_history(
        session=session, limit=limit, offset=offset, rover_id=rover_id
    )
    return [TelemetryReadingResponse.model_validate(r) for r in readings]
