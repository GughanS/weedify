import json
import logging
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger("backend.services.websocket")


class WebSocketManager:
    """Manages active live telemetry WebSocket client connections."""

    def __init__(self) -> None:
        self.active_connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket) -> None:
        """Accept and register new WebSocket subscriber."""
        await websocket.accept()
        self.active_connections.add(websocket)
        logger.info(
            "New WebSocket client connected. Total active: %d",
            len(self.active_connections),
        )

    def disconnect(self, websocket: WebSocket) -> None:
        """Unregister disconnected WebSocket client."""
        self.active_connections.discard(websocket)
        logger.info(
            "WebSocket client disconnected. Total active: %d",
            len(self.active_connections),
        )

    async def broadcast_telemetry(self, data: dict[str, Any]) -> None:
        """Broadcast live telemetry JSON to all connected clients."""
        if not self.active_connections:
            return

        message = json.dumps(data)
        disconnected = set()

        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except Exception:  # noqa: BLE001
                disconnected.add(connection)

        for dead in disconnected:
            self.disconnect(dead)


websocket_manager = WebSocketManager()
