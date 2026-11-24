import json
import logging
from typing import Any

import paho.mqtt.client as mqtt

from backend.app.core.config import settings

logger = logging.getLogger("backend.services.mqtt")


class MQTTService:
    """
    Authenticated MQTT bridge service.
    Ensures authenticated credentials are used and handles broker disconnects gracefully.
    """

    TELEMETRY_TOPIC = "edgeweed/rover/telemetry"
    COMMAND_TOPIC = "edgeweed/rover/commands"

    def __init__(self) -> None:
        self.client: mqtt.Client | None = None
        self.is_connected = False
        self._init_client()

    def _init_client(self) -> None:
        try:
            # Use MQTT v5 / v3.1.1 client
            self.client = mqtt.Client(
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                client_id=f"edgeweed_backend_{settings.ROVER_ID}",
            )
            self.client.username_pw_set(
                username=settings.MQTT_USERNAME,
                password=settings.MQTT_PASSWORD,
            )

            self.client.on_connect = self._on_connect
            self.client.on_disconnect = self._on_disconnect

        except Exception as e:  # noqa: BLE001
            logger.error(
                "Failed to initialize MQTT client: %s. Operating in disconnected mode.",
                str(e),
            )
            self.client = None

    def start(self) -> None:
        """Start non-blocking background connection loop."""
        if not self.client:
            return

        try:
            logger.info(
                "Connecting to authenticated MQTT broker at %s:%d as %s...",
                settings.MQTT_BROKER_HOST,
                settings.MQTT_BROKER_PORT,
                settings.MQTT_USERNAME,
            )
            self.client.connect_async(
                host=settings.MQTT_BROKER_HOST,
                port=settings.MQTT_BROKER_PORT,
                keepalive=60,
            )
            self.client.loop_start()
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "MQTT broker unavailable on startup: %s. Will retry in background.",
                str(e),
            )
            self.is_connected = False

    def stop(self) -> None:
        """Stop MQTT client loop cleanly."""
        if self.client:
            try:
                self.client.loop_stop()
                self.client.disconnect()
            except Exception as e:  # noqa: BLE001
                logger.error("Error stopping MQTT client: %s", str(e))

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: Any,
        flags: Any,
        rc: Any,
        properties: Any = None,
    ) -> None:
        if rc == 0:
            self.is_connected = True
            logger.info("Successfully authenticated and connected to MQTT broker.")
        else:
            self.is_connected = False
            logger.warning("MQTT broker connection refused with return code: %s", rc)

    def _on_disconnect(
        self,
        client: mqtt.Client,
        userdata: Any,
        disconnect_flags: Any,
        rc: Any = None,
        properties: Any = None,
    ) -> None:
        self.is_connected = False
        logger.warning("Disconnected from MQTT broker (rc: %s).", rc)

    def publish_telemetry(self, payload: dict[str, Any]) -> bool:
        """Publish telemetry JSON payload to authenticated broker."""
        if not self.client or not self.is_connected:
            return False

        try:
            msg = json.dumps(payload)
            info = self.client.publish(self.TELEMETRY_TOPIC, msg, qos=1)
            return info.rc == mqtt.MQTT_ERR_SUCCESS
        except Exception as e:  # noqa: BLE001
            logger.error("Failed to publish telemetry to MQTT: %s", str(e))
            return False


mqtt_service = MQTTService()
