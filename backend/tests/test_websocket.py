from fastapi.testclient import TestClient

from backend.app.main import app


def test_websocket_telemetry_stream():
    """Verify live telemetry WebSocket streaming."""
    client = TestClient(app)
    with client.websocket_connect("/api/telemetry/live") as websocket:
        # Receive first telemetry frame
        data = websocket.receive_json()
        assert "rover_id" in data
        assert "pos_x" in data
        assert "pos_y" in data
        assert "tilt_deg" in data
        assert "wheel_slip_pct" in data
        assert "terrain_gate_active" in data
        assert isinstance(data["terrain_gate_active"], bool)
        assert "connectivity_status" in data
