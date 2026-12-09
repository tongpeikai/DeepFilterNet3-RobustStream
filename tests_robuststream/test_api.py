import numpy as np
from fastapi.testclient import TestClient

from robuststream.api import create_app


def test_health_and_websocket_roundtrip():
    client = TestClient(create_app())
    assert client.get("/health").json() == {"status": "ok"}
    audio = np.linspace(-0.5, 0.5, 127, dtype="<f4")
    with client.websocket_connect("/v1/stream") as socket:
        ready = socket.receive_json()
        assert ready["event"] == "ready"
        socket.send_bytes(audio.tobytes())
        output = np.frombuffer(socket.receive_bytes(), dtype="<f4")
        np.testing.assert_array_equal(output, audio)
        socket.send_json({"event": "stats"})
        stats = socket.receive_json()
        assert stats["data"]["input_samples"] == 127
        socket.send_json({"event": "close"})
        assert socket.receive_json()["event"] == "closed"
