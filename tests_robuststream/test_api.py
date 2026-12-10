from io import BytesIO

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from robuststream.api import create_app


class GainEnhancer:
    sample_rate = 48_000
    backend_name = "test-gain"

    def enhance(self, samples):
        return samples * 0.5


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


def test_audio_upload_runs_configured_enhancer():
    client = TestClient(create_app(enhancer=GainEnhancer()))
    audio = np.linspace(-1, 1, 480, dtype=np.float32)
    source = BytesIO()
    sf.write(source, audio, 48_000, format="WAV", subtype="FLOAT")
    response = client.post("/v1/enhance", content=source.getvalue())
    assert response.status_code == 200
    output, sample_rate = sf.read(BytesIO(response.content), dtype="float32")
    assert sample_rate == 48_000
    np.testing.assert_allclose(output, audio * 0.5, atol=1e-6)
