from io import BytesIO

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from robuststream.api import create_app
from robuststream.protocol import StreamProtocolV2
from robuststream.scheduler import FairSloScheduler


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


def test_v2_protocol_accepts_sequence_and_reset():
    client = TestClient(create_app())
    with client.websocket_connect("/v1/stream") as socket:
        socket.receive_json()
        socket.send_json({"event": "start", "protocol": 2, "sample_rate": 48_000, "channels": 1})
        assert socket.receive_json()["event"] == "protocol_ready"
        socket.send_bytes(StreamProtocolV2.encode(0, 100, np.ones(8, np.float32)))
        assert len(socket.receive_bytes()) == 32
        socket.send_json({"event": "reset"})
        assert socket.receive_json()["event"] == "reset"


def test_v2_protocol_reports_duplicate_and_missing_chunks():
    client = TestClient(create_app())
    with client.websocket_connect("/v1/stream") as socket:
        socket.receive_json()
        socket.send_json({"event": "start", "protocol": 2, "sample_rate": 48_000})
        socket.receive_json()
        socket.send_bytes(StreamProtocolV2.encode(0, 100, np.ones(8, np.float32)))
        socket.receive_bytes()
        socket.send_bytes(StreamProtocolV2.encode(0, 200, np.ones(8, np.float32)))
        assert socket.receive_json()["event"] == "protocol_error"
        socket.send_bytes(StreamProtocolV2.encode(2, 300, np.ones(8, np.float32)))
        assert socket.receive_json()["event"] == "protocol_error"


def test_v2_protocol_rejects_wrong_format_before_audio_processing():
    client = TestClient(create_app())
    with client.websocket_connect("/v1/stream") as socket:
        socket.receive_json()
        socket.send_json({"event": "start", "protocol": 2, "sample_rate": 16_000})
        message = socket.receive_json()
        assert message["event"] == "protocol_error"
        assert message["recoverable"] is False


def test_websocket_audio_is_accounted_by_scheduler():
    scheduler = FairSloScheduler(max_inflight=2, max_per_user=2)
    app = create_app(scheduler=scheduler)
    client = TestClient(app)
    with client.websocket_connect("/v1/stream?user_id=alice") as socket:
        socket.receive_json()
        socket.send_bytes(np.ones(16, dtype="<f4").tobytes())
        np.frombuffer(socket.receive_bytes(), dtype="<f4")
        socket.send_json({"event": "close"})
        socket.receive_json()
    snapshot = scheduler.snapshot()
    assert snapshot["completed"] == 1
    assert snapshot["rejected"] == 0
