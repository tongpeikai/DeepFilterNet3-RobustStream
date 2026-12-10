from __future__ import annotations

import asyncio
import json
from io import BytesIO
from typing import Protocol

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

from .backends import IdentityProcessor
from .engine import BackpressureError, SessionManager


class AudioEnhancer(Protocol):
    sample_rate: int
    backend_name: str

    def enhance(self, samples: np.ndarray) -> np.ndarray: ...


def create_app(
    manager: SessionManager | None = None, enhancer: AudioEnhancer | None = None
) -> FastAPI:
    manager = manager or SessionManager(IdentityProcessor)
    app = FastAPI(title="DeepFilterNet3-RobustStream", version="0.1.0")
    app.state.sessions = manager
    app.state.enhancer = enhancer

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/status")
    async def status() -> dict[str, str | bool]:
        return {
            "stream_backend": manager._factory.__name__
            if hasattr(manager._factory, "__name__")
            else type(manager._factory).__name__,
            "offline_enhancement": enhancer is not None,
            "offline_backend": enhancer.backend_name if enhancer else "disabled",
            "streaming_semantics": "backend-defined; context backend is not exact recurrent DF3",
        }

    @app.post("/v1/enhance")
    async def enhance_file(request: Request) -> Response:
        if enhancer is None:
            raise HTTPException(503, "DF3 offline enhancer is not configured")
        body = await request.body()
        try:
            audio, sample_rate = sf.read(BytesIO(body), dtype="float32", always_2d=True)
        except Exception as exc:
            raise HTTPException(400, f"invalid audio file: {exc}") from exc
        if sample_rate != enhancer.sample_rate:
            raise HTTPException(400, f"expected {enhancer.sample_rate} Hz audio")
        mono = audio.mean(axis=1)
        output = await asyncio.to_thread(enhancer.enhance, mono)
        encoded = BytesIO()
        sf.write(encoded, output, sample_rate, format="WAV", subtype="FLOAT")
        return Response(encoded.getvalue(), media_type="audio/wav")

    @app.websocket("/v1/stream")
    async def stream(websocket: WebSocket) -> None:
        await websocket.accept()
        session_id = await manager.create()
        await websocket.send_json(
            {"event": "ready", "session_id": session_id, "sample_rate": 48_000}
        )
        try:
            while True:
                message = await websocket.receive()
                if message.get("bytes") is not None:
                    raw = message["bytes"]
                    if len(raw) % 4:
                        await websocket.send_json({"event": "error", "detail": "unaligned float32"})
                        continue
                    chunk = np.frombuffer(raw, dtype="<f4").copy()
                    try:
                        output = await manager.process(session_id, chunk)
                        await websocket.send_bytes(output.astype("<f4", copy=False).tobytes())
                    except BackpressureError as exc:
                        await websocket.send_json({"event": "backpressure", "detail": str(exc)})
                elif message.get("text") is not None:
                    command = json.loads(message["text"])
                    if command.get("event") == "reset":
                        await manager.reset(session_id)
                        await websocket.send_json({"event": "reset"})
                    elif command.get("event") == "stats":
                        await websocket.send_json(
                            {"event": "stats", "data": manager.stats(session_id)}
                        )
                    elif command.get("event") == "close":
                        await websocket.send_json({"event": "closed"})
                        break
        except WebSocketDisconnect:
            pass
        finally:
            await asyncio.shield(manager.close(session_id))

    return app


app = create_app()
