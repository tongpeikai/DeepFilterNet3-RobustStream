from __future__ import annotations

import asyncio
import json

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .backends import IdentityProcessor
from .engine import BackpressureError, SessionManager


def create_app(manager: SessionManager | None = None) -> FastAPI:
    manager = manager or SessionManager(IdentityProcessor)
    app = FastAPI(title="DeepFilterNet3-RobustStream", version="0.1.0")
    app.state.sessions = manager

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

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
