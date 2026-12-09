from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np


class StreamProcessor(Protocol):
    sample_rate: int

    def process(self, samples: np.ndarray) -> np.ndarray: ...

    def flush(self) -> np.ndarray: ...

    def reset(self) -> None: ...


class BackpressureError(RuntimeError):
    """Raised instead of allowing a session queue to grow without bound."""


@dataclass
class SessionStats:
    sample_rate: int = 48_000
    chunks: int = 0
    input_samples: int = 0
    output_samples: int = 0
    rejected_chunks: int = 0
    processing_ms: list[float] = field(default_factory=list)
    created_at: float = field(default_factory=time.monotonic)
    last_activity: float = field(default_factory=time.monotonic)

    def snapshot(self) -> dict[str, float | int]:
        values = np.asarray(self.processing_ms, dtype=np.float64)
        elapsed = max(time.monotonic() - self.created_at, 1e-9)
        audio_s = self.input_samples / self.sample_rate
        total_processing_s = float(values.sum() / 1000) if values.size else 0.0
        return {
            "chunks": self.chunks,
            "input_samples": self.input_samples,
            "output_samples": self.output_samples,
            "rejected_chunks": self.rejected_chunks,
            "mean_ms": float(values.mean()) if values.size else 0.0,
            "p50_ms": float(np.percentile(values, 50)) if values.size else 0.0,
            "p95_ms": float(np.percentile(values, 95)) if values.size else 0.0,
            "p99_ms": float(np.percentile(values, 99)) if values.size else 0.0,
            "rtf": total_processing_s / audio_s if audio_s else 0.0,
            "throughput_audio_s_per_wall_s": audio_s / elapsed,
        }


@dataclass
class _Request:
    samples: np.ndarray
    future: asyncio.Future[np.ndarray]


class _Session:
    def __init__(self, processor: StreamProcessor, queue_size: int):
        self.processor = processor
        self.queue: asyncio.Queue[_Request | None] = asyncio.Queue(maxsize=queue_size)
        self.stats = SessionStats(sample_rate=processor.sample_rate)
        self.closed = False
        self.worker = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            request = await self.queue.get()
            if request is None:
                self.queue.task_done()
                return
            started = time.perf_counter()
            try:
                result = await asyncio.to_thread(self.processor.process, request.samples)
                if result.ndim != 1 or not np.isfinite(result).all():
                    raise ValueError("processor returned invalid audio")
                self.stats.chunks += 1
                self.stats.input_samples += request.samples.size
                self.stats.output_samples += result.size
                request.future.set_result(result)
            except BaseException as exc:
                if not request.future.done():
                    request.future.set_exception(exc)
            finally:
                self.stats.processing_ms.append((time.perf_counter() - started) * 1000)
                self.stats.last_activity = time.monotonic()
                self.queue.task_done()


class SessionManager:
    """Owns isolated processors and bounded queues for concurrent audio sessions."""

    def __init__(
        self,
        processor_factory: Callable[[], StreamProcessor],
        *,
        max_sessions: int = 32,
        queue_size: int = 8,
        idle_timeout_s: float = 60.0,
    ):
        if max_sessions < 1 or queue_size < 1:
            raise ValueError("max_sessions and queue_size must be positive")
        self._factory = processor_factory
        self._max_sessions = max_sessions
        self._queue_size = queue_size
        self._idle_timeout_s = idle_timeout_s
        self._sessions: dict[str, _Session] = {}
        self._lock = asyncio.Lock()

    async def create(self, session_id: str | None = None) -> str:
        async with self._lock:
            if len(self._sessions) >= self._max_sessions:
                raise BackpressureError("maximum concurrent sessions reached")
            session_id = session_id or uuid.uuid4().hex
            if session_id in self._sessions:
                raise ValueError("session already exists")
            self._sessions[session_id] = _Session(self._factory(), self._queue_size)
            return session_id

    async def process(self, session_id: str, samples: np.ndarray) -> np.ndarray:
        session = self._get(session_id)
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("audio must be finite mono float32")
        if session.queue.full():
            session.stats.rejected_chunks += 1
            raise BackpressureError("session queue is full")
        future = asyncio.get_running_loop().create_future()
        session.queue.put_nowait(_Request(np.ascontiguousarray(audio), future))
        return await future

    async def reset(self, session_id: str) -> None:
        session = self._get(session_id)
        await session.queue.join()
        await asyncio.to_thread(session.processor.reset)

    async def close(self, session_id: str) -> np.ndarray:
        async with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return np.empty(0, dtype=np.float32)
        await session.queue.join()
        tail = await asyncio.to_thread(session.processor.flush)
        session.closed = True
        await session.queue.put(None)
        await session.worker
        return np.asarray(tail, dtype=np.float32)

    async def reap_idle(self) -> list[str]:
        now = time.monotonic()
        stale = [
            key
            for key, value in self._sessions.items()
            if now - value.stats.last_activity >= self._idle_timeout_s
        ]
        for key in stale:
            await self.close(key)
        return stale

    def stats(self, session_id: str) -> dict[str, float | int]:
        return self._get(session_id).stats.snapshot()

    def _get(self, session_id: str) -> _Session:
        try:
            return self._sessions[session_id]
        except KeyError as exc:
            raise KeyError(f"unknown session: {session_id}") from exc
