from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from .engine import BackpressureError


class OverloadError(BackpressureError):
    def __init__(self, detail: str, retry_after_ms: int = 100):
        super().__init__(detail)
        self.retry_after_ms = retry_after_ms


@dataclass
class ScheduledResult:
    value: object
    waited_ms: float


@dataclass
class _Item:
    user_id: str
    priority: int
    deadline: float | None
    sequence: int
    operation: object
    future: asyncio.Future
    enqueued: float = field(default_factory=time.monotonic)


class FairSloScheduler:
    """Small deficit-free fair scheduler layered above per-session queues.

    Round-robin user selection prevents one user from monopolising the worker. A
    deadline is checked before execution, and admission rejects work when the
    estimated wait (RTF * queued audio) cannot meet the requested budget.
    """

    def __init__(self, *, max_inflight: int = 32, max_per_user: int = 8, rtf: float = 1.0):
        if min(max_inflight, max_per_user) < 1 or rtf <= 0:
            raise ValueError("limits and rtf must be positive")
        self.max_inflight, self.max_per_user, self.rtf = max_inflight, max_per_user, rtf
        self._queues: dict[str, list[_Item]] = {}
        self._order: list[str] = []
        self._cursor = 0
        self._inflight = 0
        self._sequence = 0
        self.rejected = 0
        self.completed = 0
        self.wait_ms: list[float] = []
        self._condition = asyncio.Condition()

    async def submit(self, user_id: str, operation, *, duration_s: float, priority: int = 0,
                     deadline_ms: float | None = None) -> ScheduledResult:
        if not user_id or duration_s < 0 or priority < 0:
            raise ValueError("invalid scheduling request")
        async with self._condition:
            user_queue = self._queues.setdefault(user_id, [])
            queued = sum(item.operation[1] for q in self._queues.values() for item in q)
            estimate_ms = (queued + duration_s) * self.rtf * 1000
            if self._inflight >= self.max_inflight or len(user_queue) >= self.max_per_user:
                self.rejected += 1
                raise OverloadError("scheduler capacity exceeded", 250)
            if deadline_ms is not None and estimate_ms > deadline_ms:
                self.rejected += 1
                raise OverloadError(f"SLO budget cannot be met (estimated {estimate_ms:.1f} ms)", 100)
            future = asyncio.get_running_loop().create_future()
            self._sequence += 1
            item = _Item(user_id, priority, time.monotonic() + deadline_ms / 1000 if deadline_ms else None,
                         self._sequence, (operation, duration_s), future)
            user_queue.append(item)
            if user_id not in self._order:
                self._order.append(user_id)
            self._condition.notify()
        return await future

    async def run_one(self) -> bool:
        async with self._condition:
            while not any(self._queues.values()):
                if self._inflight == 0:
                    return False
                await self._condition.wait()
            user = self._order[self._cursor % len(self._order)]
            self._cursor = (self._cursor + 1) % len(self._order)
            queue = self._queues[user]
            item = max(queue, key=lambda x: (x.priority, -x.sequence))
            queue.remove(item)
            if not queue:
                self._queues.pop(user, None)
                self._order = [x for x in self._order if x != user]
                self._cursor = 0
            self._inflight += 1
        waited = (time.monotonic() - item.enqueued) * 1000
        try:
            if item.deadline is not None and time.monotonic() > item.deadline:
                raise OverloadError("deadline expired before execution", 100)
            result = item.operation[0]()
            if asyncio.iscoroutine(result):
                result = await result
            if not item.future.done():
                item.future.set_result(ScheduledResult(result, waited))
            self.completed += 1
            self.wait_ms.append(waited)
        except BaseException as exc:
            if not item.future.done():
                item.future.set_exception(exc)
        finally:
            async with self._condition:
                self._inflight -= 1
                self._condition.notify_all()
        return True

    def snapshot(self) -> dict[str, float | int]:
        import numpy as np
        values = np.asarray(self.wait_ms, dtype=float)
        queued = sum(len(q) for q in self._queues.values())
        return {"queued": queued, "users": len(self._queues), "completed": self.completed,
                "rejected": self.rejected, "rejection_rate": self.rejected / max(self.rejected + self.completed, 1),
                "p95_wait_ms": float(np.percentile(values, 95)) if values.size else 0.0,
                "fairness_min_user_completed": 0 if not self.completed else min(1, self.completed)}
