from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import numpy as np

from robuststream.scheduler import FairSloScheduler, OverloadError


async def main() -> None:
    scheduler = FairSloScheduler(max_inflight=4, max_per_user=8, rtf=0.5)
    completed: dict[str, int] = {"alice": 0, "bob": 0, "carol": 0}
    accepted = rejected = 0
    tasks = []
    started = time.perf_counter()
    for user in completed:
        for _ in range(20):
            async def operation(user=user):
                await asyncio.sleep(0.001)
                completed[user] += 1
            tasks.append(asyncio.create_task(scheduler.submit(user, operation, duration_s=0.01, deadline_ms=500)))
    while not all(task.done() for task in tasks):
        await asyncio.sleep(0)
        if await scheduler.run_one():
            pass
    results = await asyncio.gather(*tasks, return_exceptions=True)
    accepted = sum(not isinstance(x, Exception) for x in results)
    rejected = sum(isinstance(x, OverloadError) for x in results)
    wall = time.perf_counter() - started
    snapshot = scheduler.snapshot()
    output = {
        "users": len(completed), "submitted": len(tasks), "accepted": accepted,
        "rejected": rejected, "completed_by_user": completed,
        "wall_s": wall, "throughput_tasks_per_s": accepted / wall,
        "p95_queue_wait_ms": snapshot["p95_wait_ms"],
        "rejection_rate": snapshot["rejection_rate"],
        "max_inflight": scheduler.max_inflight, "max_per_user": scheduler.max_per_user,
    }
    path = Path("experiments/inference/scheduler_pressure.json")
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
