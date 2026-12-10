import asyncio
import time

import numpy as np
import pytest

from robuststream.protocol import ProtocolError, StreamProtocolV2
from robuststream.scheduler import FairSloScheduler, OverloadError


def test_protocol_duplicate_missing_timestamp_and_size():
    p = StreamProtocolV2(max_chunk_samples=3)
    p.decode(p.encode(0, 10, np.ones(2, np.float32)))
    with pytest.raises(ProtocolError):
        p.decode(p.encode(0, 20, np.ones(2, np.float32)))
    p.reset()
    with pytest.raises(ProtocolError):
        p.decode(p.encode(1, 10, np.ones(2, np.float32)))
    p.reset()
    p.decode(p.encode(0, 10, np.ones(2, np.float32)))
    with pytest.raises(ProtocolError):
        p.decode(p.encode(1, 10, np.ones(2, np.float32)))
    with pytest.raises(ProtocolError):
        p.reset() or p.decode(p.encode(0, 10, np.ones(4, np.float32)))


def test_protocol_rejects_invalid_float_alignment():
    with pytest.raises(ProtocolError):
        StreamProtocolV2().decode(b"1234567890123456x")


def test_scheduler_fairness_and_no_starvation():
    async def scenario():
        scheduler = FairSloScheduler(max_inflight=8, max_per_user=20)
        seen = []
        tasks = []
        for user in ("a", "b"):
            for _ in range(4):
                tasks.append(asyncio.create_task(scheduler.submit(user, lambda u=user: seen.append(u), duration_s=0.001)))
        await asyncio.sleep(0)
        for _ in range(len(tasks)):
            await scheduler.run_one()
        await asyncio.gather(*tasks)
        assert seen[:2] == ["a", "b"]
        assert set(seen) == {"a", "b"}
    asyncio.run(scenario())


def test_scheduler_deadline_and_capacity_rejection():
    async def scenario():
        scheduler = FairSloScheduler(max_inflight=1, max_per_user=1, rtf=2)
        with pytest.raises(OverloadError):
            await scheduler.submit("a", lambda: None, duration_s=1, deadline_ms=1)
        task = asyncio.create_task(scheduler.submit("a", lambda: None, duration_s=1))
        await asyncio.sleep(0)
        with pytest.raises(OverloadError):
            await scheduler.submit("a", lambda: None, duration_s=1)
        await scheduler.run_one()
        await task
    asyncio.run(scenario())


def test_scheduler_pressure_metrics_are_bounded():
    async def scenario():
        scheduler = FairSloScheduler(max_inflight=4, max_per_user=2)
        task = asyncio.create_task(scheduler.submit("a", lambda: 1, duration_s=0.01))
        await asyncio.sleep(0)
        await scheduler.run_one()
        result = await task
        assert result.waited_ms >= 0
        assert scheduler.snapshot()["completed"] == 1
    asyncio.run(scenario())
