import asyncio
import time

import numpy as np
import pytest

from robuststream.backends import IdentityProcessor
from robuststream.engine import BackpressureError, SessionManager


class SlowProcessor(IdentityProcessor):
    def process(self, samples):
        time.sleep(0.05)
        return super().process(samples)


def test_arbitrary_chunks_preserve_samples():
    async def scenario():
        manager = SessionManager(IdentityProcessor)
        sid = await manager.create("a")
        chunks = [np.arange(n, dtype=np.float32) for n in (1, 127, 480, 997)]
        outputs = [await manager.process(sid, chunk) for chunk in chunks]
        assert all(np.array_equal(a, b) for a, b in zip(chunks, outputs))
        assert manager.stats(sid)["input_samples"] == sum(x.size for x in chunks)
        await manager.close(sid)

    asyncio.run(scenario())


def test_sessions_are_isolated_and_resettable():
    async def scenario():
        manager = SessionManager(IdentityProcessor)
        a, b = await manager.create("a"), await manager.create("b")
        ya, yb = await asyncio.gather(
            manager.process(a, np.ones(80, np.float32)),
            manager.process(b, np.full(33, 2, np.float32)),
        )
        assert ya.size == 80 and yb.size == 33
        assert manager.stats(a)["input_samples"] == 80
        assert manager.stats(b)["input_samples"] == 33
        await manager.reset(a)
        await manager.close(a)
        await manager.close(b)

    asyncio.run(scenario())


def test_session_limit_applies_backpressure():
    async def scenario():
        manager = SessionManager(IdentityProcessor, max_sessions=1)
        await manager.create("a")
        with pytest.raises(BackpressureError):
            await manager.create("b")
        await manager.close("a")

    asyncio.run(scenario())


def test_invalid_audio_is_rejected():
    async def scenario():
        manager = SessionManager(IdentityProcessor)
        sid = await manager.create()
        with pytest.raises(ValueError):
            await manager.process(sid, np.asarray([np.nan], np.float32))
        await manager.close(sid)

    asyncio.run(scenario())


def test_bounded_queue_rejects_overload():
    async def scenario():
        manager = SessionManager(SlowProcessor, queue_size=1)
        sid = await manager.create()
        tasks = [
            asyncio.create_task(manager.process(sid, np.ones(16, np.float32)))
            for _ in range(6)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        assert any(isinstance(item, BackpressureError) for item in results)
        assert manager.stats(sid)["rejected_chunks"] > 0
        await manager.close(sid)

    asyncio.run(scenario())
