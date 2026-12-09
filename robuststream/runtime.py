from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch


@dataclass(frozen=True)
class ThreadMeasurement:
    threads: int
    median_ms: float
    p95_ms: float


@dataclass(frozen=True)
class ThreadTuningResult:
    selected_threads: int
    measurements: tuple[ThreadMeasurement, ...]

    def to_json(self) -> str:
        return json.dumps(
            {
                "selected_threads": self.selected_threads,
                "measurements": [asdict(item) for item in self.measurements],
            },
            indent=2,
        )


def tune_torch_threads(
    workload: Callable[[], object],
    *,
    candidates: Iterable[int] = (1, 2, 4, 8),
    warmups: int = 1,
    repeats: int = 5,
    cache_path: str | Path | None = None,
) -> ThreadTuningResult:
    """Select a Torch intra-op thread count using the real inference workload.

    The selected value is applied before returning. A JSON cache can be written
    so deployments do not benchmark on every process start.
    """

    if warmups < 0 or repeats < 1:
        raise ValueError("warmups must be >= 0 and repeats must be >= 1")
    normalized = tuple(dict.fromkeys(int(value) for value in candidates))
    if not normalized or any(value < 1 for value in normalized):
        raise ValueError("thread candidates must be positive")

    measurements = []
    for threads in normalized:
        torch.set_num_threads(threads)
        for _ in range(warmups):
            workload()
        samples = []
        for _ in range(repeats):
            started = time.perf_counter()
            workload()
            samples.append((time.perf_counter() - started) * 1000)
        measurements.append(
            ThreadMeasurement(
                threads=threads,
                median_ms=float(np.median(samples)),
                p95_ms=float(np.percentile(samples, 95)),
            )
        )
    selected = min(measurements, key=lambda value: value.median_ms).threads
    torch.set_num_threads(selected)
    result = ThreadTuningResult(selected, tuple(measurements))
    if cache_path is not None:
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result.to_json(), encoding="utf-8")
    return result


def apply_cached_threads(cache_path: str | Path) -> int:
    data = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    threads = int(data["selected_threads"])
    if threads < 1:
        raise ValueError("cached thread count is invalid")
    torch.set_num_threads(threads)
    return threads
