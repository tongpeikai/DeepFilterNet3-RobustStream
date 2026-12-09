from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from robuststream.backends import Df3ContextFactory


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", default="assets/noisy_snr0.wav")
    parser.add_argument("--model", default="runtime_models/DeepFilterNet3")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--output", default="experiments/stream/context_ablation.json")
    args = parser.parse_args()

    audio, sr = sf.read(args.audio, dtype="float32")
    audio = audio[: int(args.seconds * sr)]
    rows = []
    for context_ms in (100, 250, 500, 1000):
        factory = Df3ContextFactory(args.model, context_samples=context_ms * sr // 1000)
        for chunk_ms in (10, 20, 40, 100):
            processor = factory()
            chunk_samples = chunk_ms * sr // 1000
            latencies = []
            outputs = []
            started_all = time.perf_counter()
            for offset in range(0, audio.size, chunk_samples):
                started = time.perf_counter()
                outputs.append(processor.process(audio[offset : offset + chunk_samples]))
                latencies.append((time.perf_counter() - started) * 1000)
            total_s = time.perf_counter() - started_all
            output = np.concatenate(outputs)
            rows.append(
                {
                    "context_ms": context_ms,
                    "chunk_ms": chunk_ms,
                    "chunks": len(latencies),
                    "mean_ms": float(np.mean(latencies)),
                    "p50_ms": percentile(latencies, 50),
                    "p95_ms": percentile(latencies, 95),
                    "p99_ms": percentile(latencies, 99),
                    "rtf": total_s / (audio.size / sr),
                    "deadline_miss_rate": float(np.mean(np.asarray(latencies) > chunk_ms)),
                    "finite": bool(np.isfinite(output).all()),
                }
            )
            print(rows[-1])
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
