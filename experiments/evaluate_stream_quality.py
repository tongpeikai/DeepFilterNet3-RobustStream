from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from pystoi import stoi

from robuststream.backends import Df3ContextFactory


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    eps = 1e-12
    scale = np.dot(estimate, reference) / (np.dot(reference, reference) + eps)
    target = scale * reference
    return float(10 * np.log10((np.sum(target**2) + eps) / (np.sum((estimate - target) ** 2) + eps)))


def main() -> None:
    clean, sr = sf.read("assets/clean_freesound_33711.wav", dtype="float32")
    noisy, _ = sf.read("assets/noisy_snr0.wav", dtype="float32")
    offline, _ = sf.read("experiments/baseline/noisy_snr0_df3.wav", dtype="float32")
    destination = Path("experiments/stream")
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for context_ms, chunk_ms in ((100, 20), (250, 40), (1000, 250)):
        processor = Df3ContextFactory(
            "runtime_models/DeepFilterNet3", context_samples=context_ms * sr // 1000
        )()
        block = chunk_ms * sr // 1000
        outputs, latencies = [], []
        for offset in range(0, noisy.size, block):
            started = time.perf_counter()
            outputs.append(processor.process(noisy[offset : offset + block]))
            latencies.append((time.perf_counter() - started) * 1000)
        output = np.concatenate(outputs)[: noisy.size]
        n = min(clean.size, output.size, offline.size)
        path = destination / f"df3_context_{context_ms}ms_chunk_{chunk_ms}ms.wav"
        sf.write(path, output, sr, subtype="FLOAT")
        rows.append(
            {
                "context_ms": context_ms,
                "chunk_ms": chunk_ms,
                "stoi": float(stoi(clean[:n], output[:n], sr)),
                "si_sdr_db": si_sdr(clean[:n], output[:n]),
                "vs_offline_si_sdr_db": si_sdr(offline[:n], output[:n]),
                "mean_ms": float(np.mean(latencies)),
                "p95_ms": float(np.percentile(latencies, 95)),
                "rtf": float(np.sum(latencies) / 1000 / (noisy.size / sr)),
                "deadline_miss_rate": float(np.mean(np.asarray(latencies) > chunk_ms)),
            }
        )
        print(rows[-1], flush=True)
    (destination / "quality_ablation.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
