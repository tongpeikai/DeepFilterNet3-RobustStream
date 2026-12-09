from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch
from pystoi import stoi
from torch import nn

from df.enhance import enhance, init_df


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    eps = 1e-12
    scale = np.dot(estimate, reference) / (np.dot(reference, reference) + eps)
    target = scale * reference
    return float(10 * np.log10((np.sum(target**2) + eps) / (np.sum((estimate - target) ** 2) + eps)))


def run(model: nn.Module, state, audio: torch.Tensor, repeats: int = 5):
    enhance(model, state, audio, pad=True)  # warm-up
    latencies = []
    output = None
    for _ in range(repeats):
        started = time.perf_counter()
        output = enhance(model, state, audio, pad=True)
        latencies.append(time.perf_counter() - started)
    return output.cpu().numpy()[0], latencies


def main() -> None:
    torch.set_num_threads(4)
    noisy, sr = sf.read("assets/noisy_snr0.wav", dtype="float32")
    clean, _ = sf.read("assets/clean_freesound_33711.wav", dtype="float32")
    audio = torch.from_numpy(noisy[None, :])
    process = psutil.Process()
    model, state, _, epoch = init_df(
        "runtime_models/DeepFilterNet3", log_file=None, log_level="ERROR"
    )
    model.eval()
    baseline, baseline_times = run(model, state, audio)
    rss_before = process.memory_info().rss
    quantized = torch.ao.quantization.quantize_dynamic(
        model, {nn.Linear, nn.GRU}, dtype=torch.qint8, inplace=False
    )
    rss_after = process.memory_info().rss
    _, q_state, _, _ = init_df("runtime_models/DeepFilterNet3", log_file=None, log_level="ERROR")
    quantized_output, quantized_times = run(quantized, q_state, audio)
    n = min(clean.size, noisy.size, baseline.size, quantized_output.size)
    duration = n / sr
    result = {
        "environment": {
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "device": "cpu",
            "epoch": epoch,
            "repeats": len(baseline_times),
        },
        "baseline": {
            "mean_s": float(np.mean(baseline_times)),
            "p50_s": float(np.percentile(baseline_times, 50)),
            "p95_s": float(np.percentile(baseline_times, 95)),
            "rtf": float(np.mean(baseline_times) / duration),
            "stoi": float(stoi(clean[:n], baseline[:n], sr)),
            "si_sdr_db": si_sdr(clean[:n], baseline[:n]),
        },
        "dynamic_int8": {
            "mean_s": float(np.mean(quantized_times)),
            "p50_s": float(np.percentile(quantized_times, 50)),
            "p95_s": float(np.percentile(quantized_times, 95)),
            "rtf": float(np.mean(quantized_times) / duration),
            "stoi": float(stoi(clean[:n], quantized_output[:n], sr)),
            "si_sdr_db": si_sdr(clean[:n], quantized_output[:n]),
            "vs_fp32_si_sdr_db": si_sdr(baseline[:n], quantized_output[:n]),
            "rss_delta_bytes": rss_after - rss_before,
        },
    }
    result["speedup"] = result["baseline"]["mean_s"] / result["dynamic_int8"]["mean_s"]
    destination = Path("experiments/inference/quantization.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    sf.write(destination.parent / "noisy_snr0_df3_int8.wav", quantized_output, sr, subtype="FLOAT")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
