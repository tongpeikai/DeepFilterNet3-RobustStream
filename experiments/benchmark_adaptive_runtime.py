from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch

from df.enhance import df_features, enhance, init_df
from df.model import ModelParams
from libdf import DF


def new_state() -> DF:
    p = ModelParams()
    return DF(
        sr=p.sr,
        fft_size=p.fft_size,
        hop_size=p.hop_size,
        nb_bands=p.nb_erb,
        min_nb_erb_freqs=p.min_nb_freqs,
    )


def main() -> None:
    source, sr = sf.read("assets/noisy_snr0.wav", dtype="float32")
    model, _, _, epoch = init_df("runtime_models/DeepFilterNet3", log_file=None, log_level="ERROR")
    model.eval()
    process = psutil.Process()
    profiles = []
    protocol = {
        "audio": "assets/noisy_snr0.wav",
        "sample_rate": sr,
        "model": "DeepFilterNet3 epoch 120",
        "warmups": 1,
        "repeats": 3,
        "timing_scope": {
            "model_ms": "precomputed features -> model forward only",
            "end_to_end_ms": "waveform input -> STFT/features/model/ISTFT/output",
        },
    }
    for duration_s in (1, 10):
        samples = np.resize(source, duration_s * sr).astype(np.float32)
        audio = torch.from_numpy(samples[None, :])
        for concurrency in (1, 2, 4):
            for threads in (1, 2, 4, 8):
                torch.set_num_threads(threads)
                feature_state = new_state()
                spec, erb, cplx = df_features(audio, feature_state, model.nb_df, device="cpu")
                with torch.inference_mode():
                    model(spec.clone(), erb, cplx)
                model_times = []
                for _ in range(3):
                    started = time.perf_counter()
                    with torch.inference_mode():
                        model(spec.clone(), erb, cplx)
                    model_times.append((time.perf_counter() - started) * 1000)

                def job() -> None:
                    with torch.inference_mode():
                        enhance(model, new_state(), audio, pad=True)

                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    list(pool.map(lambda _: job(), range(concurrency)))
                wall_times = []
                cpu_start = process.cpu_times()
                rss_before = process.memory_info().rss
                for _ in range(3):
                    started = time.perf_counter()
                    with ThreadPoolExecutor(max_workers=concurrency) as pool:
                        list(pool.map(lambda _: job(), range(concurrency)))
                    wall_times.append(time.perf_counter() - started)
                cpu_end = process.cpu_times()
                rss_after = process.memory_info().rss
                mean_wall = float(np.mean(wall_times))
                cpu_s = (cpu_end.user + cpu_end.system) - (cpu_start.user + cpu_start.system)
                measured_wall = float(np.sum(wall_times))
                row = {
                    "duration_bucket_s": duration_s,
                    "concurrency": concurrency,
                    "threads": threads,
                    "model_mean_ms": float(np.mean(model_times)),
                    "mean_ms": mean_wall * 1000,
                    "p95_ms": float(np.percentile(wall_times, 95) * 1000),
                    "rtf_per_task": mean_wall / (duration_s * concurrency),
                    "throughput_audio_s_per_s": duration_s * concurrency / mean_wall,
                    "cpu_percent": cpu_s / max(measured_wall, 1e-9) / (os.cpu_count() or 1) * 100,
                    "rss_mb": max(rss_before, rss_after) / 1024**2,
                }
                profiles.append(row)
                print(row, flush=True)
    output = {"protocol": protocol, "profiles": profiles}
    path = Path("experiments/inference/adaptive_runtime.json")
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
