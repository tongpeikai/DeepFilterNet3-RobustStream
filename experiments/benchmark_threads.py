from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from df.enhance import enhance, init_df


def main() -> None:
    audio_np, sr = sf.read("assets/noisy_snr0.wav", dtype="float32")
    audio = torch.from_numpy(audio_np[None, :])
    model, state, _, epoch = init_df(
        "runtime_models/DeepFilterNet3", log_file=None, log_level="ERROR"
    )
    model.eval()
    duration = audio_np.size / sr
    rows = []
    for threads in (1, 2, 4, 8, 16, 32):
        torch.set_num_threads(threads)
        enhance(model, state, audio, pad=True)
        samples = []
        for _ in range(7):
            started = time.perf_counter()
            enhance(model, state, audio, pad=True)
            samples.append(time.perf_counter() - started)
        rows.append(
            {
                "threads": threads,
                "mean_s": float(np.mean(samples)),
                "p50_s": float(np.percentile(samples, 50)),
                "p95_s": float(np.percentile(samples, 95)),
                "rtf": float(np.mean(samples) / duration),
            }
        )
        print(rows[-1], flush=True)
    best = min(rows, key=lambda item: item["mean_s"])
    result = {
        "environment": {
            "torch": torch.__version__,
            "logical_cpu_count": os.cpu_count(),
            "model_epoch": epoch,
            "audio_seconds": duration,
            "repeats": 7,
        },
        "results": rows,
        "best": best,
        "speedup_vs_32_threads": rows[-1]["mean_s"] / best["mean_s"],
    }
    destination = Path("experiments/inference/thread_sweep.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
