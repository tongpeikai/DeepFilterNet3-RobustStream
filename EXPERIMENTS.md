# Experiments

All reported values below were produced locally on the same Windows host from the bundled
`assets/noisy_snr0.wav` and `assets/clean_freesound_33711.wav` at 48 kHz. Raw JSON is under
`experiments/`.

| Variant | STOI | SI-SDR (dB) | RTF |
|---|---:|---:|---:|
| Noisy input | 0.94842 | 6.045 | n/a |
| PyTorch DF3 offline | 0.97429 | 20.015 | 0.0284 (best thread setting) |
| Official Rust/ONNX executable | 0.97419 | 20.008 | 0.0883 |
| Context stream, 250 ms chunk / 1 s context | 0.96831 | 20.021 | 0.2456 |
| Context stream, 20 ms chunk / 100 ms context | 0.92192 | 14.305 | 0.7089 |

The 20 ms context result is a negative result: it meets its processing deadline but loses too much
quality and is not presented as the final low-latency backend.

## CPU thread sweep

Seven timed runs after warm-up on a 24-logical-core CPU:

| Torch threads | Mean time for 10.596 s audio | RTF |
|---:|---:|---:|
| 1 | 0.301 s | 0.0284 |
| 2 | 0.440 s | 0.0416 |
| 4 | 0.441 s | 0.0416 |
| 8 | 0.557 s | 0.0526 |
| 16 | 0.640 s | 0.0604 |
| 32 | 0.763 s | 0.0720 |

## Dynamic INT8 negative result

Five runs at four threads produced a 1.067x speedup, while STOI changed from 0.97429 to 0.97239
and SI-SDR from 20.015 dB to 19.641 dB. It is not enabled in the runtime.

## Adaptive runtime profile

`experiments/inference/adaptive_runtime.json` is the complete 24-row raw result. Each row records
audio length bucket, concurrency, Torch threads, model-only mean time, end-to-end mean/P95 time,
RTF, audio throughput, CPU time-derived utilization, and process RSS. It used one warm-up and three
timed repetitions per combination with the same bundled input and epoch-120 checkpoint.

## Scheduler pressure test

`experiments/inference/scheduler_pressure.json` records a simulated 3-user load: 60 submitted
tasks, 24 accepted, 36 rejected at configured limits, exactly 8 completed per user, 65.18 tasks/s
throughput, 325.75 ms P95 queue wait, and 60% rejection rate.
