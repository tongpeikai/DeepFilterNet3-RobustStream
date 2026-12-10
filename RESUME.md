# Resume-ready project description

**DeepFilterNet3-RobustStream — reliable multi-session speech enhancement and adaptive inference optimization**

- Integrated a pretrained DeepFilterNet3 epoch-120 checkpoint into a Python service with WAV upload enhancement and binary float32 WebSocket transport at 48 kHz.
- Implemented isolated per-session scheduling with bounded queues, explicit backpressure, reset/close/reaping semantics, exception-safe cleanup, and P50/P95/P99 latency/RTF telemetry.
- Built workload-driven CPU tuning across 24 measured combinations of audio length, concurrency, and Torch thread count; recorded model-only latency, end-to-end latency, throughput, CPU time, and RSS in versioned JSON.
- Measured a 2.53x inference-time improvement (0.763 s to 0.301 s for 10.596 s audio, RTF 0.0720 to 0.0284) by selecting the measured single-thread configuration. No training or fine-tuning was performed.
- Added SLO-aware fair scheduling with RTF-based admission control, per-user fairness, priority/deadline handling and explicit overload retry responses; a 3-user pressure test completed 8 tasks per user with bounded resources.
- Added backward-compatible audio protocol V2 with version negotiation, sequence/timestamp checks, duplicate/gap detection, chunk limits and reset feedback.

**Tech:** PyTorch, DeepFilterNet3, libDF, NumPy, SoundFile, FastAPI, WebSocket, asyncio, bounded queues, psutil, pytest, JSON benchmark reporting.
