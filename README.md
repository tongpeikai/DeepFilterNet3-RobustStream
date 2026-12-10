# DeepFilterNet3-RobustStream

Reliable multi-session speech enhancement and adaptive inference optimization built around the
upstream [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet) pretrained model.

Repository: [github.com/tongpeikai/DeepFilterNet3-RobustStream](https://github.com/tongpeikai/DeepFilterNet3-RobustStream)

> This project extends an existing pretrained model and runtime; it does **not** train or fine-tune a
> new speech-enhancement network. Independent work is the service, scheduling, protocol, testing, and
> runtime-optimization layer in `robuststream/`.

[Architecture](#system-architecture) · [Benchmarks](#performance-benchmarks) · [Quick start](#installation-and-quick-start) · [中文简介](#中文项目简介)

## Project overview

DeepFilterNet3-RobustStream turns DeepFilterNet3 into a testable application service for multiple
clients submitting audio concurrently. It addresses session isolation, bounded buffering, overload
policy, stream validation, recovery feedback, and hardware-specific inference tuning around a
pretrained speech model.

## Key features

- Multi-session audio processing with isolated state and cleanup.
- Fair SLO-aware scheduling with RTF-based admission, priorities, deadlines, and retry hints.
- Adaptive CPU inference tuning based on measured workload profiles.
- Reliable WebSocket Protocol V2 with sequence/timestamp checks and V1 compatibility.
- Bounded queues, backpressure, overload rejection, reset, and idle-session reaping.
- WAV enhancement API backed by the official DeepFilterNet3 checkpoint.

## System architecture

```mermaid
flowchart LR
    C[Audio client] --> API[FastAPI]
    API --> WS[WebSocket V1/V2]
    WS --> P[Protocol validation]
    P --> S[FairSloScheduler]
    S --> M[SessionManager]
    M --> DF[DeepFilterNet3 inference]
    DF --> OUT[Enhanced audio]
    T[Runtime tuner] -. config .-> DF
    M --> MON[Latency / RTF / queue / CPU-RSS metrics]
    S --> MON
```

The actual request path is `protocol validation → FairSloScheduler → SessionManager.process`.
Protocol reset restores the transport/session contract; it is not claimed to restore DeepFilterNet3
GRU hidden state. The included context backend is bounded-history fallback, not exact recurrent-state
streaming.

## Independent engineering contributions

### 1. Multi-session audio processing engine

**Problem:** Clients must remain isolated and slow consumers must not grow memory without bound.

**Implementation:** `robuststream/engine.py` provides per-session processors, bounded asyncio queues,
backpressure, reset/close, idle reaping, worker cleanup, and latency/RTF telemetry. `api.py` exposes
the binary WebSocket transport.

**Engineering value:** The backend is replaceable; resource ownership is separated from model internals.

### 2. Adaptive inference performance optimization

**Problem:** More CPU threads can make a small neural audio graph slower through oversubscription.

**Implementation:** `robuststream/runtime.py` and `experiments/benchmark_threads.py` benchmark the
real workload, select a measured Torch thread count, cache it, and report latency, RTF, throughput,
CPU time, and RSS.

**Engineering value:** Runtime configuration is evidence-driven; model weights are unchanged.

### 3. SLO-aware fair scheduling and admission control

**Problem:** Fixed queue limits provide backpressure but do not decide user fairness or whether a new
request can meet its latency budget.

**Implementation:** `robuststream/scheduler.py` adds per-user round-robin service, priority handling,
RTF-based wait estimation, deadline checks, per-user limits, and explicit overload retry hints. The
WebSocket handler routes every accepted audio chunk through this scheduler.

**Engineering value:** One client cannot monopolize capacity, and infeasible requests can be rejected early.

### 4. Reliable audio streaming Protocol V2

**Problem:** Raw bytes alone do not identify gaps, duplicates, timestamp regressions, or invalid sizes.

**Implementation:** `robuststream/protocol.py` defines version negotiation, little-endian float32
chunks, sequence numbers, microsecond timestamps, finite-value checks, bounded sizes, duplicate/gap
detection, and reset feedback. Legacy V1 raw float32 clients remain supported.

**Engineering value:** Failures become explicit protocol events instead of silent audio corruption.

## Performance benchmarks

All values are real local measurements using bundled 48 kHz audio and the DeepFilterNet3 epoch-120
checkpoint. They are environment-specific, not universal production guarantees.

### CPU inference sweep

Audio duration: **10.596 s**; seven timed runs after warm-up; same input, checkpoint, and CPU host.

| Configuration | Inference time | RTF |
|---|---:|---:|
| 32 Torch threads | 0.763 s | 0.0720 |
| 1 Torch thread | 0.301 s | 0.0284 |

Measured speedup: **2.53×**. Full data: [thread_sweep.json](experiments/inference/thread_sweep.json).

### Scheduler pressure test

Simulated backend; this isolates scheduling policy from model inference cost.

| Metric | Result |
|---|---:|
| Submitted tasks | 60 |
| Accepted tasks | 24 |
| Rejected tasks | 36 |
| Throughput | 65.18 tasks/s |
| P95 queue wait | 325.75 ms |
| Max concurrency | 4 |
| Completed per user | 8 |

Raw data: [scheduler_pressure.json](experiments/inference/scheduler_pressure.json).

## API reference

### `POST /v1/enhance`

Accepts a 48 kHz mono WAV and returns `audio/wav` with float32 enhanced audio.

```powershell
curl.exe -X POST http://127.0.0.1:8000/v1/enhance `
  -H "Content-Type: audio/wav" --data-binary "@assets/noisy_snr0.wav" -o enhanced.wav
```

### `GET /v1/status`

Returns backend and streaming-semantics information.

### `WebSocket /v1/stream`

V1 clients send raw little-endian mono float32 bytes at 48 kHz. JSON controls:

```json
{"event":"stats"}
{"event":"reset"}
{"event":"close"}
```

V2 is opt-in:

```json
{"event":"start","protocol":2,"sample_rate":48000,"channels":1}
```

The server replies with `protocol_ready`. Each binary frame is a 16-byte little-endian header
(`uint64 sequence`, `uint64 timestamp_us`) followed by float32 samples. Errors are returned as
`protocol_error` with `recoverable`. The optional `user_id` query parameter selects scheduler identity.

## Project structure

```text
robuststream/
  engine.py       # sessions, queues, worker lifecycle, metrics
  scheduler.py    # SLO admission and fair per-user scheduling
  protocol.py     # WebSocket V2 framing and validation
  runtime.py      # measured Torch thread tuning
  api.py          # FastAPI routes and WebSocket integration
  server.py       # runnable service entry point
tests_robuststream/  # independent and integration tests
experiments/          # scripts and versioned JSON results
DeepFilterNet/        # upstream Python model implementation
libDF/, pyDF/         # upstream DSP/runtime components
models/               # upstream model archives
```

## Installation and quick start

The verified Windows environment uses CPython 3.10 because the available `DeepFilterLib 0.5.6`
wheel targets CPython 3.10.

```powershell
python -m pip install uv
uv python install 3.10
uv venv .venv310 --python 3.10
uv pip install --python .venv310\Scripts\python.exe -r requirements-robuststream.txt
uv pip install --python .venv310\Scripts\python.exe --no-deps -e .\DeepFilterNet
```

Extract the provided `models/DeepFilterNet3.zip` to `runtime_models/DeepFilterNet3`, then:

```powershell
$env:PYTHONPATH='.'
.venv310\Scripts\python.exe -m robuststream.server --model-dir runtime_models/DeepFilterNet3
```

Run tests:

```powershell
.venv310\Scripts\python.exe -m pytest -q tests_robuststream
```

## Testing

Final local result: **21/21 tests passed**. Coverage includes multi-session isolation, arbitrary
chunks, queue backpressure, fairness/no-starvation, deadline rejection, protocol duplicates/gaps/
timestamps, invalid audio, V1/V2 WebSocket behavior, reset, upload enhancement, and scheduler
integration on real WebSocket requests.

## Limitations

- Uses the upstream DeepFilterNet3 pretrained checkpoint; no training or fine-tuning was done.
- The context streaming adapter is bounded-history reconstruction, not exact recurrent-state DF3
  streaming. The scheduler/protocol layer does not claim to restore GRU state.
- CPU tuning depends on hardware, Torch build, thread affinity, and workload shape.
- Pressure results are controlled local measurements, not production SLA guarantees.
- PESQ is not reported because it was not installed in the final environment.

## License and acknowledgements

The upstream model, architecture, DSP/runtime components, checkpoints, authors, and citations remain
attributed to [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet). This repository
preserves the upstream [MIT](LICENSE-MIT) and [Apache-2.0](LICENSE-APACHE) licenses. Personal additions
are the `robuststream/` modules, tests, benchmark scripts, and documentation.

DeepFilterNet3 reference:

```bibtex
@inproceedings{schroeter2023deepfilternet3,
  title = {{DeepFilterNet}: Perceptually Motivated Real-Time Speech Enhancement},
  author = {Schröter, Hendrik and Rosenkranz, Tobias and Escalante-B., Alberto N. and Maier, Andreas},
  booktitle = {INTERSPEECH},
  year = {2023}
}
```

## 中文项目简介

DeepFilterNet3-RobustStream 是一个基于 DeepFilterNet3 预训练模型的语音增强工程化项目，重点不是重新训练模型，而是构建可验证、可部署的多会话音频服务。项目独立实现了多会话隔离与有界队列、SLO 感知公平调度、CPU 推理自适应调优，以及带序列号和时间戳校验的 WebSocket V2 音频协议。当前测试为 21/21 通过，线程优化和调度压力测试数据均保存在 `experiments/`，并明确标注了上下文流式后端的状态限制。
