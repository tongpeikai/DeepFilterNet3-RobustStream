# Independent contributions

This repository preserves the upstream DeepFilterNet implementation and pretrained weights. The
following modules are independent additions for **DeepFilterNet3-RobustStream**.

## 1. Reliable multi-session streaming control plane

`robuststream/engine.py` implements per-session processor isolation, bounded queues, explicit
backpressure, reset/close semantics, idle reaping, arbitrary chunk sizes, and per-session latency
and throughput statistics. `robuststream/api.py` exposes this through a binary float32 WebSocket
protocol. The model backend is replaceable and never reloaded per audio chunk.

This is an application/runtime contribution. Upstream already provides stateful STFT/ISTFT and a
native real-time loop; those are not claimed here.

## 2. Workload-driven CPU inference tuning

`robuststream/runtime.py` benchmarks the real inference workload over candidate Torch intra-op
thread counts, selects by median latency, applies the setting, and optionally persists it. On the
current 24-logical-core Windows host, one thread was 2.53x faster than 32 threads for the same
DF3 checkpoint and input. Model outputs are unchanged because only scheduling is modified.

## Evaluated but rejected

- Dynamic INT8: only 1.067x faster while SI-SDR fell by 0.374 dB; not retained as a claimed win.
- Short-context pseudo-streaming: 20 ms chunks met deadlines but materially reduced STOI/SI-SDR;
  retained only as an explicitly labelled compatibility backend.
- ONNX migration alone: the official native executable was slower than tuned PyTorch on this host.

## 3. SLO-aware fair scheduling and overload protection

`robuststream/scheduler.py` adds round-robin per-user service above the existing fixed queues. It
uses measured RTF for admission estimates, enforces per-user limits, honors priority/deadline
budgets, and returns retry hints. This is scheduling policy, not a duplicate of queue backpressure.
The WebSocket handler routes each accepted audio chunk through this scheduler before invoking the
session processor.

## 4. Reliable audio stream protocol

`robuststream/protocol.py` adds optional V2 negotiation, sequence numbers, microsecond timestamps,
bounded float32 chunks, duplicate/missing detection, reset semantics and finite-audio validation.
Legacy V1 raw float32 chunks remain supported. Reset is transport/session recovery only; it does not
claim to restore model GRU state.
