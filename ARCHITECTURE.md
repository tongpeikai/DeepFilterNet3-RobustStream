# Architecture

```text
WebSocket V1/V2 chunks -- protocol validation
        |
        v
FairSloScheduler -- SLO admission / user fairness / retry hints
        |
SessionManager -- max sessions / bounded queue / backpressure
        |
        +-- session A: processor state + metrics
        +-- session B: processor state + metrics
        +-- session N: processor state + metrics
                         |
                         v
                  pluggable DF3 backend
```

The control plane is intentionally independent of DeepFilterNet internals. A production backend
must own recurrent model state plus STFT/ISTFT overlap state per session. The included
`Df3ContextProcessor` reconstructs recurrent state from bounded waveform history because the
official ONNX exports do not expose GRU hidden tensors. It is a tested fallback, not an exact
replacement for the upstream Rust `DfTract` loop.

Binary WebSocket frames contain little-endian mono float32 samples at 48 kHz. JSON control frames
currently support `reset` and `stats`. Invalid/non-finite input is rejected before enqueueing.

Every accepted WebSocket audio chunk is submitted to `FairSloScheduler` before
`SessionManager.process`; scheduler metrics therefore reflect real API work.

The scheduler pressure result is stored in `experiments/inference/scheduler_pressure.json` and
uses a simulated backend, so policy testing does not consume model inference time.
