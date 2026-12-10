# Interview briefing

## 60-second introduction

I started from the upstream DeepFilterNet3 pretrained checkpoint and kept its model and DSP code clearly attributed. My work focused on application engineering: a session-isolated audio processing control plane with bounded queues, backpressure, recovery and WebSocket transport, plus a workload-driven CPU inference tuner. The tuner benchmarks the real model under several audio sizes and concurrency levels instead of assuming more CPU threads are faster. On the measured machine, one thread reduced 10.596-second inference from 0.763 s to 0.301 s, a 2.53x improvement under the same protocol. I also recorded negative INT8 and short-context results rather than claiming unsupported improvements.

## Likely questions

**Is streaming exact DF3 recurrent-state inference?** No. The scheduler is backend agnostic. The included context adapter uses bounded waveform history because the interfaces used here do not expose recurrent hidden tensors; the API labels that limitation.

**Why did one thread win?** The graph is relatively small and thread-pool overhead/oversubscription dominated on this host; the sweep measured alternatives instead of assuming more parallelism helps.

**How is backpressure enforced?** Each session owns a fixed-size asyncio queue. A full queue rejects new chunks explicitly, preventing unbounded memory growth.

**What is independently authored?** `robuststream/engine.py`, `api.py`, `server.py`, `runtime.py`, benchmark scripts, tests, and release documentation. DF3 architecture, checkpoint, and libDF DSP remain upstream.

**What was not done?** No training, fine-tuning, dataset download, or fabricated PESQ result.

**Why add a scheduler above the queue?** The queue prevents unbounded memory growth; the scheduler
adds policy. It estimates wait from RTF, rejects requests that cannot meet their latency budget, and
round-robins users so one client cannot monopolise capacity.

**What does protocol recovery guarantee?** It validates and re-synchronizes the transport/session
contract. It does not claim to recover DeepFilterNet GRU hidden state.
