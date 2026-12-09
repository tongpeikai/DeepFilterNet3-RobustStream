# Reproducibility

## Windows environment

```powershell
python -m pip install uv
uv python install 3.10
uv venv .venv310 --python 3.10
uv pip install --python .venv310\Scripts\python.exe -r requirements-robuststream.txt
uv pip install --python .venv310\Scripts\python.exe --no-deps -e .\DeepFilterNet
```

Extract `models/DeepFilterNet3.zip` to `runtime_models/DeepFilterNet3`, then run:

```powershell
.venv310\Scripts\python.exe -m pytest -q tests_robuststream
.venv310\Scripts\python.exe experiments\benchmark_threads.py
$env:PYTHONPATH='.'
.venv310\Scripts\python.exe experiments\benchmark_context_stream.py
.venv310\Scripts\python.exe experiments\evaluate_stream_quality.py
```

Generated WAV files and extracted runtime models are intentionally ignored by Git. JSON results
are versioned. PESQ is not reported because a compatible PESQ package was not installed during
this run; no value was estimated or fabricated.
