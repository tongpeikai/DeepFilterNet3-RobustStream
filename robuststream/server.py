from __future__ import annotations

import argparse

import uvicorn

from .api import create_app
from .backends import Df3ContextFactory, OfflineDf3Enhancer
from .engine import SessionManager
from .runtime import apply_cached_threads


def build_app(model_dir: str, thread_cache: str | None = None):
    if thread_cache:
        apply_cached_threads(thread_cache)
    stream_factory = Df3ContextFactory(model_dir, context_samples=48_000)
    manager = SessionManager(stream_factory, max_sessions=16, queue_size=4, idle_timeout_s=60)
    enhancer = OfflineDf3Enhancer(model_dir)
    return create_app(manager, enhancer)


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepFilterNet3-RobustStream server")
    parser.add_argument("--model-dir", default="runtime_models/DeepFilterNet3")
    parser.add_argument("--thread-cache", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(build_app(args.model_dir, args.thread_cache), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
