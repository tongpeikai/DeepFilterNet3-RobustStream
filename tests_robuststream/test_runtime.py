import json

import pytest
import torch

from robuststream.runtime import (
    AdaptiveThreadPolicy,
    ResourceProfile,
    apply_cached_threads,
    tune_torch_threads,
)


def test_tuner_selects_and_caches(tmp_path):
    cache = tmp_path / "threads.json"
    result = tune_torch_threads(
        lambda: torch.mm(torch.ones((16, 16)), torch.ones((16, 16))),
        candidates=(1, 2),
        warmups=0,
        repeats=2,
        cache_path=cache,
    )
    assert result.selected_threads in (1, 2)
    assert len(result.measurements) == 2
    assert json.loads(cache.read_text())["selected_threads"] == result.selected_threads
    assert apply_cached_threads(cache) == result.selected_threads


@pytest.mark.parametrize("candidates", [(), (0,), (-1, 2)])
def test_tuner_rejects_invalid_candidates(candidates):
    with pytest.raises(ValueError):
        tune_torch_threads(lambda: None, candidates=candidates)


def test_adaptive_policy_prefers_matching_concurrency_then_duration():
    profiles = [
        ResourceProfile(1, 1, 1, 10, 50, 20, 100),
        ResourceProfile(10, 1, 2, 20, 60, 30, 110),
        ResourceProfile(10, 4, 1, 80, 100, 70, 150),
    ]
    policy = AdaptiveThreadPolicy(profiles)
    assert policy.select(8, 4).threads == 1
    assert policy.select(9, 1).threads == 2
