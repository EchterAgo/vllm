# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for fork commit e4072e8d58f ("[Metrics] Feed prompt-token
Prometheus counters per scheduler step").

During the v0.35.0 rebase the fork's rewritten logger accounting blew up the
engine live: ``PrometheusStatLogger.record()`` dereferences fields on the
per-step ``SchedulerStats`` (``num_prefill_tokens``, ``num_preempted_reqs``,
prefix/connector cache stats) and a dropped/renamed field became a per-step
TypeError that killed the engine core. These tests drive ``record()`` with
synthetic stats and pin the exact counter increments of the per-step
prompt-token path, including the None/empty-stats edges.
"""

import pytest

from vllm.config import VllmConfig
from vllm.config.device import DeviceConfig
from vllm.config.model import ModelConfig
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.metrics.prometheus import get_prometheus_registry
from vllm.v1.metrics.stats import (
    IterationStats,
    PrefixCacheStats,
    SchedulerStats,
)

MODEL_ID = "Qwen/Qwen1.5-7B"


def _cpu_vllm_config() -> VllmConfig:
    model_config = ModelConfig(
        MODEL_ID,
        runner="generate",
        dtype="float16",
        max_model_len=2048,
    )
    return VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device="cpu"),
    )


@pytest.fixture()
def prom():
    """A fresh PrometheusStatLogger for one engine (index 0).

    ``PrometheusStatLogger.__init__`` calls ``unregister_vllm_metrics()`` so
    each test starts from zeroed samples on the global registry.
    """
    vllm_config = _cpu_vllm_config()
    logger = PrometheusStatLogger(vllm_config, [0])
    labels = {
        "model_name": vllm_config.model_config.served_model_name,
        "engine": "0",
    }
    return logger, labels


def _sample(name: str, labels: dict) -> float:
    value = get_prometheus_registry().get_sample_value(name, labels)
    assert value is not None, f"metric {name} with labels {labels} not registered"
    return value


def _counter(base_name: str, labels: dict, **extra) -> float:
    return _sample(f"{base_name}_total", {**labels, **extra})


def _cache_stats(**attrs) -> PrefixCacheStats:
    # Attribute assignment (not constructor kwargs): BaseCacheStats may or may
    # not be a dataclass depending on the rebase state, assignment is safe for
    # both and this is a test fixture, not production code.
    stats = PrefixCacheStats()
    for key, value in attrs.items():
        setattr(stats, key, value)
    return stats


def test_prompt_counters_fed_per_scheduler_step(prom):
    """The core of e4072e8d58f: a step's prompt tokens = num_prefill_tokens
    + local prefix hits + external KV hits, mirrored into *_by_source and
    *_cached, fed from scheduler_stats (NOT iteration_stats)."""
    logger, labels = prom
    sched = SchedulerStats(
        num_prefill_tokens=300,
        num_preempted_reqs=2,
        prefix_cache_stats=_cache_stats(requests=2, queries=1000, hits=200),
        connector_prefix_cache_stats=_cache_stats(
            requests=1,
            queries=800,
            hits=50,
            hits_by_source={CacheHitSource.HOST: 30, CacheHitSource.P2P: 20},
        ),
    )
    logger.record(sched, None)

    # Aggregate prompt counter: 300 computed + 200 local + 50 external.
    assert _counter("vllm:prompt_tokens", labels) == 550
    # Per-source breakdown consistent with the aggregate.
    assert (
        _counter("vllm:prompt_tokens_by_source", labels, source="local_compute")
        == 300
    )
    assert (
        _counter("vllm:prompt_tokens_by_source", labels, source="local_cache_hit")
        == 200
    )
    assert (
        _counter("vllm:prompt_tokens_by_source", labels, source="external_kv_transfer")
        == 50
    )
    # Cached = local + external, disjoint from computed (cumulative identity:
    # computed + cached == the whole prompt). No lump is added here: this
    # record() call carries only scheduler stats.
    assert _counter("vllm:prompt_tokens_cached", labels) == 250
    # Generation tokens stay on the iteration path: nothing here.
    assert _counter("vllm:generation_tokens", labels) == 0
    # Prefix cache counters see the same deltas.
    assert _counter("vllm:prefix_cache_queries", labels) == 1000
    assert _counter("vllm:prefix_cache_hits", labels) == 200
    assert _counter("vllm:external_prefix_cache_queries", labels) == 800
    assert _counter("vllm:external_prefix_cache_hits", labels) == 50
    # Cached-by-source: device tier from local prefix hits, connector tiers
    # from hits_by_source.
    assert (
        _counter("vllm:prompt_tokens_cached_by_source", labels, source="device")
        == 200
    )
    assert (
        _counter("vllm:prompt_tokens_cached_by_source", labels, source="host") == 30
    )
    assert (
        _counter("vllm:prompt_tokens_cached_by_source", labels, source="p2p") == 20
    )
    assert (
        _counter(
            "vllm:prompt_tokens_cached_by_source",
            labels,
            source="external_unspecified",
        )
        == 0
    )
    # The preemption counter path that once crashed the engine.
    assert _counter("vllm:num_preemptions", labels) == 2


def test_chunked_prefill_steps_accumulate(prom):
    """Three prefill chunks of one 1280-token prompt arrive as three separate
    per-step records; the counter tracks them incrementally (this is the whole
    point of the commit: rate() shows ongoing chunked prefill)."""
    logger, labels = prom
    total = 0
    for chunk in (512, 512, 256):
        # No outputs emitted while prefill is chunking: iteration stats are
        # empty, scheduler stats carry the step's tokens.
        total += chunk
        logger.record(
            SchedulerStats(num_prefill_tokens=chunk),
            IterationStats(),
        )
        assert _counter("vllm:prompt_tokens", labels) == total
    assert _counter("vllm:prompt_tokens", labels) == 1280
    assert (
        _counter("vllm:prompt_tokens_by_source", labels, source="local_compute")
        == 1280
    )
    assert _counter("vllm:prompt_tokens_cached", labels) == 0


def test_preemption_only_step(prom):
    """num_preempted_reqs path in isolation (this field deref is what raised
    per-step and killed the engine during the rebase)."""
    logger, labels = prom
    sched = SchedulerStats(num_preempted_reqs=1)
    logger.record(sched, IterationStats())
    assert _counter("vllm:num_preemptions", labels) == 1
    # A default step adds nothing to the prompt counters.
    assert _counter("vllm:prompt_tokens", labels) == 0


def test_none_and_empty_stats_edges(prom):
    """record(None, None) and all-default stats must be no-ops, not
    TypeErrors: the API-server poll loop calls record() even on empty ticks."""
    logger, labels = prom
    logger.record(None, None)
    logger.record(SchedulerStats(), IterationStats())
    logger.record(SchedulerStats(), None)
    logger.record(None, IterationStats())
    for name in (
        "vllm:prompt_tokens",
        "vllm:prompt_tokens_cached",
        "vllm:generation_tokens",
        "vllm:num_preemptions",
        "vllm:prefix_cache_queries",
        "vllm:prefix_cache_hits",
    ):
        assert _counter(name, labels) == 0
    assert (
        _counter("vllm:prompt_tokens_by_source", labels, source="local_compute") == 0
    )


def test_iteration_path_keeps_generation_without_prompt_lump(prom):
    """Iteration-stats branch feeds generation + histogram ONLY: the lumped
    prompt adds were vestigial (the NOTE in e4072e8d58f says prompt counters
    are fed per scheduler step) and double-counted once the per-step feed
    landed. If a future edit re-adds a prompt inc here, this test fails."""
    logger, labels = prom
    it = IterationStats()
    it.num_generation_tokens = 7
    it.prompt_token_stats.computed = 1280
    it.prompt_token_stats.total = 1280
    logger.record(None, it)

    assert _counter("vllm:generation_tokens", labels) == 7
    assert _counter("vllm:prompt_tokens", labels) == 0
    assert (
        _counter("vllm:prompt_tokens_by_source", labels, source="local_compute")
        == 0
    )
    assert _counter("vllm:prompt_tokens_cached", labels) == 0
    assert _sample("vllm:iteration_tokens_total_count", labels) == 1
    assert _sample("vllm:iteration_tokens_total_sum", labels) == 1287
