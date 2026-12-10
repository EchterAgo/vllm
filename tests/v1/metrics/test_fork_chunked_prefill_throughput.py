# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for fork commit 936b733382b ("[Metrics] Report
`Avg prompt throughput` per step during chunked prefill").

The fix routes prompt throughput through the per-step ``scheduler_stats``
branch of ``LoggingStatLogger.record()`` (accumulating
``SchedulerStats.num_prefill_tokens``) instead of the admission-time lump on
``iteration_stats.prompt_token_stats.computed``, which only arrived with the
request's first output token. These tests pin the accumulation/throughput math
on synthetic step timings, the multi-step chunked-prefill case, and the
rendered log line.
"""

import logging
import types

import pytest
import regex as re

from vllm.config import VllmConfig
from vllm.config.device import DeviceConfig
from vllm.v1.metrics import loggers as loggers_mod
from vllm.v1.metrics.loggers import LoggingStatLogger
from vllm.v1.metrics.stats import IterationStats, SchedulerStats

LOGGER_NAME = "vllm.v1.metrics.loggers"
# Fixed epoch for _reset(); all time below is pinned relative to it.
T0 = 1_000_000.0


def _logger() -> LoggingStatLogger:
    logger = LoggingStatLogger(VllmConfig(device_config=DeviceConfig(device="cpu")))
    # Pin the interval start so throughput math is exact and time-independent.
    logger._reset(T0)
    return logger


def test_chunked_prefill_steps_accumulate_into_prompt_counter():
    """Three prefill chunks (512+512+256) recorded as three per-step
    scheduler stats: the interval counter must hold the whole 1280 tokens
    even though no output token was emitted until the end."""
    logger = _logger()
    for chunk in (512, 512, 256):
        logger.record(SchedulerStats(num_prefill_tokens=chunk), IterationStats())
        # Mid-prefill the lump from PrefillStats has not arrived yet; the
        # running counter already reflects the chunks computed so far.
    assert logger.num_prompt_tokens == 1280
    # Generation/corruption/finish accounting is untouched by the fix.
    assert logger.num_generation_tokens == 0


def test_throughput_math_over_interval():
    """Avg prompt throughput = accumulated prefill tokens / elapsed interval,
    including the multi-step chunked-prefill case the fork fixed."""
    logger = _logger()
    for chunk in (512, 512, 256):
        logger.record(SchedulerStats(num_prefill_tokens=chunk), None)
    # 1280 prompt tokens over a 4 s interval -> 320 tokens/s.
    assert logger._get_throughput(logger.num_prompt_tokens, T0 + 4.0) == pytest.approx(
        320.0
    )
    # Zero/negative elapsed time must yield 0.0, never a ZeroDivisionError.
    assert logger._get_throughput(logger.num_prompt_tokens, T0) == 0.0
    assert logger._get_throughput(logger.num_prompt_tokens, T0 - 1.0) == 0.0


def test_admission_lump_no_longer_feeds_prompt_throughput():
    """The pre-fix behaviour: iteration_stats.prompt_token_stats.computed
    (set once at admission, emitted at the first output token) must NOT be
    added to the throughput counter anymore, or chunked prefill would
    double-count every prompt."""
    logger = _logger()
    it = IterationStats()
    it.prompt_token_stats.computed = 4096
    it.prompt_token_stats.total = 4096
    it.num_generation_tokens = 3
    logger.record(None, it)
    assert logger.num_prompt_tokens == 0
    assert logger.num_generation_tokens == 3
    # Only per-step scheduler stats feed it.
    logger.record(SchedulerStats(num_prefill_tokens=10), None)
    assert logger.num_prompt_tokens == 10


def test_no_requests_step_is_noop():
    """Idle/empty stats edge: a default SchedulerStats + empty IterationStats
    must not raise (per-step TypeError class of bug) and must not move the
    throughput counters."""
    logger = _logger()
    logger.record(None, None)
    logger.record(SchedulerStats(), IterationStats())
    assert logger.num_prompt_tokens == 0
    assert logger.num_generation_tokens == 0
    assert logger.num_preemptions == 0
    assert logger._get_throughput(logger.num_prompt_tokens, T0 + 2.0) == 0.0


def test_log_line_reports_avg_prompt_throughput_per_step(caplog_vllm, monkeypatch):
    """End-to-end through log(): the periodic status line shows the per-step
    prompt throughput (mid-chunked-prefill, before any output token), plus
    the preemption counter the same record() path dereferences."""
    logger = _logger()
    for chunk in (512, 512, 256):
        logger.record(SchedulerStats(num_prefill_tokens=chunk, num_preempted_reqs=1), IterationStats())  # noqa: E501
    it = IterationStats()
    it.num_generation_tokens = 100
    logger.record(SchedulerStats(num_prefill_tokens=0), it)
    # Pretend the 4-second logging interval just elapsed.
    monkeypatch.setattr(
        loggers_mod, "time", types.SimpleNamespace(monotonic=lambda: T0 + 4.0)
    )
    caplog_vllm.set_level(logging.INFO, logger=LOGGER_NAME)
    logger.log()

    lines = [
        r.getMessage()
        for r in caplog_vllm.records
        if "Avg prompt throughput" in r.getMessage()
    ]
    assert lines, "expected the periodic serving-stats line"
    line = lines[-1]

    def _throughput(field: str) -> float:
        match = re.search(rf"{field} throughput: ([\d.]+) tokens/s", line)
        assert match, line
        return float(match.group(1))

    # 1280 prompt tokens over 4 s: reported mid-prefill, before the request's
    # first output token ever existed.
    assert _throughput("Avg prompt") == pytest.approx(320.0)
    assert _throughput("Avg generation") == pytest.approx(25.0)
    assert "Preemptions: 3" in line


def test_interval_resets_after_log(caplog_vllm, monkeypatch):
    """After log(), the interval counters start from zero again (so the next
    line reports per-interval, not cumulative, throughput)."""
    logger = _logger()
    logger.record(SchedulerStats(num_prefill_tokens=640), None)
    assert logger.num_prompt_tokens == 640
    monkeypatch.setattr(
        loggers_mod, "time", types.SimpleNamespace(monotonic=lambda: T0 + 2.0)
    )
    caplog_vllm.set_level(logging.DEBUG, logger=LOGGER_NAME)
    logger.log()
    assert logger.num_prompt_tokens == 0
    logger.record(SchedulerStats(num_prefill_tokens=100), None)
    assert logger.num_prompt_tokens == 100
    assert logger.last_prompt_throughput == pytest.approx(320.0)
