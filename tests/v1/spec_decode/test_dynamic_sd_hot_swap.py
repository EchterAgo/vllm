# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the runtime hot-swap of the dynamic SD schedule.

Covers fork commit f3ecd9e2455 ("runtime hot-swap for the dynamic
speculative-decoding schedule"): the scheduler-level set/get machinery,
the EngineCore idle-engine guard, and the dev-mode HTTP routes. CPU-only:
no engine or worker is booted.
"""

import asyncio
import json
from http import HTTPStatus
from types import SimpleNamespace

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.engine.core import EngineCore


def _make_scheduler(*, max_num_seqs: int = 8, num_spec_tokens: int = 3):
    return create_scheduler(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_seqs * 10,
        num_speculative_tokens=num_spec_tokens,
    )


# --------------------------------------------------------------------------
# Scheduler.set_dynamic_sd_schedule / get_dynamic_sd_schedule
# --------------------------------------------------------------------------


def test_hot_swap_starts_disabled_and_round_trips():
    scheduler = _make_scheduler()
    assert scheduler.get_dynamic_sd_schedule() is None

    lookup = scheduler.set_dynamic_sd_schedule([[1, 4, 2], [5, 8, 1]])
    assert lookup is not None
    assert lookup == scheduler.get_dynamic_sd_schedule()
    # Dense lookup is 1-indexed over [1, max_num_seqs], index 0 unused.
    assert len(lookup) == scheduler.scheduler_config.max_num_seqs + 1
    assert lookup[0] == 0
    assert lookup[1] == 2 and lookup[4] == 2
    assert lookup[5] == 1 and lookup[8] == 1

    # A second swap fully replaces (does not merge with) the previous lookup.
    lookup2 = scheduler.set_dynamic_sd_schedule([[1, 8, 0]])
    assert lookup2[4] == 0 and lookup2[8] == 0

    # None disables dynamic SD again (static max K per step).
    assert scheduler.set_dynamic_sd_schedule(None) is None
    assert scheduler.get_dynamic_sd_schedule() is None


def test_hot_swap_clamps_k_to_boot_draft_width():
    # The worker's draft width is fixed at boot (num_speculative_tokens), so
    # hot-swapped K values above it are clamped, not honored.
    scheduler = _make_scheduler(num_spec_tokens=3)
    lookup = scheduler.set_dynamic_sd_schedule([[1, 8, 5]])
    assert all(lookup[b] == 3 for b in range(1, 9))


def test_hot_swap_keeps_previous_lookup_on_invalid_schedule():
    scheduler = _make_scheduler()
    old = scheduler.set_dynamic_sd_schedule([[1, 8, 2]])

    with pytest.raises(ValueError, match="must start at 1"):
        scheduler.set_dynamic_sd_schedule([[2, 4, 1]])
    with pytest.raises(ValueError, match="non-overlapping"):
        scheduler.set_dynamic_sd_schedule([[1, 4, 1], [3, 8, 2]])
    with pytest.raises(ValueError, match="3-item sequence"):
        scheduler.set_dynamic_sd_schedule([[1, 8]])

    # Failed swaps must leave the live schedule untouched.
    assert scheduler.get_dynamic_sd_schedule() == old


def test_hot_swap_changes_scheduled_spec_token_count():
    def _schedule_num_spec_tokens(scheduler, num_requests):
        for request in create_requests(num_requests=num_requests, num_tokens=10):
            scheduler.add_request(request)
        return scheduler.schedule().num_spec_tokens_to_schedule

    # Without a hot-swap the scheduler uses the static boot K (3).
    assert _schedule_num_spec_tokens(_make_scheduler(), 4) == 3

    # After a hot-swap the live batch size indexes the new dense lookup.
    swapped = _make_scheduler()
    swapped.set_dynamic_sd_schedule([[1, 4, 1], [5, 8, 0]])
    assert _schedule_num_spec_tokens(swapped, 4) == 1

    other = _make_scheduler()
    other.set_dynamic_sd_schedule([[1, 4, 1], [5, 8, 0]])
    assert _schedule_num_spec_tokens(other, 8) == 0


# --------------------------------------------------------------------------
# EngineCore.set_dynamic_sd_schedule (idle-engine guard)
# --------------------------------------------------------------------------


def _fake_engine_core(*, has_unfinished: bool):
    core = object.__new__(EngineCore)
    calls = []
    core.scheduler = SimpleNamespace(
        has_unfinished_requests=lambda: has_unfinished,
        set_dynamic_sd_schedule=lambda schedule: calls.append(schedule) or ["stub"],
        get_dynamic_sd_schedule=lambda: ["current"],
    )
    return core, calls


def test_engine_core_rejects_hot_swap_while_requests_run():
    core, calls = _fake_engine_core(has_unfinished=True)
    with pytest.raises(RuntimeError, match="idle engine"):
        core.set_dynamic_sd_schedule([[1, 4, 2]])
    # The scheduler must not be touched by the rejected swap.
    assert calls == []


def test_engine_core_hot_swap_delegates_when_idle():
    core, calls = _fake_engine_core(has_unfinished=False)
    assert core.set_dynamic_sd_schedule([[1, 4, 2]]) == ["stub"]
    assert calls == [[[1, 4, 2]]]
    assert core.get_dynamic_sd_schedule() == ["current"]


# --------------------------------------------------------------------------
# Dev-mode HTTP routes (direct handler calls, no server booted)
# --------------------------------------------------------------------------


class _FakeEngineClient:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.set_calls = []

    async def set_dynamic_sd_schedule(self, schedule):
        self.set_calls.append(schedule)
        if self.error is not None:
            raise self.error
        return self.result

    async def get_dynamic_sd_schedule(self):
        return self.result


class _FakeRequest:
    def __init__(self, payload, engine, decode_error=None):
        self._payload = payload
        self._decode_error = decode_error
        self.app = SimpleNamespace(state=SimpleNamespace(engine_client=engine))

    async def json(self):
        if self._decode_error is not None:
            raise self._decode_error
        return self._payload


def _dev_routes():
    from vllm.entrypoints.serve.dev.rpc.api_router import router

    paths = {
        (route.path, tuple(sorted(route.methods)))
        for route in router.routes
        if hasattr(route, "methods")
    }
    return paths


def test_dev_routes_registered():
    paths = _dev_routes()
    assert ("/set_dynamic_sd_schedule", ("POST",)) in paths
    assert ("/get_dynamic_sd_schedule", ("GET",)) in paths


def _call_set_route(request):
    from vllm.entrypoints.serve.dev.rpc import api_router

    return asyncio.run(api_router.set_dynamic_sd_schedule(request))


def test_set_route_returns_dense_schedule():
    engine = _FakeEngineClient(result=[0, 2, 2])
    response = _call_set_route(
        _FakeRequest({"num_speculative_tokens_per_batch_size": [[1, 4, 2]]}, engine)
    )
    assert json.loads(response.body) == {"dense_schedule": [0, 2, 2]}
    assert engine.set_calls == [[[1, 4, 2]]]


def test_set_route_rejects_malformed_bodies():
    from fastapi import HTTPException

    engine = _FakeEngineClient(result=[])
    for bad in (
        _FakeRequest(["not", "a", "dict"], engine),
        _FakeRequest(
            {"num_speculative_tokens_per_batch_size": "nope"}, engine
        ),
        _FakeRequest(None, engine, decode_error=json.JSONDecodeError("x", "y", 0)),
    ):
        with pytest.raises(HTTPException) as exc:
            _call_set_route(bad)
        assert exc.value.status_code == HTTPStatus.BAD_REQUEST.value
    assert engine.set_calls == []


def test_set_route_maps_busy_engine_to_conflict():
    from fastapi import HTTPException

    engine = _FakeEngineClient(
        error=RuntimeError("set_dynamic_sd_schedule requires an idle engine")
    )
    with pytest.raises(HTTPException) as exc:
        _call_set_route(
            _FakeRequest({"num_speculative_tokens_per_batch_size": None}, engine)
        )
    assert exc.value.status_code == HTTPStatus.CONFLICT.value

    other = _FakeEngineClient(error=RuntimeError("boom"))
    with pytest.raises(HTTPException) as exc:
        _call_set_route(
            _FakeRequest({"num_speculative_tokens_per_batch_size": None}, other)
        )
    assert exc.value.status_code == HTTPStatus.INTERNAL_SERVER_ERROR.value


def test_get_route_returns_current_schedule():
    from vllm.entrypoints.serve.dev.rpc import api_router

    engine = _FakeEngineClient(result=[0, 1, 1])
    request = _FakeRequest(None, engine)
    response = asyncio.run(api_router.get_dynamic_sd_schedule(request))
    assert json.loads(response.body) == {"dense_schedule": [0, 1, 1]}
