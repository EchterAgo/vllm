# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for HY4-Flash DecodeBenchConnector and DFly synthetic acceptance."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.hy_v4.common import dfly_speculator
from vllm.models.hy_v4.common.dfly_target_reuse import (
    validate_connector_indexer_transfer,
)
from vllm.v1.kv_cache_interface import SparseCacheRole
from vllm.v1.worker.gpu.spec_decode.dfly.config import DFlySpeculatorConfig


@pytest.mark.parametrize("method", ["standard", "synthetic"])
def test_dfly_speculator_config_allows_standard_and_synthetic(method: str):
    spec = SimpleNamespace(
        enable_adaptive_verification=False,
        rejection_sample_method=method,
    )
    DFlySpeculatorConfig.apply_options(spec)


def test_dfly_speculator_config_rejects_unknown_rejection_method():
    spec = SimpleNamespace(
        enable_adaptive_verification=False,
        rejection_sample_method="typical_acceptance",
    )
    with pytest.raises(
        ValueError, match="DFly requires standard or synthetic target verification"
    ):
        DFlySpeculatorConfig.apply_options(spec)


@pytest.mark.parametrize(
    ("connector", "allowed"),
    [
        ("DecodeBenchConnector", True),
        ("NixlConnector", True),
        ("MooncakeConnector", True),
        ("LMCacheMPConnector", True),
        ("LMCacheConnectorV1", False),
    ],
)
def test_dfly_speculator_kv_connector_guard(monkeypatch, connector: str, allowed: bool):
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="fp8_ds_mla"),
        speculative_config=SimpleNamespace(kv_cache_dtype=None),
        kv_transfer_config=SimpleNamespace(kv_connector=connector),
        lora_config=None,
        parallel_config=SimpleNamespace(use_ubatching=False),
    )

    # Reaching DraftModelSpeculator.__init__ proves the guard passed.
    def _stop_init(self, vllm_config, device):
        raise RuntimeError("sentinel")

    monkeypatch.setattr(dfly_speculator.DraftModelSpeculator, "__init__", _stop_init)
    match = "sentinel" if allowed else "only with DecodeBenchConnector"
    with pytest.raises((RuntimeError, ValueError), match=match):
        dfly_speculator.HYV4DFlySpeculator(
            cfg,  # type: ignore[arg-type]
            torch.device("cpu"),
        )


def _indexer_group(*, enable_kv_transfer: bool, prefix_cacheable: bool):
    spec = SimpleNamespace(
        cache_role=SparseCacheRole.INDEXER,
    )
    group = SimpleNamespace(
        distinct_specs=(spec,),
        enable_kv_transfer=enable_kv_transfer,
        prefix_cacheable=prefix_cacheable,
    )
    return group


def _config(*groups):
    return SimpleNamespace(kv_cache_groups=list(groups))


def _mla_group():
    spec = SimpleNamespace(cache_role=SparseCacheRole.SPARSE)
    return SimpleNamespace(
        distinct_specs=(spec,),
        enable_kv_transfer=True,
        prefix_cacheable=True,
    )


def _consumer(is_kv_consumer: bool):
    return SimpleNamespace(is_kv_consumer=is_kv_consumer)


def test_connector_indexer_guard_allows_transferred_pool():
    config = _config(
        _mla_group(), _indexer_group(enable_kv_transfer=True, prefix_cacheable=True)
    )
    validate_connector_indexer_transfer(_consumer(True), config)


def test_connector_indexer_guard_no_connector_is_noop():
    config = _config(_indexer_group(enable_kv_transfer=False, prefix_cacheable=False))
    validate_connector_indexer_transfer(None, config)


def test_connector_indexer_guard_producer_only_is_noop():
    config = _config(_indexer_group(enable_kv_transfer=False, prefix_cacheable=False))
    validate_connector_indexer_transfer(_consumer(False), config)


@pytest.mark.parametrize(
    ("enable_kv_transfer", "prefix_cacheable"),
    [(False, True), (True, False), (False, False)],
)
def test_connector_indexer_guard_rejects_unrestorable_pool(
    enable_kv_transfer: bool, prefix_cacheable: bool
):
    config = _config(
        _mla_group(),
        _indexer_group(
            enable_kv_transfer=enable_kv_transfer,
            prefix_cacheable=prefix_cacheable,
        ),
    )
    with pytest.raises(ValueError, match="index-pool group"):
        validate_connector_indexer_transfer(_consumer(True), config)


def test_connector_indexer_guard_ignores_non_indexer_groups():
    # A non-indexer group that is not transferred must not trip the guard.
    config = _config(
        SimpleNamespace(
            distinct_specs=(SimpleNamespace(cache_role=None),),
            enable_kv_transfer=False,
            prefix_cacheable=False,
        )
    )
    validate_connector_indexer_transfer(_consumer(True), config)
