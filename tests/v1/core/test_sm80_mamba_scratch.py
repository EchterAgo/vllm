# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba speculative scratch as the fork's KV planning charges it
(vllm/v1/core/ampere_kv_planning.py): only running requests hold it, and it
is exactly the scratch part of the spec's footprint.

v0.35 port: the align mode and the draft-position state pages moved from
``MambaSpec`` to ``MambaManager.Params`` (upstream removal #63830); the
per-request footprint of a group is now the layer config's
``max_memory_usage_bytes`` (manager policy x layout), and the group-level
scratch view is ``_group_scratch_blocks``. The spec-level
``speculative_scratch_bytes`` still answers for non-Mamba specs (0) and
charges only what a bare spec carries (in-flight states, flag-gated)."""

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec
from vllm.v1.core.ampere_kv_planning import (
    _group_scratch_blocks,
    speculative_scratch_bytes,
)

pytestmark = pytest.mark.cpu_test


def _mamba_group(block_size: int, num_speculative_blocks: int):
    spec = MambaSpec(
        block_size=block_size,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
    )
    # v0.35: align mode + draft-position pages are the group's manager policy.
    layer_config = MambaManager.layer_config(
        spec,
        enable_prefix_caching=True,
        num_speculative_blocks=num_speculative_blocks,
    )
    return spec, new_kv_cache_group(["mamba_layer"], layer_config)


@pytest.mark.parametrize("num_speculative_blocks", [0, 3])
def test_mamba_speculative_scratch_bounded_by_running_requests(
    num_speculative_blocks,
):
    """Runtime scratch never exceeds max_num_seqs * num_speculative_blocks.

    Capacity planning reserves exactly that many blocks per Mamba group
    (see `vllm.v1.core.ampere_kv_planning.pool_concurrency_limit`), so the allocator
    must not let the scratch footprint grow with the number of requests
    *served*, only with the number of requests running at once.
    """
    block_size = 1152
    max_num_seqs = 8
    _, group = _mamba_group(block_size, num_speculative_blocks)
    pool = BlockPool(num_gpu_blocks=4096, enable_caching=False, hash_block_size=128)
    manager = MambaManager(
        group,
        pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    initial_free = pool.get_num_free_blocks()
    request_ids = [f"r{i}" for i in range(max_num_seqs)]
    peak_held = 0

    # Two full batches back to back: prefill in chunks, then decode. The
    # second batch must not inflate the peak -- freed scratch is reusable.
    for _round in range(2):
        for target in range(block_size, 16 * block_size + 1, block_size):
            for request_id in request_ids:
                computed = target - block_size
                manager.remove_skipped_blocks(request_id, computed)
                manager.get_num_blocks_to_allocate(
                    request_id, target, [], computed, computed, target
                )
                manager.allocate_new_blocks(request_id, target, target)
                peak_held = max(peak_held, initial_free - pool.get_num_free_blocks())
        # Decode steps: the speculative scratch is relocated, not re-allocated.
        for step in range(1, 40):
            target = 16 * block_size + step
            for request_id in request_ids:
                manager.remove_skipped_blocks(request_id, target - 1)
                manager.get_num_blocks_to_allocate(
                    request_id, target, [], target - 1, target - 1, target
                )
                manager.allocate_new_blocks(request_id, target, target)
                peak_held = max(peak_held, initial_free - pool.get_num_free_blocks())
        for request_id in request_ids:
            manager.free(request_id)
        assert pool.get_num_free_blocks() == initial_free

    # 2 live state blocks per request, plus the speculative scratch.
    assert peak_held == max_num_seqs * (2 + num_speculative_blocks)
    scratch_held = peak_held - max_num_seqs * 2
    assert scratch_held == max_num_seqs * num_speculative_blocks


def test_mamba_speculative_scratch_bytes_matches_spec():
    """`_group_scratch_blocks` is exactly the scratch part of the footprint."""
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig

    model_config = ModelConfig(
        "Qwen/Qwen1.5-7B", runner="generate", dtype="float16", max_model_len=32768
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=2048,
            enable_chunked_prefill=True,
            max_model_len=32768,
            is_encoder_decoder=model_config.is_encoder_decoder,
            async_scheduling=False,
        ),
        # v0.35: align mode is prefix caching (no `mamba_cache_mode` field).
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=True),
    )
    for num_speculative_blocks in (0, 1, 3):
        spec, group = _mamba_group(1152, num_speculative_blocks)
        from vllm.v1.kv_cache_interface import KVCacheLayerConfig

        lc = KVCacheLayerConfig(group.manager_config, spec)
        scratch = _group_scratch_blocks(group, vllm_config) * spec.page_size_bytes
        assert scratch == num_speculative_blocks * spec.page_size_bytes
        assert (
            lc.max_memory_usage_bytes(vllm_config) - scratch
            == 2 * spec.page_size_bytes
        )
        # The spec-level view of a v0.35 MambaSpec carries no draft pages
        # (they live in the group's params); with the in-flight flag off it
        # reports zero, leaving the reservation to the group-level view.
        assert speculative_scratch_bytes(spec, vllm_config) == 0
    # Groups whose manager is not Mamba carry no scratch at all.
    full = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    assert speculative_scratch_bytes(full, vllm_config) == 0
    full_group = new_kv_cache_group(["full"], full)
    assert _group_scratch_blocks(full_group, vllm_config) == 0
