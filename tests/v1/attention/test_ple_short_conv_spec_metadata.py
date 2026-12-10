# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for spec_req_idx_cpu binding in the PLE short-conv builder.

Covers fork commit aab092e8c71 ("Bind spec_req_idx_cpu for all-speculative
batches"): before the fix, a fully-speculative batch (num_decodes == 0 and
num_prefills == 0, e.g. the MTP spec-decode warmup) raised
``UnboundLocalError: spec_req_idx_cpu`` because the variable was only bound
in the mixed-batch branch. All tensors are CPU so this runs without CUDA.
"""

import inspect
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionMetadata,
    PleShortConvAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import MambaSpec

BLOCK_SIZE = 16


def _make_builder(*, enable_prefix_caching: bool, num_spec_tokens: int = 2):
    """Builder wired by hand (no layers / device buffers / CUDA needed for
    the CPU metadata path)."""
    builder = object.__new__(PleShortConvAttentionMetadataBuilder)
    builder.use_spec_decode = True
    builder.num_spec_tokens = num_spec_tokens
    builder.num_spec = num_spec_tokens
    builder.kv_cache_spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((BLOCK_SIZE, 8),),
        dtypes=(torch.float32,),
    )
    builder.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=enable_prefix_caching)
    )
    builder.num_speculative_blocks = 1
    builder.use_full_cuda_graph = False
    builder.checkpoint_builder = None
    # Persistent align-mode carry buffers (padded copies are only used for
    # full-CUDA-graph replay, but the group table references them always).
    for attr in ("ple_src_d", "ple_dst_d", "ple_src_spec", "ple_dst_spec"):
        setattr(builder, attr, torch.empty((8,), dtype=torch.int32))
    return builder


def _make_common_metadata(
    *,
    query_lens: list[int],
    seq_lens: list[int],
    block_table: list[list[int]],
) -> CommonAttentionMetadata:
    num_reqs = len(query_lens)
    total_tokens = sum(query_lens)
    qsl = torch.tensor([0, *torch.tensor(query_lens).cumsum(0).tolist()], dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl.clone(),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        num_reqs=num_reqs,
        num_actual_tokens=total_tokens,
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=torch.tensor(block_table, dtype=torch.int32),
        slot_mapping=torch.zeros(total_tokens, dtype=torch.int64),
    )


@pytest.mark.parametrize("enable_prefix_caching", [False, True])
def test_all_speculative_batch_binds_spec_req_idx_cpu(enable_prefix_caching: bool):
    builder = _make_builder(enable_prefix_caching=enable_prefix_caching)
    # Two requests, every one a spec-decode request (draft tokens >= 0) with
    # uniform query_len = num_spec + 1 == 3: the exact warmup shape that
    # triggered the UnboundLocalError.
    m = _make_common_metadata(
        query_lens=[3, 3],
        seq_lens=[17, 33] if enable_prefix_caching else [10, 12],
        block_table=[[1, 2, 3, 4], [5, 6, 7, 8]],
    )
    metadata = builder.build(
        0,
        m,
        num_accepted_tokens=torch.tensor([3, 2], dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([2, 2], dtype=torch.int32),
    )

    assert isinstance(metadata, PleShortConvAttentionMetadata)
    assert metadata.num_spec_decodes == 2
    assert metadata.num_decodes == 0
    assert metadata.num_prefills == 0
    assert metadata.num_spec_decode_tokens == 6
    assert metadata.num_prefill_tokens == 0
    # All-spec path: no token permutation, trailing padding only.
    assert metadata.spec_token_indx is None
    assert metadata.non_spec_token_indx is None
    assert metadata.non_spec_query_start_loc is None
    assert torch.equal(metadata.spec_query_start_loc, torch.tensor([0, 3, 6]))


def test_all_speculative_align_mode_carries_spec_rows():
    # Prefix caching ("align" mode): _ple_align_fields consumes the hoisted
    # spec_req_idx_cpu to build the per-row state carry. This is the call
    # site that referenced the unbound variable before the fix.
    builder = _make_builder(enable_prefix_caching=True)
    m = _make_common_metadata(
        query_lens=[3, 3],
        seq_lens=[17, 33],
        block_table=[[1, 2, 3, 4], [5, 6, 7, 8]],
    )
    metadata = builder.build(
        0,
        m,
        num_accepted_tokens=torch.tensor([3, 2], dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([2, 2], dtype=torch.int32),
    )

    assert metadata.ple_block_size == BLOCK_SIZE
    assert metadata.ple_kmax == 0 // BLOCK_SIZE + 2
    # spec rows: src = block of last computed token, dst = block of last
    # scheduled token (seq_lens 17/33 -> dst cols 1/2; num_computed 14/30 ->
    # src cols 0/1 on the raw block table).
    assert metadata.ple_src_spec is not None
    assert metadata.ple_dst_spec is not None
    assert metadata.ple_src_spec.tolist() == [1, 6]
    assert metadata.ple_dst_spec.tolist() == [2, 7]
    # Non-spec groups are absent for an all-spec batch.
    assert metadata.ple_src_d is None
    assert metadata.ple_src_p is None


def test_mixed_batch_still_binds_spec_and_non_spec_indices():
    # Contrast case: one spec request + one plain decode. This branch bound
    # spec_req_idx_cpu even before the fix; keep it working.
    builder = _make_builder(enable_prefix_caching=False)
    m = _make_common_metadata(
        query_lens=[3, 1],
        seq_lens=[10, 12],
        block_table=[[1, 2], [3, 4]],
    )
    metadata = builder.build(
        0,
        m,
        num_accepted_tokens=torch.tensor([3, 1], dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([2, -1], dtype=torch.int32),
    )

    assert metadata.num_spec_decodes == 1
    assert metadata.num_decodes == 1
    assert metadata.num_prefills == 0
    assert metadata.num_spec_decode_tokens == 3
    assert metadata.num_decode_tokens == 1
    assert metadata.spec_token_indx is not None
    assert metadata.non_spec_token_indx is not None
    assert metadata.spec_token_indx.tolist() == [0, 1, 2]
    assert metadata.non_spec_token_indx.tolist() == [3]


def test_spec_req_idx_cpu_binding_is_hoisted_above_the_branch():
    # Structural guard: the assignment must live before the
    # ``num_decodes == 0 and num_prefills == 0`` branch so the unconditional
    # _ple_align_fields call can reference it for all-spec batches.
    src = inspect.getsource(PleShortConvAttentionMetadataBuilder.build)
    bind = src.index("spec_req_idx_cpu = spec_sequence_masks_cpu.nonzero")
    branch = src.index("if num_decodes == 0 and num_prefills == 0:")
    use = src.index("self._ple_align_fields(")
    assert bind < branch < use
