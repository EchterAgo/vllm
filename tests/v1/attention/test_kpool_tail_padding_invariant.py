# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the invariant that keeps kpool-tail padding harmless.

``compute_kpool_tail_slot_mapping`` rewrites the real tokens of the batch onto
each request's circular tail block.  That is only safe because of a chain of
facts elsewhere in the tree, and the failure it would cause is an illegal
memory access under FULL cudagraph replay -- not a wrong answer -- so it is
worth pinning:

1. ``CircularBufferManager.uses_slot_mapping`` is False (v0.35: the ring is an
   ``AttentionSpec`` layout under that manager; ``CircularBufferSpec`` is
   gone), so the generic slot-mapping kernel never writes real slots for the
   tail group;
2. that kernel writes ``PAD_SLOT_ID`` for mapping-disabled groups and clears
   the rest of the buffer to ``PAD_SLOT_ID``;
3. ``PAD_SLOT_ID`` is negative;
4. the tail-seed kernel returns early on a negative slot.

Break any one of them and padded rows start addressing real pool-cache slots.
v0.35 additionally rebuilt the helper itself: it now owns a caller-supplied
persistent ``out_full`` buffer that it re-fills with -1 every build (address
stability for FULL graphs), so padded rows -- and rows of requests without a
tail block -- are the sentinel by construction.  The pool-granular
``slot_mapping`` argument is *not* copied into them any more: it addresses the
indexer cache, not the ring.  This file pins both halves of that contract.

    pytest -q tests/v1/attention/test_kpool_tail_padding_invariant.py
"""

import inspect

import torch

from vllm.models.glm5next.nvidia.ops import kpool_compress
from vllm.v1.attention.backends.mla.indexer import compute_kpool_tail_slot_mapping
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu import block_table
import tests.v1.core.utils as core_utils

KPOOL = 4


def tail_spec():
    # v0.35: the ring is an attention layout under CircularBufferManager; the
    # no-slot-mapping property is the manager's, mirrored onto the group.
    return core_utils.new_kv_cache_group(
        ["tail"],
        AttentionSpec(
            block_size=KPOOL,
            num_kv_heads=2,
            head_size=128,
            head_size_v=0,
            dtype=torch.bfloat16,
        ),
        manager_config=CircularBufferManager.config(),
    )


def test_the_pad_sentinel_is_negative():
    """Every downstream guard is a sign test, not an equality test."""
    assert PAD_SLOT_ID < 0


def test_the_tail_group_never_gets_a_generic_slot_mapping():
    # The group property is a boolean `and`, so check the value, not identity.
    assert not tail_spec().uses_slot_mapping
    assert CircularBufferManager.uses_slot_mapping is False


def test_the_generic_kernel_pads_disabled_groups_with_the_sentinel():
    src = inspect.getsource(block_table)
    assert "slot_ids = tl.where(mapping_enabled & is_real_req, slot_ids, PAD_ID)" in src
    assert (
        "tl.store(slot_mapping_ptr + offset, PAD_ID, mask=offset < max_num_tokens)"
        in src
    )
    assert "PAD_ID=PAD_SLOT_ID" in src


def test_the_tail_seed_kernel_skips_negative_slots():
    src = getattr(
        kpool_compress._kpool_tail_seed_kernel, "src", None
    ) or inspect.getsource(kpool_compress._kpool_tail_seed_kernel)
    body = src[src.index("t = tl.load(tslot_ptr") :]
    assert "if t < 0:" in body
    assert body.index("return") < body.index("blk = t // RING")


def _call(poisoned: torch.Tensor, out_full: torch.Tensor):
    positions = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.int64)
    query_start_loc = torch.tensor([0, 4, 6], dtype=torch.int64)
    block_table_tensor = torch.zeros(2, 8, dtype=torch.int32)
    block_table_tensor[:, 0] = torch.tensor([5, 9], dtype=torch.int32)
    return compute_kpool_tail_slot_mapping(
        poisoned,
        block_table_tensor,
        query_start_loc,
        positions,
        6,
        2,
        KPOOL,
        out_full,
    )


def test_the_helper_never_copies_the_pool_mapping_through():
    """v0.35 contract: the helper re-fills its persistent buffer with -1 and
    writes only the batch's real tokens; the pool-granular `slot_mapping` it
    is handed is addressing context the tail kernels must not use, so poison
    there must not surface anywhere in the result."""
    poisoned = torch.arange(10, dtype=torch.int64) + 1000
    out = _call(poisoned, torch.arange(16, dtype=torch.int64) + 5000)

    # Real tokens land in their own request's circular block.
    assert out[:4].tolist() == [5 * KPOOL + i for i in range(4)]
    assert out[4:6].tolist() == [9 * KPOOL, 9 * KPOOL + 1]
    # Padded rows are the sentinel, not the poison and not stale buffer.
    assert (out[6:] == -1).all()
    assert not (out == poisoned).any()


def test_a_null_tail_block_maps_to_the_sentinel():
    """A request whose first block is still 0 (no ring claimed) gets -1 rows,
    never block 0's real slots -- the one mapping decision the helper makes
    itself."""
    out_full = torch.empty(0, dtype=torch.int64)  # replaced below
    positions = torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.int64)
    query_start_loc = torch.tensor([0, 4, 6], dtype=torch.int64)
    block_table_tensor = torch.zeros(2, 8, dtype=torch.int32)
    block_table_tensor[1, 0] = 9  # request 0 has no block yet
    out_full = torch.full((10,), PAD_SLOT_ID, dtype=torch.int64)
    out = compute_kpool_tail_slot_mapping(
        torch.zeros(10, dtype=torch.int64),
        block_table_tensor,
        query_start_loc,
        positions,
        6,
        2,
        KPOOL,
        out_full,
    )
    assert (out[:4] == -1).all()
    assert out[4:6].tolist() == [9 * KPOOL, 9 * KPOOL + 1]


def test_production_padding_stays_at_the_sentinel():
    """The same call with the padding the runner actually supplies, through
    the builder's persistent -1 buffer."""
    slot_mapping = torch.full((10,), PAD_SLOT_ID, dtype=torch.int64)
    out = _call(slot_mapping, torch.full((10,), -1, dtype=torch.int64))

    assert (out[6:] == PAD_SLOT_ID).all()
    assert (out[:6] >= 0).all()