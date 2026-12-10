# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV block zeroing regressions.

Ported to the v0.35 kv-cache API after the rebase (the ``SlidingWindowSpec``
dataclass was dropped; virtual splitting is now spec-generic), and extended
with the fork's mamba-state coverage (commit 50db960a226, "Zero mamba state
blocks on (re)allocation") at the bottom of the file.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import dense_kv_cache_views
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    MambaSpec,
)
from vllm.v1.worker import utils as worker_utils
from vllm.v1.worker.utils import (
    AttentionGroup,
    KVBlockZeroer,
    _zero_kv_blocks_kernel,
)


DEVICE = current_platform.device_type


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_attention_blocks_are_zeroed():
    device = torch.device(DEVICE)
    spec = AttentionSpec(block_size=2, num_kv_heads=1, head_size=1, dtype=torch.uint8)
    storage = torch.ones((4, 1, 2, 2), dtype=torch.uint8, device=device)
    layer_name = "draft.self_attn"
    zeroer = KVBlockZeroer(
        device,
        attn_groups_iter=[AttentionGroup(None, [layer_name], spec, 0)],
        kernel_block_sizes=[2],
        static_forward_context={
            layer_name: SimpleNamespace(kv_cache=storage),
        },
        num_blocks=4,
    )

    zeroer.zero_block_ids([[1]])
    torch.accelerator.synchronize()

    expected = torch.ones_like(storage)
    expected[1] = 0
    assert torch.equal(storage, expected)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_layers_in_one_group_may_use_different_kernel_pages_per_block():
    """Derive kernel pages per block from each layer's allocation."""
    device = torch.device(DEVICE)
    num_blocks = 4
    spec = AttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.int32,
    )
    # Two kernel pages per logical block.
    wide = torch.ones((num_blocks * 2, 3), dtype=torch.int32, device=device)
    # One kernel page per logical block, carved out of a larger allocation so
    # an over-strided write lands in the guard region instead of faulting or
    # silently hitting another tensor.
    narrow_backing = torch.ones((num_blocks * 3, 5), dtype=torch.int32, device=device)
    narrow = narrow_backing[:num_blocks]

    zeroer = KVBlockZeroer(
        device,
        attn_groups_iter=[
            AttentionGroup(
                None,
                ["wide", "narrow"],
                spec,
                0,
            )
        ],
        kernel_block_sizes=[1],
        static_forward_context={
            "wide": SimpleNamespace(kv_cache=wide),
            "narrow": SimpleNamespace(kv_cache=narrow),
        },
        num_blocks=num_blocks,
    )

    zeroer.zero_block_ids([[num_blocks - 1]])
    torch.accelerator.synchronize()

    expected_wide = torch.ones_like(wide)
    expected_wide[2 * (num_blocks - 1) :] = 0
    assert torch.equal(wide, expected_wide)

    expected_narrow = torch.ones_like(narrow_backing)
    expected_narrow[num_blocks - 1] = 0
    assert torch.equal(narrow_backing, expected_narrow)


def _zeroer_for(
    storages: list[torch.Tensor],
    *,
    addrs: list[int] | None = None,
    strides: list[int] | None = None,
    extents: list[int] | None = None,
    group: int = 0,
) -> KVBlockZeroer:
    """Minimal zeroer state for contiguous [num_blocks, page] test storages.

    Built directly so tests can focus on kernel behavior without constructing
    model attention groups. Defaults describe the dense case: addressing
    stride == zeroed extent (in elements), one kv-cache group.
    """
    device = storages[0].device
    pages = [s.shape[-1] for s in storages]
    zeroer = KVBlockZeroer.__new__(KVBlockZeroer)
    zeroer.device = device
    meta = zeroer.build_meta(
        addrs or [s.data_ptr() for s in storages],
        strides or pages,
        extents or pages,
    )
    zeroer._group_meta = {group: meta}
    return zeroer


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_block_ids_are_not_overwritten_while_copy_is_in_flight():
    device = torch.device(DEVICE)
    num_blocks = 4
    page_size_el = 4
    storage = torch.ones((num_blocks, page_size_el), dtype=torch.int32, device=device)
    zeroer = _zeroer_for([storage])

    stream = torch.Stream(device)
    with stream:
        # Keep the first nonblocking H2D copy pending while the host submits the
        # second call. Each call must stage from its own pinned source so the
        # first copy is not corrupted before it runs.
        if current_platform.is_cuda_alike():
            torch.cuda._sleep(10_000_000)
        zeroer.zero_block_ids([[1]])
        zeroer.zero_block_ids([[2]])
    stream.synchronize()

    assert torch.all(storage[0] == 1)
    assert torch.all(storage[1] == 0)
    assert torch.all(storage[2] == 0)
    assert torch.all(storage[3] == 1)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_non_uniform_page_sizes():
    """Two segments with different page sizes (e.g. MLA + DSA indexer)."""
    device = torch.device(DEVICE)
    num_blocks = 4
    storage_a = torch.ones((num_blocks, 10496), dtype=torch.int32, device=device)
    storage_b = torch.ones((num_blocks, 2112), dtype=torch.int32, device=device)
    zeroer = _zeroer_for([storage_a, storage_b])

    stream = torch.Stream(device)
    with stream:
        zeroer.zero_block_ids([[1, 2]])
    stream.synchronize()

    for storage in (storage_a, storage_b):
        assert torch.all(storage[0] == 1)
        assert torch.all(storage[1] == 0)
        assert torch.all(storage[2] == 0)
        assert torch.all(storage[3] == 1)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_interleaved_layer_views_zero_only_their_own_bytes():
    """THE STRIPE REGRESSION GUARD (#50576).

    DSv4's per-layer caches can be interleaved views over one pool: the block
    stride spans every layer, so a kernel that derives the zeroed EXTENT from
    the stride wipes a whole pool stripe -- including the head of neighboring
    live blocks. Model the pool as [num_blocks, num_layers, page]: each layer
    view has stride num_layers * page but owns only page elements per block.
    """
    device = torch.device(DEVICE)
    num_blocks, num_layers, page = 4, 3, 64
    pool = torch.ones((num_blocks, num_layers, page), dtype=torch.int32, device=device)
    stride = num_layers * page
    # One segment per layer view, addressed from the layer's first block.
    zeroer = _zeroer_for(
        [pool],
        addrs=[pool.data_ptr() + layer * page * 4 for layer in (0, 2)],
        strides=[stride, stride],
        extents=[page, page],
    )

    zeroer.zero_block_ids([[1]])
    torch.accelerator.synchronize()

    assert torch.all(pool[0] == 1) and torch.all(pool[2:] == 1)
    assert torch.all(pool[1, 0] == 0), "layer 0's block 1 must be zeroed"
    assert torch.all(pool[1, 2] == 0), "layer 2's block 1 must be zeroed"
    # The stripe bug would have wiped this live neighboring layer too.
    assert torch.all(pool[1, 1] == 1), "layer 1 is NOT registered and must survive"


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_block_ids_are_group_scoped():
    """THE CROSS-GROUP REGRESSION GUARD (#50576).

    Block ids are only meaningful within their own kv-cache group: with
    virtual block splitting the same id maps to different pages in groups
    with different geometry. Zeroing group 0's new block must not touch
    group 1's identically-numbered live block.
    """
    device = torch.device(DEVICE)
    storage_a = torch.ones((4, 128), dtype=torch.int32, device=device)
    storage_b = torch.ones((4, 96), dtype=torch.int32, device=device)

    zeroer = _zeroer_for([storage_a])
    zeroer._group_meta[1] = zeroer.build_meta([storage_b.data_ptr()], [96], [96])

    zeroer.zero_block_ids([[1], [3]])
    torch.accelerator.synchronize()

    assert torch.all(storage_a[1] == 0) and torch.all(storage_b[3] == 0)
    # The flat-list bug applied every id to every group.
    assert torch.all(storage_a[3] == 1), "group 0 must not zero group 1's id"
    assert torch.all(storage_b[1] == 1), "group 1 must not zero group 0's id"


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_virtual_block_split_zeroes_every_sub_block():
    """Kernel block size < logical block size: one logical block spans
    ratio kernel blocks, each zeroed only over the layer's own page."""
    device = torch.device(DEVICE)
    num_blocks, page = 4, 48
    # Two kernel blocks per logical block, interleaved with a neighbor view
    # (column 1) that must survive.
    pool = torch.ones((num_blocks * 2, 2, page), dtype=torch.int32, device=device)
    # v0.35 dropped SlidingWindowSpec; virtual splitting is spec-generic, so
    # a plain AttentionSpec exercises the same ratio path.
    spec = AttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.int32,
    )
    zeroer = KVBlockZeroer(
        device,
        attn_groups_iter=[AttentionGroup(None, ["layer"], spec, 0)],
        kernel_block_sizes=[1],
        static_forward_context={"layer": SimpleNamespace(kv_cache=pool[:, 0, :])},
        num_blocks=num_blocks,
    )

    # Logical block 1 = kernel blocks 2 and 3.
    zeroer.zero_block_ids([[1]])
    torch.accelerator.synchronize()

    assert torch.all(pool[:2, 0] == 1) and torch.all(pool[4:, 0] == 1)
    assert torch.all(pool[2, 0] == 0) and torch.all(pool[3, 0] == 0)
    assert torch.all(pool[:, 1] == 1), "the interleaved neighbor must survive"


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_packed_segment_zeros_only_its_last_block_page():
    """A packed KV segment steps by block stride but clears only its page."""
    device = torch.device(DEVICE)
    num_blocks = 4
    block_stride_el = 12
    page_size_el = 4
    page_offset_el = 3
    backing = torch.ones(
        (num_blocks, block_stride_el), dtype=torch.int32, device=device
    )

    zeroer = _zeroer_for(
        [backing],
        addrs=[backing.data_ptr() + page_offset_el * backing.element_size()],
        strides=[block_stride_el],
        extents=[page_size_el],
    )

    zeroer.zero_block_ids([[num_blocks - 1]])
    torch.accelerator.synchronize()

    expected = torch.ones_like(backing)
    expected[-1, page_offset_el : page_offset_el + page_size_el] = 0
    assert torch.equal(backing, expected)


def test_large_dsv4_launch_geometry(monkeypatch):
    """Keep the failing DSV4 shape efficient and within launch limits."""
    device = torch.device("cpu")
    n_blocks, n_segs = 6870, 181
    layer_names = [f"layer.{i}" for i in range(n_segs)]
    page_sizes = [9344 if i % 2 == 0 else 292 for i in range(n_segs)]
    spec = AttentionSpec(
        block_size=1,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.int32,
    )
    storages = {
        name: torch.ones((1, page_size), dtype=torch.int32)
        for name, page_size in zip(layer_names, page_sizes)
    }
    zeroer = KVBlockZeroer(
        device,
        attn_groups_iter=[AttentionGroup(None, layer_names, spec, 0)],
        kernel_block_sizes=[1],
        static_forward_context={
            name: SimpleNamespace(kv_cache=storage)
            for name, storage in storages.items()
        },
        num_blocks=1,
    )

    assert set(zeroer._group_meta) == {0}
    _, _, seg_page_sizes, max_chunks, blk_size, n_segs = zeroer._group_meta[0]
    assert seg_page_sizes.tolist() == page_sizes
    assert (max_chunks, blk_size, n_segs) == (10, 1024, 181)

    captured_grids = []

    class FakeKernel:
        def __getitem__(self, grid):
            captured_grids.append(grid)
            return lambda *args, **kwargs: None

    monkeypatch.setattr(worker_utils, "_zero_kv_blocks_kernel", FakeKernel())
    monkeypatch.setattr(
        worker_utils,
        "async_tensor_h2d",
        lambda values, **kwargs: torch.tensor(values, dtype=torch.int64),
    )

    zeroer.zero_block_ids([list(range(n_blocks))])

    old_max_chunks = max(page_sizes) // 4
    assert math.prod((n_blocks, n_segs, old_max_chunks)) > 2**31 - 1
    assert captured_grids == [(n_blocks, n_segs, max_chunks)]


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_warmup_compiles_for_all_block_counts():
    """After warmup, no launch should trigger a first-request JIT compile.

    The block count is carried by the launch grid, so changing it must reuse
    the warmup's compiled kernel.
    """
    device = torch.device(DEVICE)
    num_blocks = 64
    storage = torch.ones((num_blocks, 4), dtype=torch.int32, device=device)
    zeroer = _zeroer_for([storage])

    def compiled_variants() -> set:
        return {
            key
            for caches in _zero_kv_blocks_kernel.device_caches.values()
            for key in caches[0]
        }

    zeroer.warmup(num_blocks)
    torch.accelerator.synchronize()
    warmed = compiled_variants()
    assert warmed

    for n_blocks in (1, 2, 3, 16, 32):
        zeroer.zero_block_ids([list(range(n_blocks))])
    torch.accelerator.synchronize()

    assert compiled_variants() == warmed


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_warmup_respects_available_block_count():
    """An empty KV cache must not be warmed with out-of-range block IDs."""
    device = torch.device(DEVICE)
    storage = torch.ones((1, 4), dtype=torch.int32, device=device)
    zeroer = _zeroer_for([storage])

    zeroer.warmup(0)
    torch.accelerator.synchronize()

    assert torch.all(storage == 1)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
@pytest.mark.parametrize("layout", list(KVCacheLayout))
def test_zeroes_exactly_one_block_per_layer(layout: KVCacheLayout):
    """The zeroer must zero every byte of the target block in every layer and nothing
    outside it — per head-group region under LHBNC, and never past the target block's
    tile under block-major layouts (no out-of-bounds writes, no clobbering)."""
    device = torch.device(DEVICE)
    num_blocks, num_layers = 4, 2
    spec = AttentionSpec(block_size=4, num_kv_heads=2, head_size=8, dtype=torch.float32)
    raw = torch.empty(
        num_blocks * num_layers * spec.page_size_bytes,
        dtype=torch.int8,
        device=device,
    ).fill_(1)
    views = dense_kv_cache_views(raw, spec, num_blocks, num_layers, layout)
    groups = [
        AttentionGroup(
            backend=None,
            layer_names=[f"layer.{i}" for i in range(num_layers)],
            kv_cache_spec=spec,
            kv_cache_group_id=0,
        )
    ]
    ctx = {f"layer.{i}": SimpleNamespace(kv_cache=views[i]) for i in range(num_layers)}
    zeroer = KVBlockZeroer(
        device,
        attn_groups_iter=iter(groups),
        kernel_block_sizes=[spec.block_size],
        static_forward_context=ctx,
        num_blocks=num_blocks,
    )
    zeroer.zero_block_ids([[2]])
    torch.accelerator.synchronize()

    for view in views:
        assert (view[2] == 0).all(), layout
        for b in (0, 1, 3):
            assert (view[b].view(torch.int8) == 1).all(), layout
    zero_bytes = int((raw == 0).sum().item())
    assert zero_bytes == num_layers * spec.page_size_bytes, layout


# ---------------------------------------------------------------------------
# fork regression: [Bugfix][Mamba] Zero mamba state blocks on (re)allocation
# (commit 50db960a226)
#
# Before the fix, three links of the mamba zeroing chain were broken:
#   * MambaManager.zeroes_new_blocks was False, so the scheduler never
#     recorded freshly (re)allocated mamba state blocks;
#   * MambaManager.allocate_new_blocks (align mode) called
#     block_pool.get_new_blocks directly, bypassing the base-class recording;
#   * KVBlockZeroer only walked AttentionSpec groups and skipped the tuple
#     kv_cache bindings mamba layers register (conv / recurrent / RecoverSSM
#     records), so even a recorded id zeroed nothing.
# A reallocated mamba state block was therefore read back with the previous
# tenant's bytes (state poisoning after aborted prefills on hybrid models).
# ---------------------------------------------------------------------------


def _mamba_spec() -> MambaSpec:
    return MambaSpec(
        block_size=4,
        shapes=((2, 3), (8,)),
        dtypes=(torch.float16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_mamba_spec_group_is_walked_and_tuple_binding_is_unpacked():
    """The zeroer covers MambaSpec groups and unpacks tuple-valued bindings."""
    device = torch.device(DEVICE)
    num_blocks = 4
    conv = torch.ones((num_blocks, 2, 3), dtype=torch.float16, device=device)
    recurrent = torch.ones((num_blocks, 8), dtype=torch.float32, device=device)
    recover_records = torch.ones((num_blocks, 6), dtype=torch.int32, device=device)
    layer_name = "decoder.layers.0.linear_attn"
    zeroer = KVBlockZeroer(
        device,
        attn_groups_iter=[
            AttentionGroup(None, [layer_name], _mamba_spec(), kv_cache_group_id=0)
        ],
        kernel_block_sizes=[4],
        static_forward_context={
            # Mamba layers bind a tuple of state tensors, not a single view.
            layer_name: SimpleNamespace(kv_cache=(conv, recurrent, recover_records)),
        },
        num_blocks=num_blocks,
    )

    zeroer.zero_block_ids([[2]])
    torch.accelerator.synchronize()

    for state in (conv, recurrent, recover_records):
        assert torch.all(state[2] == 0), "newly allocated state block must be zeroed"
        for live in (0, 1, 3):
            assert torch.all(state[live] == 1), f"block {live} must survive"


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_mamba_binding_skips_non_tensor_entries_and_other_devices():
    device = torch.device(DEVICE)
    num_blocks = 4
    conv = torch.ones((num_blocks, 2, 3), dtype=torch.float16, device=device)
    layer_name = "decoder.layers.0.linear_attn"
    zeroer = KVBlockZeroer(
        device,
        attn_groups_iter=[
            AttentionGroup(None, [layer_name], _mamba_spec(), kv_cache_group_id=0)
        ],
        kernel_block_sizes=[4],
        static_forward_context={
            layer_name: SimpleNamespace(
                kv_cache=(
                    conv,
                    None,  # bound slot without a tensor: skipped, not crashed
                    torch.ones((num_blocks, 8), dtype=torch.float32, device="cpu"),
                )
            ),
        },
        num_blocks=num_blocks,
    )

    zeroer.zero_block_ids([[1]])
    torch.accelerator.synchronize()
    assert torch.all(conv[1] == 0)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="CUDA or XPU required",
)
def test_mamba_group_ids_stay_group_scoped_against_attention_group():
    """A mamba group's ids must not zero the identically numbered attention
    block (the per-group segment table from #50576 applies to MambaSpec too)."""
    device = torch.device(DEVICE)
    num_blocks = 4
    attn_layer, mamba_layer = "draft.self_attn", "decoder.layers.0.linear_attn"
    attn_storage = torch.ones((num_blocks, 1, 2, 2), dtype=torch.uint8, device=device)
    conv = torch.ones((num_blocks, 2, 3), dtype=torch.float16, device=device)
    recurrent = torch.ones((num_blocks, 8), dtype=torch.float32, device=device)
    zeroer = KVBlockZeroer(
        device,
        attn_groups_iter=[
            AttentionGroup(
                None,
                [attn_layer],
                AttentionSpec(block_size=2, num_kv_heads=1, head_size=1,
                              dtype=torch.uint8),
                kv_cache_group_id=0,
            ),
            AttentionGroup(
                None, [mamba_layer], _mamba_spec(), kv_cache_group_id=1
            ),
        ],
        kernel_block_sizes=[2, 4],
        static_forward_context={
            attn_layer: SimpleNamespace(kv_cache=attn_storage),
            mamba_layer: SimpleNamespace(kv_cache=(conv, recurrent)),
        },
        num_blocks=num_blocks,
    )

    # Only group 1 (mamba) got a new block.
    zeroer.zero_block_ids([[], [3]])
    torch.accelerator.synchronize()
    assert torch.all(conv[3] == 0) and torch.all(recurrent[3] == 0)
    assert torch.all(attn_storage == 1), "attention group must not zero group 1's id"


def test_mamba_manager_declares_its_blocks_for_zeroing():
    from vllm.v1.core.single_type_kv_cache_manager import (
        MambaManager,
        SingleTypeKVCacheManager,
    )

    # The fork fix flips the upstream default for MambaManager...
    assert MambaManager.zeroes_new_blocks is True
    # ...while the queue stays off by construction unless the worker asks
    # for zeroing (needs_kv_cache_zeroing below), and managers that already
    # recorded blocks are unaffected.
    assert SingleTypeKVCacheManager.zeroes_new_blocks is True


def _make_mamba_manager(pool, *, align: bool, needs_zeroing: bool):
    from tests.v1.core.utils import new_kv_cache_group
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    spec = MambaManager.layer_config(
        _mamba_spec(),
        enable_prefix_caching=align,
        num_speculative_blocks=1 if align else 0,
    )
    manager = MambaManager(
        new_kv_cache_group(["decoder.layers.0.linear_attn"], spec),
        block_pool=pool,
        enable_caching=align,
        kv_cache_group_id=0,
        scheduler_block_size=4,
        needs_kv_cache_zeroing=needs_zeroing,
    )
    return manager


def test_align_mode_allocation_records_new_state_blocks():
    from vllm.v1.core.block_pool import BlockPool

    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=4)
    manager = _make_mamba_manager(pool, align=True, needs_zeroing=True)
    assert manager.records_new_block_ids

    blocks = manager.allocate_new_blocks("r", num_tokens=4,
                                         num_tokens_main_model=4)
    recorded = manager.take_new_block_ids()
    handed_out = {b.block_id for b in blocks if not b.is_null}
    assert recorded and set(recorded) == handed_out
    # take drains: the next step sees only its own allocations.
    assert manager.take_new_block_ids() == []
    pool2_blocks = manager.allocate_new_blocks("r", num_tokens=8,
                                               num_tokens_main_model=8)
    assert set(manager.take_new_block_ids()) == {
        b.block_id for b in pool2_blocks if not b.is_null
    }


def test_no_prefix_caching_allocation_records_new_state_blocks():
    from vllm.v1.core.block_pool import BlockPool

    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=4)
    manager = _make_mamba_manager(pool, align=False, needs_zeroing=True)
    blocks = manager.allocate_new_blocks("r", num_tokens=6,
                                         num_tokens_main_model=6)
    recorded = set(manager.take_new_block_ids())
    assert recorded == {b.block_id for b in blocks if not b.is_null}
    assert recorded, "sanity: the request actually got fresh blocks"


def test_recording_is_off_without_worker_zeroing_demand():
    from vllm.v1.core.block_pool import BlockPool

    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=4)
    manager = _make_mamba_manager(pool, align=True, needs_zeroing=False)
    assert not manager.records_new_block_ids
    manager.allocate_new_blocks("r", num_tokens=4, num_tokens_main_model=4)
    assert manager.take_new_block_ids() == []
