# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the fork commit 4344e52aa51 ("RecoverSSM for the GDN
layers (VLLM_GDN_RECOVER)").

RecoverSSM keeps one GDN (Gated DeltaNet) state per request instead of one
per draft position: the fused verify records per token the delta (c), the
normalised key (k) and the decay (e), and the commit replays the accepted
tokens into the request's state (``_gdn_recover_commit_kernel`` via
``GDNRecoverCommitContext.commit``), writing the block-boundary state in
align mode. The commit is a Triton kernel, so the numerics test runs on any
CUDA device; the record *verify* (the JIT CUDA extension) is not needed here.

CPU part: the ``VLLM_GDN_RECOVER`` gate (arch, spec tokens, head dims, PP,
mamba cache mode, decode kernel, sm_80, extension presence).
GPU part (skipped without CUDA): small-shape replay against a naive
reference, including zero/null rows and the align-mode boundary checkpoint.
"""

import importlib.util
import os
import types

import pytest
import torch

import vllm.models.qwen4_exp.ampere.ops.gdn.recover as gr
from vllm import envs
from vllm.model_executor.kernels.ampere import _platform
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

_HEAD_DIM = gr.HEAD_DIM  # 128
_WS_T = gr.WS_T


# ---------------------------------------------------------------------------
# gate (CPU)
# ---------------------------------------------------------------------------


def _cfg(
    *,
    num_spec=7,
    pp=1,
    tp=2,
    k_dim=_HEAD_DIM,
    v_dim=_HEAD_DIM,
    hk=16,
    hv=32,
    arch="Qwen4ExpForConditionalGeneration",
    align=True,
):
    return types.SimpleNamespace(
        num_speculative_tokens=num_spec,
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(architectures=[arch]),
            hf_text_config=types.SimpleNamespace(
                linear_key_head_dim=k_dim,
                linear_value_head_dim=v_dim,
                linear_num_key_heads=hk,
                linear_num_value_heads=hv,
            ),
        ),
        parallel_config=types.SimpleNamespace(
            pipeline_parallel_size=pp, tensor_parallel_size=tp
        ),
        scheduler_config=types.SimpleNamespace(max_num_seqs=8),
        cache_config=types.SimpleNamespace(
            enable_prefix_caching=align, use_replayssm=False
        ),
    )


@pytest.fixture()
def open_gate(monkeypatch):
    """Everything the gate needs, with the CUDA extension stubbed in."""
    monkeypatch.setattr(envs, "VLLM_GDN_RECOVER", True)
    monkeypatch.setattr(envs, "VLLM_GDN_DECODE_KERNEL", "cuda")
    monkeypatch.setattr(_platform, "_SM80_CACHE", True)
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: object()
    )
    yield monkeypatch


def test_flag_registered_and_off_by_default():
    assert "VLLM_GDN_RECOVER" in envs.environment_variables


def test_gate_opens_for_a_supported_config(open_gate):
    assert gr.gdn_recover_enabled(_cfg()) is True
    # align=False is "none" mode: also open.
    assert gr.gdn_recover_enabled(_cfg(align=False)) is True


def test_gate_closed_without_the_env_flag(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_GDN_RECOVER", False)
    monkeypatch.setattr(envs, "VLLM_GDN_DECODE_KERNEL", "cuda")
    monkeypatch.setattr(_platform, "_SM80_CACHE", True)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert gr.gdn_recover_enabled(_cfg()) is False


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("num_spec", 0, "speculative tokens"),
        ("num_spec", gr.WS_T, "speculative tokens"),
        ("pp", 2, "pipeline parallel"),
        ("k_dim", 64, "heads of"),
        ("arch", "LlamaForCausalLM", None),
    ],
    ids=["no-spec", "spec-eq-wst", "pp2", "kdim64", "foreign-arch"],
)
def test_gate_closed_reasons(open_gate, field, value, reason):
    kwargs = {field: value}
    cfg = _cfg(**kwargs)
    assert gr.gdn_recover_enabled(cfg) is False
    if reason:
        closed = gr._closed_reason(cfg)
        assert closed is not None
        assert reason in closed


def test_gate_closed_when_gdn_decode_kernel_is_not_cuda(open_gate):
    # The record verify *is* the CUDA kernel; the gate refuses Triton.
    open_gate.setattr(envs, "VLLM_GDN_DECODE_KERNEL", "triton")
    assert gr.gdn_recover_enabled(_cfg()) is False
    assert "VLLM_GDN_DECODE_KERNEL" in gr._closed_reason(_cfg())
    open_gate.setattr(envs, "VLLM_GDN_DECODE_KERNEL", "CUDA")
    # case-insensitive, like every other env gate
    assert gr.gdn_recover_enabled(_cfg()) is True


def test_gate_closed_without_sm80(open_gate, monkeypatch):
    monkeypatch.setattr(_platform, "_SM80_CACHE", False)
    cfg = _cfg()
    assert gr.gdn_recover_enabled(cfg) is False
    assert "sm_80" in gr._closed_reason(cfg)


def test_gate_closed_without_the_extension(open_gate, monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert gr.gdn_recover_enabled(_cfg()) is False


def test_records_rows_follows_max_num_seqs():
    assert gr.records_rows(_cfg()) == 8


def test_recover_backend_routes_to_the_recover_builder():
    from vllm.v1.attention.backends.gdn_attn import (
        GDNAttentionBackend,
        GDNAttentionMetadataBuilder,
    )

    assert issubclass(gr.QwenGDNRecoverAttentionBackend, GDNAttentionBackend)
    builder_cls = gr.QwenGDNRecoverAttentionBackend.get_builder_cls()
    assert issubclass(builder_cls, GDNAttentionMetadataBuilder)
    assert builder_cls is gr.QwenGDNRecoverMetadataBuilder


def test_recover_zeroes_speculative_blocks_model_wide(open_gate):
    """RecoverSSM reserves no per-draft-token state slots, and the count is
    zeroed at the single model-wide source every Mamba backend and
    ``get_kv_cache_config`` read -- so all Mamba groups agree on one
    speculative count. rc1's spec-decode GPU context
    (``get_mamba_group_params``) asserts a shared count, so a per-layer
    override would diverge the GDN groups from the drafter's conv groups and
    fail at boot. Pin: gate open -> 0; gate closed -> the verification count."""
    from vllm.model_executor.layers.mamba.abstract import (
        get_mamba_num_speculative_blocks,
    )

    cfg = _cfg()  # dflash K=7, a supported config -> the gate opens
    assert gr.gdn_recover_enabled(cfg) is True
    assert get_mamba_num_speculative_blocks(cfg) == 0

    # Gate closed (env off): falls through to the per-request verification count.
    open_gate.setattr(envs, "VLLM_GDN_RECOVER", False)
    cfg.num_spec_tokens_for_verification = 7
    assert get_mamba_num_speculative_blocks(cfg) == 7


# ---------------------------------------------------------------------------
# commit numerics (GPU, tiny shapes)
# ---------------------------------------------------------------------------


def _reference_state(h0, c, k, e, n):
    """Naive fp32 replay: h <- h * e_t + outer(c_t, k_t) for t < n.

    The kernel's per-head key slot is i_kh = i_h // (HV // HK); replicate
    each key for the value heads that share it.
    """
    hv = h0.shape[0]
    rep = hv // k.shape[1]
    h = h0.float().clone()
    for t in range(n):
        h = h * e[t][:, None, None] + c[t][:, :, None] * k[t].repeat_interleave(
            rep, dim=0
        )[:, None, :]
    return h


_HAS_GPU = torch.cuda.is_available()


@pytest.fixture()
def recover_ctx(monkeypatch):
    """A one-layer GDNRecoverCommitContext on CUDA with tiny states."""
    if not _HAS_GPU:
        pytest.skip("requires CUDA")
    device = torch.device("cuda")
    monkeypatch.setattr(gr.RecordPool, "_pools", {})
    import vllm.model_executor.layers.mamba.mamba_utils as mu

    monkeypatch.setattr(mu, "is_conv_state_dim_first", lambda: True)

    hv, hk, dim, window = 2, 1, 6, 6
    torch.manual_seed(1234)
    conv = torch.randn(8, dim, window, dtype=torch.float32, device=device)
    state = torch.randn(8, hv, _HEAD_DIM, _HEAD_DIM, dtype=torch.float32,
                        device=device)
    pool = gr.RecordPool.get(device, num_layers=1, rows=4, hv=hv, hk=hk)
    gen = torch.Generator(device="cuda").manual_seed(4321)
    # Records: deltas / keys ~ 0.1 scale, decays in [0.5, 1).
    pool[0].normal_(0, 0.1, generator=gen)
    pool[1].normal_(0, 0.1, generator=gen)
    pool[2].uniform_(0.5, 1.0, generator=gen)
    layer = types.SimpleNamespace(
        kv_cache=[conv, state],
        _gdn_recover_pool=pool,
        _gdn_recover_index=0,
    )
    ctx = gr.GDNRecoverCommitContext.create(
        [layer], spec_query_len=3, max_num_reqs=4
    )
    return ctx, conv, state, pool


def _i32(vals):
    return torch.tensor(vals, dtype=torch.int32, device="cuda")


@pytest.mark.skipif(not _HAS_GPU, reason="requires CUDA")
def test_commit_none_mode_replays_accepted_tokens_only(recover_ctx):
    ctx, _conv, state, pool = recover_ctx
    rows = 3
    c, k, e = (t[0] for t in pool)  # [rows, WS_T, ...]
    src = _i32([3, 5, 4])
    accepted = _i32([2, 3, 0])
    qsl = _i32([0, 3, 6, 9])
    before = state.clone()

    ctx.commit(accepted, src, qsl)
    torch.cuda.synchronize()

    for r in range(rows):
        n = int(accepted[r])
        block = int(src[r])
        if n == 0:
            # Zero-length commits leave the state untouched.
            assert torch.equal(state[block], before[block])
            continue
        want = _reference_state(
            before[block], c[r], k[r], e[r], n
        )
        # Tokens beyond n (WS_T - n more records exist) must NOT be replayed:
        # the reference over the full WS_T would differ.
        torch.testing.assert_close(state[block], want, rtol=1e-4, atol=1e-5)
        too_far = _reference_state(before[block], c[r], k[r], e[r], _WS_T)
        assert not torch.allclose(state[block], too_far, rtol=1e-3, atol=1e-4)


@pytest.mark.skipif(not _HAS_GPU, reason="requires CUDA")
def test_commit_none_mode_skips_null_state_slots(recover_ctx):
    ctx, _conv, state, pool = recover_ctx
    c, k, e = (t[0] for t in pool)
    src = _i32([NULL_BLOCK_ID])
    accepted = _i32([2])
    qsl = _i32([0, 3])
    before = state.clone()

    ctx.commit(accepted, src, qsl)
    torch.cuda.synchronize()
    # A row whose state slot is the null block commits nothing anywhere.
    assert torch.equal(state, before)


@pytest.mark.skipif(not _HAS_GPU, reason="requires CUDA")
def test_commit_align_mode_writes_boundary_and_final_blocks(recover_ctx):
    ctx, _conv, state, pool = recover_ctx
    c, k, e = (t[0] for t in pool)
    block_size = 4
    # Row 0: 2 computed + 3 accepted crosses the block boundary at token 4
    # (running column -> block 1, next column -> block 2).
    # Row 1: 0 computed + 3 accepted stays inside block 3 (final == src).
    block_table = _i32([1, 2, 0, 0, 3, 4, 0, 0]).reshape(2, 4)
    src = block_table[:, 0].contiguous()
    accepted = _i32([3, 3])
    computed = _i32([2, 0])
    qsl = _i32([0, 3, 6])
    before = state.clone()

    ctx.commit(accepted, src, qsl, block_table=block_table,
               num_computed_tokens=computed, mamba_block_size=block_size)
    torch.cuda.synchronize()

    # Row 0 final: block of the last scheduled token (col 1 -> block 2).
    torch.testing.assert_close(
        state[2], _reference_state(before[1], c[0], k[0], e[0], 3),
        rtol=1e-4, atol=1e-5,
    )
    # Row 0 boundary: state after exactly 2 tokens (boundary_recovery_len =
    # next_boundary - num_computed = 4 - 2), checkpointed into col 0 -> block 1.
    torch.testing.assert_close(
        state[1], _reference_state(before[1], c[0], k[0], e[0], 2),
        rtol=1e-4, atol=1e-5,
    )
    # Row 1: no boundary crossed; the running block is rewritten in place.
    torch.testing.assert_close(
        state[3], _reference_state(before[3], c[1], k[1], e[1], 3),
        rtol=1e-4, atol=1e-5,
    )
    # Blocks no row commits to must be untouched.
    for untouched in (0, 4, 5, 6, 7):
        assert torch.equal(state[untouched], before[untouched])
