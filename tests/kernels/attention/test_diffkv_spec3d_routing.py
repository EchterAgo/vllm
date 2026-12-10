# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing-decision tests for the diffkv unified attention launcher.

Covers fork commit 699b357a8e8 ("attention: route small-q spec-decode verify
onto 3D split-KV"). The Triton kernels are replaced with recorders, so the
launch-time predicates (which grid/IS_3D, BLOCK_M, tile and warps a batch
shape gets) run end-to-end on CPU without executing any kernel.
"""

import importlib

import pytest
import torch

from vllm.v1.attention.ops import triton_unified_attention_diffkv as diffkv


class _RecordingKernel:
    def __init__(self, name, calls):
        self.name = name
        self.calls = calls

    def __getitem__(self, grid):
        def _launch(**kwargs):
            self.calls.append((self.name, grid, kwargs))

        return _launch


@pytest.fixture
def launches(monkeypatch):
    """Patch both kernels; return the captured launch list."""
    calls: list[tuple[str, tuple, dict]] = []
    monkeypatch.setattr(
        diffkv, "kernel_unified_attention_diffkv", _RecordingKernel("main", calls)
    )
    monkeypatch.setattr(
        diffkv,
        "kernel_reduce_segments_diffkv",
        _RecordingKernel("reduce", calls),
    )
    return calls


def _main_launch(calls):
    mains = [c for c in calls if c[0] == "main"]
    assert len(mains) == 1
    return mains[0]


def _run(
    launches,
    *,
    num_seqs: int,
    q_len: int,
    num_q_heads: int = 16,
    num_kv_heads: int = 2,
    head: int = 8,
    block_size: int = 16,
    window_size: tuple[int, int] = (-1, -1),
    with_3d_buffers: bool = True,
    seq_threshold_3D: int | None = 128,
    num_segments: int = 8,
    segm_rows: int | None = None,
    k_dtype: torch.dtype = torch.float16,
):
    """Invoke the launcher with a uniform (spec-verify / decode / prefill)
    batch and return (main_grid, main_kwargs, reduce_launched)."""
    num_tokens = num_seqs * q_len
    q = torch.zeros(num_tokens, num_q_heads, head, dtype=torch.float16)
    out = torch.zeros(num_tokens, num_q_heads, head, dtype=torch.float16)
    max_blocks = 8
    block_table = torch.arange(
        num_seqs * max_blocks, dtype=torch.int32
    ).reshape(num_seqs, max_blocks)
    num_blocks = num_seqs * max_blocks + 1
    k = torch.zeros(num_blocks, block_size, num_kv_heads, head, dtype=k_dtype)
    v = torch.zeros(num_blocks, block_size, num_kv_heads, head, dtype=k_dtype)
    cu_seqlens_q = torch.arange(
        0, num_tokens + 1, q_len, dtype=torch.int32
    )
    seqused_k = torch.full((num_seqs,), 100, dtype=torch.int32)

    kwargs: dict = {}
    if with_3d_buffers:
        rows = segm_rows if segm_rows is not None else max(num_tokens, 64)
        kwargs = dict(
            seq_threshold_3D=seq_threshold_3D,
            num_par_softmax_segments=num_segments,
            softmax_segm_output=torch.zeros(
                rows, num_q_heads, num_segments, head, dtype=torch.float32
            ),
            softmax_segm_max=torch.zeros(
                rows, num_q_heads, num_segments, dtype=torch.float32
            ),
            softmax_segm_expsum=torch.zeros(
                rows, num_q_heads, num_segments, dtype=torch.float32
            ),
        )

    diffkv.unified_attention_diffkv(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        seqused_k,
        0.125,
        True,
        window_size,
        block_table,
        0.0,
        max_seqlen_q=q_len,
        **kwargs,
    )
    (name, grid, main_kwargs) = _main_launch(launches)
    del name
    reduce_launched = any(c[0] == "reduce" for c in launches)
    return grid, main_kwargs, reduce_launched


# ---------------------------------------------------------------------------
# Env-gated tuning constants (defaults documented by commit 699b357a8e8).
# ---------------------------------------------------------------------------


def test_env_gate_defaults():
    assert diffkv._SPEC_3D_MAX_Q == 16
    assert diffkv._SPEC_3D_BLOCK_M == 128
    assert diffkv._SPEC_3D_NUM_WARPS == 8
    assert diffkv._SPEC_3D_TILE == 16
    assert diffkv._PREFILL_MIN_Q == 64
    assert diffkv._PREFILL_BLOCK_M == 128
    assert diffkv._PREFILL_TILE == 32
    assert diffkv._PREFILL_TILE_FP8_GLOBAL == 64


def test_env_gates_are_read_at_import_time(monkeypatch):
    monkeypatch.setenv("VLLM_DIFFKV_SPEC_3D_MAX_Q", "4")
    monkeypatch.setenv("VLLM_DIFFKV_PREFILL_BLOCK_M", "16")
    monkeypatch.setenv("VLLM_DIFFKV_SPEC_3D_TILE", "32")
    try:
        importlib.reload(diffkv)
        assert diffkv._SPEC_3D_MAX_Q == 4
        assert diffkv._PREFILL_BLOCK_M == 16
        assert diffkv._SPEC_3D_TILE == 32
    finally:
        monkeypatch.undo()
        importlib.reload(diffkv)
    assert diffkv._SPEC_3D_MAX_Q == 16


# ---------------------------------------------------------------------------
# 3D split-KV routing truth table (GQA 8:1 -> base BLOCK_M 16).
# ---------------------------------------------------------------------------

# (case id, q_len, extra run kwargs, expected IS_3D, expected BLOCK_M,
#  expected TILE_SIZE, expected num_warps or None)
ROUTING_CASES = [
    # Plain single-token decode: classic split-KV 3D, stock BLOCK_M.
    ("decode_q1_buffers", 1, {}, True, 16, 16, None),
    ("decode_q1_no_buffers", 1, {"with_3d_buffers": False}, False, 16, 32, None),
    # Small-q spec-decode verify (2 <= q_len <= 16, full attention): the
    # whole request's q rows fold into one BLOCK_M (q_len * GQA, capped 128)
    # with the tuned spec tile 16.
    ("spec_q2_bm_stays", 2, {}, True, 16, 16, None),
    ("spec_q5_bm64", 5, {}, True, 64, 16, 4),
    ("spec_q8_bm64", 8, {}, True, 64, 16, 4),
    ("spec_q16_bm128", 16, {}, True, 128, 16, 8),
    # Above the small-q cap: back to the 2D prefill-class kernel.
    ("verify_q17_over_cap", 17, {}, False, 16, 32, None),
    ("prefill_q64", 64, {}, False, 128, 32, 8),
    # Sliding-window layers stay 2D even for small q (window-bounded loop).
    ("spec_q8_swa", 8, {"window_size": (4, 0)}, False, 16, 32, None),
    # Too many sequences for split-KV to help.
    ("spec_q3_over_seq_threshold", 3, {"seq_threshold_3D": 2}, False, 16, 32, None),
    # Segm buffers too small to cover the batch's query rows.
    ("spec_q5_segm_rows_short", 5, {"segm_rows": 2}, False, 16, 32, None),
    # Missing individual 3D buffers disables 3D.
    ("spec_q5_no_threshold", 5, {"seq_threshold_3D": None}, False, 16, 32, None),
]


@pytest.mark.parametrize(
    "case_id,q_len,extra,exp_3d,exp_block_m,exp_tile,exp_warps",
    ROUTING_CASES,
    ids=[c[0] for c in ROUTING_CASES],
)
def test_split_kv_routing_truth_table(
    launches, case_id, q_len, extra, exp_3d, exp_block_m, exp_tile, exp_warps
):
    grid, kwargs, reduce_launched = _run(
        launches, num_seqs=4, q_len=q_len, **extra
    )
    assert kwargs["IS_3D"] is exp_3d, case_id
    assert kwargs["BLOCK_M"] == exp_block_m, case_id
    assert kwargs["TILE_SIZE"] == exp_tile, case_id
    assert kwargs.get("num_warps") == exp_warps, case_id
    assert len(grid) == (3 if exp_3d else 2), case_id
    # The segment-reduction kernel only runs for the 3D path.
    assert reduce_launched is exp_3d, case_id


def test_small_q_routing_respects_env_cap(launches, monkeypatch):
    # The cap, not a hardcoded constant, decides: with _SPEC_3D_MAX_Q=4 a
    # q_len=5 verify batch falls back to 2D while q_len=4 still routes 3D.
    monkeypatch.setattr(diffkv, "_SPEC_3D_MAX_Q", 4, raising=True)
    grid, kwargs, _ = _run(launches, num_seqs=2, q_len=5)
    del grid
    assert kwargs["IS_3D"] is False
    launches.clear()
    grid, kwargs, _ = _run(launches, num_seqs=2, q_len=4)
    del grid
    assert kwargs["IS_3D"] is True


def test_batch_invariant_mode_forces_2d(launches, monkeypatch):
    monkeypatch.setattr(diffkv, "is_batch_invariant", True, raising=True)
    grid, kwargs, _ = _run(launches, num_seqs=2, q_len=5)
    del grid
    assert kwargs["IS_3D"] is False


def test_gqa32_spec_verify_block_m(launches):
    # GQA 32:1 -> base BLOCK_M 32; a 5-token verify wants 5*32=160 rows,
    # capped to _SPEC_3D_BLOCK_M=128 (divisible by 32 -> adopted, warps 8).
    grid, kwargs, _ = _run(
        launches, num_seqs=2, q_len=5, num_q_heads=64, num_kv_heads=2
    )
    assert kwargs["IS_3D"] is True
    assert kwargs["BLOCK_M"] == 128
    assert kwargs["BLOCK_Q"] == 4
    assert kwargs["num_warps"] == 8
    assert kwargs["TILE_SIZE"] == 16
    # 3D grid: (q_blocks + num_seqs, kv_heads, segments)
    assert grid == (2 * 5 // 4 + 2, 2, 8)


def test_prefill_fp8_kv_widens_tile(launches):
    # Prefill-shaped 2D launches take the tuned BLOCK_M; fp8 KV doubles the
    # tile (halved smem per K/V tile), fp16 KV stays on tile 32.
    _, kwargs, _ = _run(launches, num_seqs=2, q_len=128, k_dtype=torch.float8_e4m3fn)
    assert kwargs["IS_3D"] is False
    assert kwargs["BLOCK_M"] == 128
    assert kwargs["TILE_SIZE"] == 64
    assert kwargs["num_stages"] == diffkv._PREFILL_NUM_STAGES
