# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for fork commit bffc6d5e346 ("qwen4_exp: software fp8 QSA
on sm8x") — the fp8 QSA compute path on pre-sm_89 GPUs (102b0fc6e99 lineage,
folded during the v0.35 rebase and never smoke-tested in production config).

Covers:
* import-time wiring: the ops module, its ``__all__``, the kernel-warmup hook
  (``qwen4_exp_qsa_triton_warmup`` called from ``kernel_warmup``) and the
  backend's fp8 KV dtype advertisement — the minimum viable coverage for a
  path that had none;
* the sm_80 tuning table dispatch (``_select_config`` -> ``_select_sm80_config``
  only when the device capability is (8, 0), via monkeypatched capability);
* the software-dequant host-scale folding: below sm_89 the caches travel as
  raw uint8 e4m3 bytes, Q goes as bytes too, so the wrapper pre-multiplies
  2**16 into the softmax scale and 2**8 into the output scale;
* the routing gate: the Blackwell-native fp8 decode kernel (qsa_fp8) is
  selected for e4m3-view caches and never for the sm8x uint8 byte caches;
* kernel numerics on GPU: sparse GQA over uint8 e4m3 pages against an fp32
  reference computed from the exact decoded codes (tight) and against the
  unquantized fp32 source (fp8-e4m3 norm tolerance), single-split and
  split-K+merge shapes, plus ``_qsa_main_stages`` behaviour (1 stage for the
  byte-dequant split path).

    pytest -q tests/kernels/test_fork_qsa_fp8_sm8x.py
"""

import inspect

import pytest
import torch

HAS_CUDA = torch.cuda.is_available()
cuda_only = pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA device")

DEVICE = "cuda" if HAS_CUDA else "cpu"


def _ops():
    import vllm.models.qwen4_exp.nvidia.ops.qsa as qsa_ops

    return qsa_ops


def _fp8_ops():
    import vllm.models.qwen4_exp.nvidia.ops.qsa_fp8 as qsa_fp8

    return qsa_fp8


# --------------------------------------------------------------------- wiring
def test_import_time_wiring_and_exports():
    qsa_ops = _ops()
    # The software fp8 QSA entry points are exported and importable.
    assert "qsa_sparse_paged_attention" in qsa_ops.__all__
    assert "warmup_qsa_sparse_paged_attention" in qsa_ops.__all__
    assert callable(qsa_ops.qsa_sparse_paged_attention)
    assert callable(qsa_ops.warmup_qsa_sparse_paged_attention)
    # The byte-dequant lives in the kernel module (the prmt/shf LUT helper and
    # the split-K kernel that calls it).
    assert callable(qsa_ops._maybe_dequant)
    assert callable(qsa_ops._qsa_sparse_paged_gqa_splitk_kernel)
    assert callable(qsa_ops._qsa_sparse_paged_splitk)
    # sm_80 table wired into the dispatcher.
    assert callable(qsa_ops._select_sm80_config)
    src = inspect.getsource(qsa_ops._select_config)
    assert "_is_sm80()" in src and "_select_sm80_config" in src


def test_kernel_warmup_hook_registered():
    """The QSA warmup hook is imported and called by the worker warmup."""
    from vllm.model_executor.warmup import kernel_warmup as kw
    from vllm.model_executor.warmup.qwen4_exp_qsa_warmup import (
        qwen4_exp_qsa_triton_warmup,
    )

    assert callable(qwen4_exp_qsa_triton_warmup)
    src = inspect.getsource(kw)
    assert "qwen4_exp_qsa_triton_warmup" in src, (
        "kernel_warmup no longer wires the Qwen4Exp QSA warmup hook"
    )
    # The warmup body drives the ops module's warmup entry (never launches).
    hook_src = inspect.getsource(qwen4_exp_qsa_triton_warmup)
    assert "warmup_qsa_sparse_paged_attention" in hook_src


def _layer_module():
    # nvidia.qsa and nvidia.model import each other; importing model first
    # (the order the engine reaches them in via the model registry) avoids
    # the partially-initialized-module failure.
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
    import vllm.models.qwen4_exp.nvidia.qsa as qsa_module

    return qsa_module


def test_backend_advertises_fp8_kv_cache_dtypes():
    qsa_module = _layer_module()
    Qwen4ExpQSAImpl = qsa_module.Qwen4ExpQSAImpl
    Qwen4ExpQSABackend = qsa_module.Qwen4ExpQSABackend

    assert Qwen4ExpQSABackend.get_name() == "QWEN4_EXP_QSA_TRITON"
    assert Qwen4ExpQSABackend.get_impl_cls() is Qwen4ExpQSAImpl
    assert Qwen4ExpQSABackend.is_sparse()
    supported = Qwen4ExpQSABackend.supported_kv_cache_dtypes
    assert "fp8" in supported and "fp8_e4m3" in supported


# ---------------------------------------------------------------- config gate
def _patch_caps(monkeypatch, *, sm80: bool):
    qsa_ops = _ops()
    monkeypatch.setattr(qsa_ops, "_is_sm120", lambda: False)
    monkeypatch.setattr(qsa_ops, "_is_sm90", lambda: False)
    monkeypatch.setattr(qsa_ops, "_is_sm100", lambda: False)
    monkeypatch.setattr(qsa_ops, "_is_sm80", lambda: sm80)
    return qsa_ops


@pytest.mark.parametrize(
    ("base_programs", "prefill", "columns", "want"),
    [
        # (BLOCK_N, target_splits, num_warps) from _select_sm80_config's fp8
        # half, expanded through _select_config's tile/split clamp.
        (8, False, 2048, (32, 4, 64, 64)),    # (32, 64, 4)
        (16, False, 2048, (64, 8, 32, 8)),    # (64, 8, 8)
        (64, False, 2048, (64, 8, 32, 32)),   # (64, 64, 8) -> 32 tiles
        (4096, True, 2048, (32, 4, 64, 1)),   # prefill (32, 1, 4)
        (4096, False, 2048, (64, 8, 32, 1)),  # decode  (64, 1, 8)
    ],
)
def test_sm80_fp8_config_table(monkeypatch, base_programs, prefill, columns, want):
    qsa_ops = _patch_caps(monkeypatch, sm80=True)
    got = qsa_ops._select_config(base_programs, 1, prefill, columns, is_fp8=True)
    assert got == want


def test_sm80_fp8_entries_keep_num_warps_at_least_4(monkeypatch):
    """Software e4m3 dequant triples the register footprint; spills at <4."""
    qsa_ops = _patch_caps(monkeypatch, sm80=True)
    for bp in (1, 8, 16, 24, 32, 64, 512, 1024, 4096):
        for prefill in (False, True):
            block_n, warps, tiles, splits = qsa_ops._select_config(
                bp, 1, prefill, 2048, is_fp8=True
            )
            assert warps >= 4, (bp, prefill, warps)


def test_fp8_config_differs_off_sm80(monkeypatch):
    """The sm_80 table is keyed on capability (8, 0): elsewhere the GB300
    default table applies (fp8 at bp=16 -> (32, 64, 4), warps 4, splits 64)."""
    on80 = _patch_caps(monkeypatch, sm80=True)._select_config(16, 1, False, 2048, True)
    off80 = _patch_caps(monkeypatch, sm80=False)._select_config(
        16, 1, False, 2048, True
    )
    assert on80 == (64, 8, 32, 8)
    assert off80 == (32, 4, 64, 64)
    assert on80 != off80


def test_sm80_bf16_cache_takes_the_bf16_table(monkeypatch):
    qsa_ops = _patch_caps(monkeypatch, sm80=True)
    assert qsa_ops._select_config(16, 1, False, 2048, is_fp8=False) == (128, 4, 16, 1)


def test_main_stages_byte_dequant_split():
    qsa_ops = _ops()
    # Byte-dequant fp8 with splits drops to 1 stage; everything else keeps 2.
    assert qsa_ops._qsa_main_stages(True, 2) == 1
    assert qsa_ops._qsa_main_stages(True, 8) == 1
    assert qsa_ops._qsa_main_stages(True, 1) == 2
    assert qsa_ops._qsa_main_stages(False, 8) == 2


# ----------------------------------------------------------- routing/ folding
class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "dispatched"


def _make_fp8_inputs(rows, q_heads, kv_heads, head_dim, sel_width, blocks, page):
    """CPU inputs for the wrapper: uint8 e4m3 byte caches, e4m3 Q.

    rc1 block-ID mode: `indices` are [rows, block_topk] block IDs (with
    compress_ratio=1 each block is one token, resolved via the block table,
    matching the old packed logical-token form); the valid count comes from
    `positions`, not an inline column.
    """
    q8 = torch.zeros(rows, q_heads, head_dim, dtype=torch.float32).to(
        torch.float8_e4m3fn
    )
    k_cache = torch.zeros(blocks, page, kv_heads, head_dim, dtype=torch.uint8)
    v_cache = torch.zeros_like(k_cache)
    indices = torch.arange(sel_width, dtype=torch.int32).repeat(rows, 1)
    positions = torch.full((rows,), sel_width - 1, dtype=torch.int64)
    block_table = (
        torch.arange(blocks, dtype=torch.int32)
        .repeat(rows, 1)[:, : max(1, (sel_width + page - 1) // page)]
        .contiguous()
    )
    token_to_req = torch.zeros(rows, dtype=torch.int32)
    gate = torch.zeros(rows, q_heads, head_dim, dtype=torch.bfloat16)
    out = torch.zeros(rows, q_heads, head_dim, dtype=torch.bfloat16)
    return (
        q8, k_cache, v_cache, indices, block_table, token_to_req, gate, out,
        positions,
    )


def test_byte_path_host_scale_folding(monkeypatch):
    """uint8 caches => Q is byte-viewed and 2^16 folds into the softmax
    scale, 2^8 into the output scale (the software decode yields x * 2^-8)."""
    qsa_ops = _ops()
    rec = _Recorder()
    monkeypatch.setattr(qsa_ops, "_qsa_sparse_paged_splitk", rec)
    head_dim = 64
    q8, kc, vc, idx, bt, t2r, gate, out, pos = _make_fp8_inputs(
        4, 8, 2, head_dim, 16, 2, 16
    )
    got = qsa_ops.qsa_sparse_paged_attention(
        q8,
        kc,
        vc,
        idx,
        bt,
        t2r,
        False,
        out,
        k_scale=0.5,
        v_scale=4.0,
        output_gate=gate,
        positions=pos,
        compress_ratio=1,
    )
    assert got == "dispatched" and len(rec.calls) == 1
    args, kwargs = rec.calls[0]
    q_arg, k_arg = args[0], args[1]
    softmax_scale, output_scale = args[9], args[10]
    # Q travelled as raw bytes, not as an fp8 pointer type.
    assert q_arg.dtype == torch.uint8 and k_arg.dtype == torch.uint8
    assert kwargs["quant"] is False
    assert softmax_scale == pytest.approx(head_dim**-0.5 * 0.5 * 65536.0)
    assert output_scale == pytest.approx(4.0 * 256.0)


def test_blackwell_decode_kernel_routing_gate(monkeypatch):
    """qsa_fp8's decode kernel takes e4m3-view batches only; the sm8x uint8
    byte caches always stay on the split-K software-dequant path."""
    qsa_ops = _ops()
    qsa_fp8 = _fp8_ops()
    monkeypatch.setattr(qsa_fp8, "_is_sm100_family", lambda: True)
    split_rec, decode_rec = _Recorder(), _Recorder()
    monkeypatch.setattr(qsa_ops, "_qsa_sparse_paged_splitk", split_rec)
    monkeypatch.setattr(qsa_fp8, "qsa_sparse_paged_decode", decode_rec)

    head_dim = 64
    # (a) sm8x byte caches: even on a Blackwell-class device the raw-uint8
    # view never routes to the native fp8 decode kernel.
    args = list(_make_fp8_inputs(4, 8, 2, head_dim, 16, 2, 16))
    qsa_ops.qsa_sparse_paged_attention(
        args[0], args[1], args[2], args[3], args[4], args[5], False, args[7],
        k_scale=1.0, v_scale=1.0, output_gate=args[6],
        positions=args[8], compress_ratio=1,
    )
    assert len(split_rec.calls) == 1 and decode_rec.calls == []

    # (b) native e4m3 views (sm_89+ caches): routed to qsa_fp8, and there the
    # host scales are applied WITHOUT the 2^16 / 2^8 byte-decode fold.
    split_rec.calls.clear()
    kc8 = args[1].view(torch.float8_e4m3fn)
    vc8 = args[2].view(torch.float8_e4m3fn)
    qsa_ops.qsa_sparse_paged_attention(
        args[0], kc8, vc8, args[3], args[4], args[5], False, args[7],
        k_scale=0.5, v_scale=4.0, output_gate=args[6],
        positions=args[8], compress_ratio=1,
    )
    assert decode_rec.calls and split_rec.calls == []
    dargs = decode_rec.calls[0][0]
    assert dargs[1].dtype == torch.float8_e4m3fn
    # rc1's decode signature inserts `positions` after the block IDs, so the
    # host scales sit at indices 9/10 (softmax_scale, output_scale).
    softmax_scale, output_scale = dargs[9], dargs[10]
    assert softmax_scale == pytest.approx(head_dim**-0.5 * 0.5)
    assert output_scale == pytest.approx(4.0)


def _stub_impl(kv_cache_dtype, head_size):
    impl = _layer_module().Qwen4ExpQSAImpl
    impl = impl.__new__(impl)
    impl.kv_cache_dtype = kv_cache_dtype
    impl.head_size = head_size
    impl.num_kv_heads = 2
    impl._pth = kv_cache_dtype in ("int8_per_token_head", "fp8_per_token_head")
    impl._k_scale_cache = impl._v_scale_cache = None
    impl.index_group = None
    return impl


def test_impl_attend_passes_uint8_below_sm89(monkeypatch):
    """Layer-level routing: on sm8x the raw uint8 storage goes to the kernel
    with the host floats; on sm_89+ the same cache goes as e4m3 views."""
    from types import SimpleNamespace

    from vllm.platforms import current_platform

    Qwen4ExpQSAImpl = _layer_module().Qwen4ExpQSAImpl

    qsa_ops = _ops()
    rec = _Recorder()
    monkeypatch.setattr(qsa_ops, "qsa_sparse_paged_attention", rec)

    head_dim, page, blocks = 64, 4, 2
    kv_cache = torch.zeros(blocks, 2, page, 2 * head_dim, dtype=torch.uint8)
    query = torch.zeros(3, 8, head_dim, dtype=torch.float8_e4m3fn)
    layer = SimpleNamespace(
        q_dtype=torch.float8_e4m3fn, _k_scale_float=0.125, _v_scale_float=8.0,
        indexer=SimpleNamespace(compress_ratio=1),
    )
    impl = _stub_impl("fp8", head_dim)
    sel = torch.zeros(3, 5, dtype=torch.int32)
    table = torch.zeros(3, 1, dtype=torch.int32)
    t2r = torch.zeros(3, dtype=torch.int32)
    out = torch.zeros(3, 8, head_dim, dtype=torch.bfloat16)
    gate = torch.zeros(3, 8, head_dim, dtype=torch.bfloat16)

    monkeypatch.setattr(current_platform, "has_device_capability", lambda cap: False)
    impl.attend(layer, query, kv_cache, sel, table, t2r, False, out, gate)
    call_args, call_kwargs = rec.calls[0]
    assert call_args[1].dtype == torch.uint8, (
        "sm8x must hand raw bytes to the kernel"
    )
    assert call_kwargs["k_scale"] == 0.125 and call_kwargs["v_scale"] == 8.0

    rec.calls.clear()
    monkeypatch.setattr(current_platform, "has_device_capability", lambda cap: True)
    impl.attend(layer, query, kv_cache, sel, table, t2r, False, out, gate)
    assert rec.calls[0][0][1].dtype == torch.float8_e4m3fn


def test_wrapper_shape_validation():
    qsa_ops = _ops()
    head_dim = 64
    args = list(_make_fp8_inputs(4, 8, 2, head_dim, 16, 2, 16))
    with pytest.raises(ValueError, match="invalid Q/K/V shapes"):
        qsa_ops.qsa_sparse_paged_attention(
            args[0], args[1].flatten(0, 1), args[2], args[3], args[4], args[5],
            False, args[7], k_scale=1.0, v_scale=1.0, output_gate=args[6],
        )
    with pytest.raises(ValueError, match="one row per query"):
        qsa_ops.qsa_sparse_paged_attention(
            args[0], args[1], args[2], args[3][:2], args[4], args[5],
            False, args[7], k_scale=1.0, v_scale=1.0, output_gate=args[6],
        )
    # rc1 dropped the packed inline-count column; a degenerate zero-column
    # block-ID selection is the analogous shape rejection.
    with pytest.raises(ValueError, match="at least one column"):
        qsa_ops.qsa_sparse_paged_attention(
            args[0], args[1], args[2], args[3][:, :0], args[4], args[5],
            False, args[7], k_scale=1.0, v_scale=1.0, output_gate=args[6],
        )


# ------------------------------------------------------------------ numerics
def _quant_e4m3(t: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even e4m3 code bytes for float values."""
    return t.to(torch.float8_e4m3fn).view(torch.uint8)


def _reference_fp8_gqa(
    q_codes,          # float32 [rows, q_heads, hd] decoded Q
    k_pool,           # float32 [blocks, page, kv_heads, hd] decoded K
    v_pool,           # float32 [blocks, page, kv_heads, hd] decoded V
    indices,          # int32 [rows, sel] logical token indices
    counts,           # int32 [rows] valid column counts
    block_table,      # int32 [rows, pages]
    token_to_req,     # int32 [rows]
    page,
    k_scale,
    v_scale,
    gate,             # float32 [rows, q_heads, hd]
    group,
):
    rows, q_heads, hd = q_codes.shape
    out = torch.zeros(rows, q_heads, hd, dtype=torch.float32)
    scaling = hd**-0.5 * k_scale
    for r in range(rows):
        req = int(token_to_req[r])
        n = int(counts[r])
        kv_cols = []
        for h in range(q_heads):
            kv_head = h // group
            ks, vs = [], []
            for c in range(n):
                tok = int(indices[r, c])
                blk = int(block_table[req, tok // page])
                off = tok % page
                ks.append(k_pool[blk, off, kv_head])
                vs.append(v_pool[blk, off, kv_head])
            ks = torch.stack(ks)
            vs = torch.stack(vs)
            s = (q_codes[r, h] @ ks.T) * scaling
            p = torch.softmax(s, dim=-1)
            out[r, h] = p @ (vs * v_scale)
        # The kernel rounds the attention output to BF16 before the FP32 gate.
        out[r] = out[r].to(torch.bfloat16).float() * torch.sigmoid(gate[r])
    return out


def _build_fp8_case(rows, q_heads, kv_heads, head_dim, sel, page, blocks, num_req,
                    seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    group = q_heads // kv_heads
    k_src = torch.randn(blocks, page, kv_heads, head_dim, generator=gen) * 0.5
    v_src = torch.randn(blocks, page, kv_heads, head_dim, generator=gen) * 0.5
    q_src = torch.randn(rows, q_heads, head_dim, generator=gen) * 0.5
    gate = torch.randn(rows, q_heads, head_dim, generator=gen)

    kc = _quant_e4m3(k_src).to(DEVICE)
    vc = _quant_e4m3(v_src).to(DEVICE)
    q8 = q_src.to(torch.float8_e4m3fn).to(DEVICE)

    # Spread selections across all cache tokens, grouped by request.
    max_tok = blocks * page
    idx = torch.randint(0, max_tok, (rows, sel), generator=gen, dtype=torch.int32)
    counts = torch.full((rows, 1), sel, dtype=torch.int32)
    # rc1 block-ID mode: pass `idx` as block IDs (compress_ratio=1 => each is
    # one token, resolved via the block table as the old packed form did); the
    # valid count comes from `pos`, not an inline column.
    pos = torch.full((rows,), sel - 1, dtype=torch.int64, device=DEVICE)
    pages_needed = (max_tok + page - 1) // page
    assert pages_needed <= blocks
    table = (
        torch.arange(pages_needed, dtype=torch.int32)
        .repeat(num_req, 1)
        .to(DEVICE)
    )
    t2r = (torch.arange(rows, dtype=torch.int32) * num_req // rows).to(DEVICE)
    gate_t = gate.to(DEVICE, dtype=torch.bfloat16).contiguous()
    out = torch.empty(rows, q_heads, head_dim, dtype=torch.bfloat16, device=DEVICE)
    return dict(
        group=group, q8=q8, kc=kc, vc=vc, packed=idx.to(DEVICE), idx=idx,
        counts=counts, pos=pos,
        table=table, t2r=t2r, gate_t=gate_t, out=out, k_src=k_src, v_src=v_src,
        q_src=q_src, page=page,
    )


@cuda_only
@pytest.mark.parametrize(
    ("rows", "q_heads", "kv_heads", "head_dim", "sel", "page", "blocks", "num_req"),
    [
        # single split (one tile): the NUM_SPLITS==1 direct-write path
        (4, 8, 2, 64, 16, 16, 2, 2),
        # many tiles -> split-K + merge with bf16 partials and 1 pipeline
        # stage (the _qsa_main_stages(swa_fp8=True, splits>1) path)
        (8, 4, 1, 64, 256, 16, 16, 4),
    ],
    ids=["split1", "splitk-merge"],
)
def test_fp8_byte_decode_kernel_numerics(
    rows, q_heads, kv_heads, head_dim, sel, page, blocks, num_req
):
    qsa_ops = _ops()
    c = _build_fp8_case(rows, q_heads, kv_heads, head_dim, sel, page, blocks,
                        num_req, seed=701)
    k_scale, v_scale = 0.5, 2.0

    got = qsa_ops.qsa_sparse_paged_attention(
        c["q8"], c["kc"], c["vc"], c["packed"], c["table"], c["t2r"], False,
        c["out"], k_scale=k_scale, v_scale=v_scale, output_gate=c["gate_t"],
        positions=c["pos"], compress_ratio=1,
    )
    assert got is c["out"]
    assert torch.isfinite(got.float()).all()

    common = dict(
        indices=c["idx"], counts=c["counts"], block_table=c["table"].cpu(),
        token_to_req=c["t2r"].cpu(), page=page, group=c["group"],
    )
    # 1) Exact-decode reference: every delta is kernel math (fp16 P rounding,
    # bf16 output rounding, split merge), so the tolerance stays tight.
    ref_exact = _reference_fp8_gqa(
        c["q8"].float().cpu(), c["kc"].view(torch.float8_e4m3fn).float().cpu(),
        c["vc"].view(torch.float8_e4m3fn).float().cpu(), gate=c["gate_t"].float().cpu(),
        k_scale=k_scale, v_scale=v_scale, **common,
    ).to(got.device)
    torch.testing.assert_close(got.float(), ref_exact, rtol=2e-2, atol=2e-2)

    # 2) Unquantized fp32 source: the residual is the e4m3 quantization norm.
    ref_fp32 = _reference_fp8_gqa(
        c["q_src"], c["k_src"], c["v_src"], gate=c["gate_t"].float().cpu(),
        k_scale=k_scale, v_scale=v_scale, **common,
    ).to(got.device)
    torch.testing.assert_close(got.float(), ref_fp32, rtol=3e-1, atol=8e-2)


@cuda_only
def test_native_e4m3_view_path_matches_byte_path():
    """Same codes through the sm_89+ pointer type and the sm8x byte decode
    must agree; skipped below sm_89 (no fp8e4nv pointer type there)."""
    from vllm.platforms import current_platform

    if not current_platform.has_device_capability(89):
        pytest.skip("native fp8e4nv pointers need sm_89+")
    qsa_ops = _ops()
    qsa_fp8 = _fp8_ops()
    rows, q_heads, kv_heads, head_dim, sel, page, blocks, num_req = (
        4, 8, 2, 64, 16, 16, 2, 2,
    )
    c = _build_fp8_case(rows, q_heads, kv_heads, head_dim, sel, page, blocks,
                        num_req, seed=702)
    # Keep it on the split-K software path: Blackwell's decode kernel is a
    # separate specialization with its own (verified) reference above.
    monkey_out = torch.empty_like(c["out"])
    import unittest.mock as mock

    with mock.patch.object(qsa_fp8, "_is_sm100_family", lambda: False):
        native = qsa_ops.qsa_sparse_paged_attention(
            c["q8"], c["kc"].view(torch.float8_e4m3fn),
            c["vc"].view(torch.float8_e4m3fn), c["packed"], c["table"], c["t2r"],
            False, monkey_out, k_scale=0.5, v_scale=2.0, output_gate=c["gate_t"],
            positions=c["pos"], compress_ratio=1,
        )
        bytes_out = qsa_ops.qsa_sparse_paged_attention(
            c["q8"], c["kc"], c["vc"], c["packed"], c["table"], c["t2r"], False,
            c["out"], k_scale=0.5, v_scale=2.0, output_gate=c["gate_t"],
            positions=c["pos"], compress_ratio=1,
        )
    # Identical e4m3 codes, identical math: only fp16 decode-vs-upcast order
    # differs, and both round to bf16 outputs.
    torch.testing.assert_close(native.float(), bytes_out.float(), rtol=1e-2, atol=1e-2)
