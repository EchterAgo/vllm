# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for fork commit d7791361b50 ("[Feature][Qwen4Exp] INT8
per-token-head KV cache for QSA on sm80").

The store quantizes K/V per (token, head) through
``triton_reshape_and_cache_flash_per_token_head_quant`` and packs the float32
scales INSIDE the page (``customize_spec`` sets ``state_content_bytes`` to
``2 * (head_size + pad)`` with ``pad = 4 / itemsize``); the QSA kernel carves
them back out with strided ``as_strided`` views (``_pth_caches``) and applies
the K scale to the scores and the V scale to the probabilities. The cache is
NOT the e4m3 software-dequant path: ``is_fp8 = not quant and dtype !=
bfloat16`` keeps int8 on the BF16 config table with fp32 partials (sm80 has
no int8 tensor-core dot, so the kernel widens to the query dtype natively).

Layers:
* host logic (CPU): the page packing rule, the dtype/mode gates, the impl's
  ``_pth`` selection and rejection of unsupported cache dtypes, the exact
  scale carve out of the padding (offsets + values), and the dispatch gate
  proving an int8 cache is configured as non-fp8 (BF16 table, fp32 partials,
  2 pipeline stages) while the per-tensor uint8 cache is fp8 (bf16 partials,
  1 stage when split);
* GPU: quantize/dequantize roundtrip through the store kernel, bit-exact
  against the absmax/round-half-away/clamp math with per-(token, head) scale
  shapes, and sparse attention over packed int8 pages against a dequantized
  fp32 reference (and the unquantized source within int8 norms).

    pytest -q tests/kernels/test_fork_qsa_int8_pth.py
"""

import pytest
import torch

from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    get_kv_quant_mode,
)

HAS_CUDA = torch.cuda.is_available()
cuda_only = pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA device")
DEVICE = "cuda" if HAS_CUDA else "cpu"

SCALE_BYTES = torch.empty(0, dtype=torch.float32).element_size()  # 4


def _backend():
    # nvidia.qsa <-> nvidia.model circular import: enter through model, the
    # order the engine uses via the model registry.
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSABackend

    return Qwen4ExpQSABackend


def _spec(dtype, head_size, kv_quant_mode, block_size=64, num_kv_heads=2):
    return AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        head_size_v=head_size,
        dtype=dtype,
        kv_quant_mode=kv_quant_mode,
    )


# ------------------------------------------------------------- layout gate
def test_customize_spec_packs_scales_inside_the_int8_page():
    """state_content_bytes = 2 * (head_size + 4/itemsize) for int8, so the
    per-(token, head) fp32 scales travel inside the page (LMCache tier,
    copy-on-write block copies, prefix sharing)."""
    customize = _backend().customize_spec
    for dtype in (torch.int8, torch.uint8):
        got = customize(_spec(dtype, 256, KVQuantMode.INT8_PER_TOKEN_HEAD))
        pad = SCALE_BYTES // dtype.itemsize
        assert got.state_content_bytes == (256 + pad) * dtype.itemsize * 2
        assert got.state_content_bytes == 2 * (256 + 4 // dtype.itemsize)
    # fp8 per-token-head packs identically (same itemsize).
    assert (
        customize(_spec(torch.uint8, 256, KVQuantMode.FP8_PER_TOKEN_HEAD))
        .state_content_bytes
        == 520
    )
    # int4 halves the data width before padding.
    assert (
        customize(_spec(torch.int8, 256, KVQuantMode.INT4_PER_TOKEN_HEAD))
        .state_content_bytes
        == 2 * (128 + 4)
    )
    # Dense modes keep the default layout, and an already-customized spec is
    # not re-packed.
    dense = customize(_spec(torch.bfloat16, 256, KVQuantMode.NONE))
    assert dense.state_content_bytes is None
    packed = _spec(torch.int8, 16, KVQuantMode.NONE)
    from dataclasses import replace as _replace

    fixed = _replace(packed, state_content_bytes=40)
    assert _backend().customize_spec(fixed) is fixed or (
        _backend().customize_spec(fixed).state_content_bytes == 40
    )


def test_kv_quant_mode_and_dtype_registration():
    assert get_kv_quant_mode("int8_per_token_head") is KVQuantMode.INT8_PER_TOKEN_HEAD
    assert get_kv_quant_mode("fp8_per_token_head") is KVQuantMode.FP8_PER_TOKEN_HEAD
    assert get_kv_quant_mode("fp8") is KVQuantMode.FP8_PER_TENSOR
    assert KVQuantMode.INT8_PER_TOKEN_HEAD.is_per_token_head
    assert not KVQuantMode.FP8_PER_TENSOR.is_per_token_head
    assert torch.int8
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE

    assert STR_DTYPE_TO_TORCH_DTYPE["int8_per_token_head"] is torch.int8
    supported = _backend().supported_kv_cache_dtypes
    assert "int8_per_token_head" in supported
    assert "fp8_per_token_head" in supported


# --------------------------------------------------------- impl-level gate
def _impl(kv_cache_dtype, head_size=16, num_kv_heads=2, new=True):
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAImpl

    impl = Qwen4ExpQSAImpl.__new__(Qwen4ExpQSAImpl)
    if new:
        impl.dcp_world_size = 1
        impl.dcp_rank = 0
        Qwen4ExpQSAImpl.__init__(
            impl,
            num_heads=8,
            head_size=head_size,
            scale=head_size**-0.5,
            num_kv_heads=num_kv_heads,
            kv_cache_dtype=kv_cache_dtype,
        )
    return impl


def test_impl_selects_pth_only_for_per_token_head_dtypes():
    assert _impl("int8_per_token_head")._pth is True
    assert _impl("fp8_per_token_head")._pth is True
    assert _impl("fp8")._pth is False
    assert _impl("fp8_e4m3")._pth is False
    assert _impl("auto")._pth is False
    assert _impl("int8_per_token_head")._k_scale_cache is None


def test_impl_rejects_cache_dtypes_without_a_read_path():
    # nvfp4 now has a read path (rc1 added NVFP4 QSA), so it is no longer a
    # "dtype without a read path"; only the genuinely unsupported dtypes remain.
    for bad in ("int4_per_token_head", "float8_e5m2"):
        with pytest.raises(NotImplementedError, match="BF16, FP8-e4m3"):
            _impl(bad)


# ------------------------------------------------------------- scale carve
HEAD_DIM = 16
PAD = SCALE_BYTES  # int8 itemsize 1 -> 4 bytes of fp32 padding
CONTENT = 2 * (HEAD_DIM + PAD)  # 40 bytes per (head, slot)


def test_pth_caches_carve_scale_views_from_the_page_padding():
    """The strided float32 views must land exactly on the inline padding:
    K scale at head_dim, V scale at padded_hs + head_dim, and the layout is
    (blocks, tokens, heads) — one scale per (token, head)."""
    num_blocks, num_kv_heads, page = 2, 2, 4
    kv_cache = torch.zeros(
        num_blocks, num_kv_heads, page, CONTENT, dtype=torch.int8
    )
    impl = _impl("int8_per_token_head", head_size=HEAD_DIM, num_kv_heads=num_kv_heads)
    key_cache, value_cache, k_scale, v_scale = impl._pth_caches(kv_cache)

    assert key_cache.shape == (num_blocks, page, num_kv_heads, HEAD_DIM + PAD)
    assert value_cache.shape == key_cache.shape
    # Per-(token, head) granularity.
    assert k_scale.shape == (num_blocks, page, num_kv_heads)
    assert v_scale.shape == k_scale.shape
    assert k_scale.dtype == v_scale.dtype == torch.float32
    # Fresh views default-fill to 1.0 (never read garbage scales).
    assert torch.equal(k_scale, torch.ones_like(k_scale))
    assert torch.equal(v_scale, torch.ones_like(v_scale))

    # Write markers straight into the page bytes at the documented offsets:
    # K scale at [head_dim, head_dim+pad), V scale at [padded_hs+head_dim,
    # 2*(head_dim+pad)). Reading them back through the live views proves the
    # as_strided carve aliases the exact padding bytes (views are cached, so
    # k_scale/v_scale still reference the same storage).
    markers_k = torch.arange(
        num_blocks * page * num_kv_heads, dtype=torch.float32
    ).reshape(num_blocks, page, num_kv_heads)
    markers_v = markers_k + 100.0
    for b in range(num_blocks):
        for h in range(num_kv_heads):
            for s in range(page):
                slot = kv_cache[b, h, s]
                slot[HEAD_DIM : HEAD_DIM + PAD].view(torch.float32).copy_(
                    markers_k[b, s, h].view(1)
                )
                slot[HEAD_DIM + PAD + HEAD_DIM :].view(torch.float32).copy_(
                    markers_v[b, s, h].view(1)
                )
    torch.testing.assert_close(k_scale.cpu(), markers_k, rtol=0, atol=0)
    torch.testing.assert_close(v_scale.cpu(), markers_v, rtol=0, atol=0)
    # The data regions of the page stay addressable as K/V views.
    assert key_cache.is_contiguous() is False  # padded stride, data is leading
    assert torch.equal(key_cache[..., 0].cpu(), torch.zeros_like(k_scale))


def test_pth_caches_fill_is_confined_to_scale_padding():
    num_blocks, num_kv_heads, page = 1, 2, 4
    kv_cache = torch.full(
        (num_blocks, num_kv_heads, page, CONTENT), 7, dtype=torch.int8
    )
    impl = _impl("int8_per_token_head", head_size=HEAD_DIM, num_kv_heads=num_kv_heads)
    impl._pth_caches(kv_cache)
    # The 1.0 fill writes float 1.0 = bytes 00 00 80 3F into the two scale
    # fields of every (head, slot); the K/V data bytes must be untouched.
    for h in range(num_kv_heads):
        for s in range(page):
            slot = kv_cache[0, h, s]
            assert torch.equal(
                slot[:HEAD_DIM], torch.full((HEAD_DIM,), 7, dtype=torch.int8)
            )
            assert torch.equal(
                slot[HEAD_DIM + PAD : HEAD_DIM + PAD + HEAD_DIM],
                torch.full((HEAD_DIM,), 7, dtype=torch.int8),
            )
            assert (
                float(slot[HEAD_DIM : HEAD_DIM + PAD].view(torch.float32)) == 1.0
            )
            assert (
                float(
                    slot[HEAD_DIM + PAD + HEAD_DIM : 2 * (HEAD_DIM + PAD)].view(
                        torch.float32
                    )
                )
                == 1.0
            )


# --------------------------------------------------- dispatch gate (is_fp8)
class _Launcher:
    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return launch


def _pth_tensors(rows, q_heads, kv_heads, head_dim, sel):
    blocks, page = 2, 4
    q = torch.zeros(rows, q_heads, head_dim, dtype=torch.bfloat16)
    kv_cache = torch.zeros(blocks, kv_heads, page, CONTENT, dtype=torch.int8)
    scales = torch.ones(blocks, page, kv_heads, dtype=torch.float32)
    k_cache = kv_cache.transpose(1, 2).split(head_dim + PAD, dim=-1)[0]
    v_cache = kv_cache.transpose(1, 2).split(head_dim + PAD, dim=-1)[1]
    # rc1 block-ID mode: indices are [rows, block_topk] block IDs (with
    # compress_ratio=1 each block is one token, resolved via the block table,
    # matching the old packed logical-token form); the valid count comes from
    # `positions`, not an inline column.
    idx = torch.zeros(rows, sel, dtype=torch.int32)
    pos = torch.full((rows,), sel - 1, dtype=torch.int64)
    table = torch.zeros(rows, 1, dtype=torch.int32)
    t2r = torch.zeros(rows, dtype=torch.int32)
    gate = torch.zeros(rows, q_heads, head_dim, dtype=torch.bfloat16)
    out = torch.empty(rows, q_heads, head_dim, dtype=torch.bfloat16)
    return q, k_cache, v_cache, scales, idx, pos, table, t2r, gate, out


def test_int8_cache_is_not_the_fp8_path(monkeypatch):
    """is_fp8 = not quant and dtype != bfloat16: an int8 cache with tensor
    scales must reach the config table as non-fp8 (BF16 table, fp32
    partials, 2 pipeline stages, QUANT=True in-kernel scale application),
    while the per-tensor uint8 cache stays fp8 (bf16 partials, 1 stage)."""
    qsa_ops = pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.qsa")
    monkeypatch.setattr(qsa_ops, "_is_sm80", lambda: True)
    monkeypatch.setattr(qsa_ops, "_is_sm90", lambda: False)
    monkeypatch.setattr(qsa_ops, "_is_sm120", lambda: False)
    monkeypatch.setattr(qsa_ops, "_is_sm100", lambda: False)

    sel_cfg_calls = []
    real_select = qsa_ops._select_config

    def spy_select(*args, **kwargs):
        got = real_select(*args, **kwargs)
        sel_cfg_calls.append((args, kwargs, got))
        # Force a split-K launch so partials/stages are exercised host-side.
        return (got[0], got[1], got[2], 2)

    monkeypatch.setattr(qsa_ops, "_select_config", spy_select)
    main_rec, merge_rec = _Launcher(), _Launcher()
    monkeypatch.setattr(
        qsa_ops, "_qsa_sparse_paged_gqa_splitk_kernel", main_rec
    )
    monkeypatch.setattr(qsa_ops, "_qsa_merge_splitk_kernel", merge_rec)

    rows, q_heads, kv_heads, head_dim, sel = 4, 8, 2, HEAD_DIM, 32
    q, kc, vc, scales, idx, pos, table, t2r, gate, out = _pth_tensors(
        rows, q_heads, kv_heads, head_dim, sel
    )
    got = qsa_ops.qsa_sparse_paged_attention(
        q, kc, vc, idx, table, t2r, False, out,
        k_scale=scales, v_scale=scales.clone(), output_gate=gate,
        positions=pos, compress_ratio=1,
    )
    # The real _qsa_sparse_paged_splitk runs (kernel launches are stubbed).
    assert got is out
    assert len(sel_cfg_calls) == 1
    # is_fp8 must be False for the int8 per-token-head cache.
    assert sel_cfg_calls[0][0][4] is False
    _, launch_args, launch_kwargs = main_rec.launches[0]
    assert launch_kwargs["QUANT"] is True
    assert launch_kwargs["num_stages"] == 2
    assert launch_args[13] is scales and launch_args[14] is not scales  # v scale
    partial = launch_args[7]
    assert partial.dtype == torch.float32, "int8 partials must stay fp32"
    assert len(merge_rec.launches) == 1

    # Same call shape, per-tensor e4m3 cache (raw bytes): the fp8 table and
    # bf16 partials with the 1-stage software-dequant split.
    main_rec.launches.clear()
    merge_rec.launches.clear()
    sel_cfg_calls.clear()
    q8 = torch.zeros(rows, q_heads, head_dim, dtype=torch.float8_e4m3fn)
    kc8 = torch.zeros(2, 4, kv_heads, head_dim, dtype=torch.uint8)
    qsa_ops.qsa_sparse_paged_attention(
        q8, kc8, kc8.clone(), idx, table, t2r, False, out,
        k_scale=1.0, v_scale=1.0, output_gate=gate,
        positions=pos, compress_ratio=1,
    )
    assert sel_cfg_calls[0][0][4] is True
    _, fp8_args, fp8_kwargs = main_rec.launches[0]
    assert fp8_kwargs["QUANT"] is False
    assert fp8_kwargs["num_stages"] == 1, "byte-dequant splits run 1 stage"
    assert fp8_args[7].dtype == torch.bfloat16, "fp8 path uses bf16 partials"


# --------------------------------------------------------------- GPU parts
def _ref_per_token_head_quant(x, quant_max):
    """absmax / QUANT_MAX, round half away from zero, clamp — the exact math
    of _reshape_cache_per_token_head."""
    xf = x.float()
    scale = torch.maximum(xf.abs().amax(dim=-1, keepdim=True) / quant_max, torch.tensor(1e-6))
    q = xf * (1.0 / scale)
    q = torch.where(q >= 0, q + 0.5, q - 0.5)
    q = q.clamp(-128.0, quant_max)
    return q.to(torch.int8), scale.squeeze(-1)


@cuda_only
def test_int8_store_roundtrip_bit_exact():
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash_per_token_head_quant,
    )

    gen = torch.Generator(device="cpu").manual_seed(340)
    tokens, heads, hd = 6, 3, 32
    blocks, page = 2, 4
    key = (torch.randn(tokens, heads, hd, generator=gen) * 2.0).to(DEVICE, torch.bfloat16)
    value = (torch.randn(tokens, heads, hd, generator=gen) * 2.0).to(DEVICE, torch.bfloat16)
    key_cache = torch.zeros(blocks, page, heads, hd, dtype=torch.int8, device=DEVICE)
    value_cache = torch.zeros_like(key_cache)
    k_scale_cache = torch.zeros(blocks, page, heads, dtype=torch.float32, device=DEVICE)
    v_scale_cache = torch.zeros_like(k_scale_cache)
    # Slot 5 stays empty, slot -1 is skipped by the kernel.
    slots = torch.tensor([0, 1, 2, 3, -1, 7], dtype=torch.int64, device=DEVICE)

    triton_reshape_and_cache_flash_per_token_head_quant(
        key, value, key_cache, value_cache,
        k_scale_cache, v_scale_cache, slots,
        kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
    )

    k_ref, ks_ref = _ref_per_token_head_quant(key.cpu(), 127.0)
    v_ref, vs_ref = _ref_per_token_head_quant(value.cpu(), 127.0)
    written = [0, 1, 2, 3, 7]  # every slot but the skipped (-1) token's
    tok_of_slot = {int(s): i for i, s in enumerate([0, 1, 2, 3, -1, 7]) if s >= 0}
    for slot in written:
        b, off = slot // page, slot % page
        t = tok_of_slot[slot]
        # Bit-exact quantized bytes and scales (same fp32 math).
        assert torch.equal(key_cache[b, off].cpu(), k_ref[t]), slot
        assert torch.equal(value_cache[b, off].cpu(), v_ref[t]), slot
        # absmax reduction order can flip the scale by one fp32 ulp; the
        # stored quantized bytes are still bit-exact (asserted above).
        torch.testing.assert_close(k_scale_cache[b, off].cpu(), ks_ref[t],
                                   rtol=1e-6, atol=0)
        torch.testing.assert_close(v_scale_cache[b, off].cpu(), vs_ref[t],
                                   rtol=1e-6, atol=0)
        # Dequant error is bounded by half an LSB of that head's scale.
        deq = key_cache[b, off].cpu().float() * k_scale_cache[b, off].cpu()[..., None]
        assert (deq - key[t].cpu().float()).abs().max() <= ks_ref[t].max() / 2 + 1e-6

    # The untouched slot kept its zero scale (no stale NaN/1.0 drift).
    b, off = 1, 1
    assert int(b * page + off) == 5
    assert torch.equal(key_cache[b, off].cpu(), torch.zeros(heads, hd, dtype=torch.int8))
    assert torch.equal(k_scale_cache[b, off].cpu(), torch.zeros(heads))


@cuda_only
def test_int8_per_token_head_attention_matches_dequantized_reference():
    """Full path: fused-equivalent store into the PACKED page via the impl's
    carved views, then QSA sparse attention over it applying the per
    (token, head) scales to the scores and the PV product."""
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash_per_token_head_quant,
    )

    qsa_ops = pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.qsa")

    gen = torch.Generator(device="cpu").manual_seed(341)
    head_dim = HEAD_DIM
    kv_heads, page, blocks = 2, 4, 2
    store_tokens = blocks * page  # 8, fills every slot
    key_src = torch.randn(store_tokens, kv_heads, head_dim, generator=gen)
    value_src = torch.randn(store_tokens, kv_heads, head_dim, generator=gen)
    kv_cache = torch.zeros(
        blocks, kv_heads, page, CONTENT, dtype=torch.int8, device=DEVICE
    )
    impl = _impl("int8_per_token_head", head_size=head_dim, num_kv_heads=kv_heads)
    key_cache, value_cache, k_scale_cache, v_scale_cache = impl._pth_caches(kv_cache)

    triton_reshape_and_cache_flash_per_token_head_quant(
        key_src.to(DEVICE, torch.bfloat16),
        value_src.to(DEVICE, torch.bfloat16),
        key_cache, value_cache, k_scale_cache, v_scale_cache,
        torch.arange(store_tokens, dtype=torch.int64, device=DEVICE),
        kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
    )
    # Per-(token, head) scale granularity, inside the page.
    assert k_scale_cache.shape == (blocks, page, kv_heads)

    rows, q_heads, sel = 4, 8, 4
    group = q_heads // kv_heads
    q = torch.randn(rows, q_heads, head_dim, generator=gen).to(DEVICE, torch.bfloat16)
    idx_logical = (
        torch.stack([torch.randperm(store_tokens, generator=gen)[:sel] for _ in range(rows)])
        .int()
    )
    # rc1 block-ID mode: pass the logical token indices directly as block IDs
    # (compress_ratio=1 => each block is one token, resolved via the block
    # table exactly as the old packed form); the count comes from positions.
    packed = idx_logical.to(DEVICE)
    pos = torch.full((rows,), sel - 1, dtype=torch.int64, device=DEVICE)
    table = (
        torch.arange(blocks, dtype=torch.int32).repeat(rows, 1).to(DEVICE)
    )
    t2r = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
    gate = torch.randn(rows, q_heads, head_dim, generator=gen).to(
        DEVICE, torch.bfloat16
    )
    out = torch.empty(rows, q_heads, head_dim, dtype=torch.bfloat16, device=DEVICE)

    got = qsa_ops.qsa_sparse_paged_attention(
        q, key_cache, value_cache, packed, table, t2r, False, out,
        k_scale=k_scale_cache, v_scale=v_scale_cache, output_gate=gate,
        positions=pos, compress_ratio=1,
    )
    assert got is out
    assert torch.isfinite(got.float()).all()

    # Reference over the exact dequantized cache contents.
    k_dq = key_cache[..., :head_dim].float() * k_scale_cache[..., None]
    v_dq = value_cache[..., :head_dim].float() * v_scale_cache[..., None]
    # Views are (blocks, page, heads, dim) already for scales; key_cache from
    # _pth_caches is (blocks, page, heads, padded) via the transpose.
    ref_out = torch.zeros(rows, q_heads, head_dim, dtype=torch.float32, device=DEVICE)
    idx_cpu = idx_logical.cpu()
    for r in range(rows):
        for h in range(q_heads):
            kvh = h // group
            ks = k_dq[:, :, kvh][idx_cpu[r] // page, idx_cpu[r] % page]
            vs = v_dq[:, :, kvh][idx_cpu[r] // page, idx_cpu[r] % page]
            s = (q[r, h].float() @ ks.T) * head_dim**-0.5
            p = torch.softmax(s, dim=-1)
            ref_out[r, h] = p @ vs
        ref_out[r] = ref_out[r].to(torch.bfloat16).float() * torch.sigmoid(
            gate[r].float()
        )
    torch.testing.assert_close(got.float(), ref_out, rtol=2e-2, atol=2e-2)

    # And the unquantized source, within int8 per-head norms: every dequant
    # error is <= scale/2 = absmax/254 per element.
    ref_src = torch.zeros_like(ref_out)
    keyf = key_src.to(DEVICE)
    valf = value_src.to(DEVICE)
    for r in range(rows):
        for h in range(q_heads):
            kvh = h // group
            ks = keyf[idx_cpu[r], kvh]
            vs = valf[idx_cpu[r], kvh]
            s = (q[r, h].float() @ ks.T) * head_dim**-0.5
            p = torch.softmax(s, dim=-1)
            ref_src[r, h] = p @ vs
        ref_src[r] = ref_src[r].to(torch.bfloat16).float() * torch.sigmoid(
            gate[r].float()
        )
    torch.testing.assert_close(got.float(), ref_src, rtol=5e-2, atol=2e-2)


def test_int8_head_dim_from_padded_page_wrapper_gate():
    """The wrapper accepts q.shape[2] <= k_cache.shape[3] only for quant
    caches: the page carries scale padding past the real head dim, while a
    non-quant cache must match exactly (otherwise padding would be scored)."""
    qsa_ops = pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.qsa")
    main_rec = _Launcher()
    orig = qsa_ops._qsa_sparse_paged_splitk
    qsa_ops._qsa_sparse_paged_splitk = lambda *a, **k: "dispatched"
    try:
        rows, q_heads, kv_heads, head_dim, sel = 2, 4, 2, HEAD_DIM, 4
        q, kc, vc, scales, idx, pos, table, t2r, gate, out = _pth_tensors(
            rows, q_heads, kv_heads, head_dim, sel
        )
        # Quant + padded page: fine.
        qsa_ops.qsa_sparse_paged_attention(
            q, kc, vc, idx, table, t2r, False, out,
            k_scale=scales, v_scale=scales, output_gate=gate,
            positions=pos, compress_ratio=1,
        )
        # Exact-dim bf16 cache: fine.
        qbf = torch.zeros(rows, q_heads, head_dim, dtype=torch.bfloat16)
        kbf = torch.zeros(2, 4, kv_heads, head_dim, dtype=torch.bfloat16)
        qsa_ops.qsa_sparse_paged_attention(
            qbf, kbf, kbf.clone(), idx, table, t2r, False, out, output_gate=gate,
            positions=pos, compress_ratio=1,
        )
        # Padded dims WITHOUT quant: rejected (q dim < cache dim, no scales).
        with pytest.raises(ValueError, match="grouped-query heads"):
            qsa_ops.qsa_sparse_paged_attention(
                qbf, kc, vc, idx, table, t2r, False, out, output_gate=gate,
                positions=pos, compress_ratio=1,
            )
    finally:
        qsa_ops._qsa_sparse_paged_splitk = orig


def test_no_duplicate_do_kv_cache_update_definition():
    """The rebase lineage once carried a plain do_kv_cache_update AFTER the
    _pth dispatch in Qwen4ExpQSAImpl; Python bound the later def, silently
    killing the per-token-head quant store path. Pin: exactly one def in the
    class body, and it must be the _pth-aware one."""
    import inspect

    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAImpl

    src = inspect.getsource(Qwen4ExpQSAImpl)
    assert src.count("def do_kv_cache_update") == 1
    body = src.split("def do_kv_cache_update", 1)[1]
    assert "_pth" in body.split("def ", 1)[0]
