# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for fork commit 9d0bf935340 ("[Bugfix][Qwen4Exp] Sync
QSA fp8 KV dequant scales from the checkpoint").

The QSA fp8 KV path quantizes on write with the ``_k_scale``/``_v_scale``
buffers (the checkpoint's ``k_scale``/``v_scale`` tensors land on them through
``_remap_qsa_cache_scale_name``) but dequantizes on read with the host floats
``_k_scale_float``/``_v_scale_float``. Before the fix nothing copied the
buffers into the floats: they stayed at the ``set_default_quant_scales``
default of 1.0 and the calibrated scales were silently ignored on dequant.

These tests drive ``Qwen4ExpQSAAttention.process_weights_after_loading``
directly (tiny GPU tensors when a GPU is present, CPU otherwise), the
checkpoint-name remapper that fills the buffers, and the fp8 dtype gate that
keeps the sync off BF16/int8 caches. They also pin the class-level wiring:
the effective ``process_weights_after_loading`` is the sync version (there is
a dead zero-arg definition earlier in the class body; the later def wins and
the loader calls it through ``is_deferred_attention_layer``), and a non-fp8
cache must leave the floats untouched — an assertion that flips if the two
definitions ever change places.
"""

import inspect
from types import SimpleNamespace

import pytest
import torch

HAS_CUDA = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if HAS_CUDA else [])

FP8_DTYPES = ("fp8", "fp8_e4m3")


def _qsa_module():
    # nvidia.qsa <-> nvidia.model circular import: enter through model, the
    # order the engine uses via the model registry.
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
    import vllm.models.qwen4_exp.nvidia.qsa as qsa_module

    return qsa_module


def _attention_cls():
    return _qsa_module().Qwen4ExpQSAAttention


def _make_layer(kv_cache_dtype: str, device: str, k_scale: float, v_scale: float):
    """A stub carrying exactly the state process_weights_after_loading reads,
    laid out like set_default_quant_scales + a weight loader would leave it."""
    layer = SimpleNamespace()
    layer.kv_cache_dtype = kv_cache_dtype
    layer._k_scale = torch.ones(1, dtype=torch.float32, device=device)
    layer._v_scale = torch.ones(1, dtype=torch.float32, device=device)
    layer._k_scale_cpu = torch.tensor(1.0, dtype=torch.float32)
    layer._v_scale_cpu = torch.tensor(1.0, dtype=torch.float32)
    layer._k_scale_float = 1.0
    layer._v_scale_float = 1.0
    # The loader fills the buffers from the checkpoint (device side); the
    # host floats are what the bug left stale.
    layer._k_scale.fill_(k_scale)
    layer._v_scale.fill_(v_scale)
    return layer


# ------------------------------------------------------------- class wiring
def test_sync_version_is_the_effective_method():
    attn_cls = _attention_cls()
    fn = attn_cls.process_weights_after_loading
    # The deferred loader calls this with the activation dtype; the dead
    # zero-arg duplicate must not be what wins the name.
    assert fn.__code__.co_argcount == 2, (
        "process_weights_after_loading is not the (self, act_dtype) sync"
    )
    assert "act_dtype" in fn.__code__.co_varnames[:2]
    # The body is the checkpoint sync: it fills the CPU scale buffers, which
    # only the sync version touches.
    src = inspect.getsource(fn)
    assert "_k_scale_float" in src and "_k_scale_cpu" in src
    assert "fp8" in src, "the fp8-only gate disappeared"


def test_layer_is_a_deferred_attention_layer():
    from vllm.model_executor.layers.attention import is_deferred_attention_layer
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

    attn_cls = _attention_cls()
    assert issubclass(attn_cls, AttentionLayerBase)
    layer = attn_cls.__new__(attn_cls)
    assert is_deferred_attention_layer(layer), (
        "the weight loader no longer treats QSA owners as deferred layers"
    )


# ------------------------------------------------------- checkpoint mapping
@pytest.mark.parametrize(
    ("name", "want"),
    [
        # The merged owner keeps the cache scales on itself, not under attn.
        ("model.layers.3.self_attn.attn.k_scale", "model.layers.3.self_attn._k_scale"),
        ("model.layers.3.self_attn.attn.v_scale", "model.layers.3.self_attn._v_scale"),
        ("model.layers.3.self_attn.attn._k_scale", "model.layers.3.self_attn._k_scale"),
        ("model.layers.3.self_attn.k_proj.k_scale", "model.layers.3.self_attn._k_scale"),
        ("model.layers.3.self_attn.k_proj.output_scale", "model.layers.3.self_attn._k_scale"),
        ("model.layers.3.self_attn.v_proj.v_scale", "model.layers.3.self_attn._v_scale"),
        ("model.layers.3.self_attn.k_scale", "model.layers.3.self_attn._k_scale"),
    ],
)
def test_remap_qsa_cache_scale_name_routes_scales_to_the_owner(name, want):
    from vllm.models.qwen4_exp.nvidia.model import _remap_qsa_cache_scale_name

    assert _remap_qsa_cache_scale_name(name, frozenset({3})) == want


def test_remap_qsa_cache_scale_name_leaves_other_layers_and_weights_alone():
    from vllm.models.qwen4_exp.nvidia.model import _remap_qsa_cache_scale_name

    qsa = frozenset({3})
    # A non-QSA layer keeps its generic attn path.
    keep = "model.layers.7.self_attn.attn.k_scale"
    assert _remap_qsa_cache_scale_name(keep, qsa) == keep
    # Ordinary weights on a QSA layer are not scales.
    weight = "model.layers.3.self_attn.k_proj.weight"
    assert _remap_qsa_cache_scale_name(weight, qsa) == weight
    # The loader tolerates checkpoints without cache scales at all.
    from vllm.models.qwen4_exp.nvidia.model import (
        _QWEN4_EXP_IGNORED_MISSING_SUFFIXES,
    )

    assert ".k_scale" in _QWEN4_EXP_IGNORED_MISSING_SUFFIXES
    assert "_v_scale" in _QWEN4_EXP_IGNORED_MISSING_SUFFIXES


# ------------------------------------------------------------------ sync
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("kv_cache_dtype", "k_scale", "v_scale", "syncs"),
    [
        ("fp8", 0.375, 2.0, True),
        ("fp8_e4m3", 0.5, 0.25, True),
        # The read path only dequantizes with host floats for per-tensor fp8.
        ("bfloat16", 0.375, 2.0, False),
        ("auto", 0.375, 2.0, False),
        ("int8_per_token_head", 0.375, 2.0, False),
        ("fp8_per_token_head", 0.375, 2.0, False),
    ],
)
def test_process_weights_after_loading_syncs_buffers_into_host_floats(
    device, kv_cache_dtype, k_scale, v_scale, syncs
):
    layer = _make_layer(kv_cache_dtype, device, k_scale, v_scale)
    _attention_cls().process_weights_after_loading(layer, torch.bfloat16)
    if syncs:
        # Dequant reads exactly the calibrated checkpoint factors now.
        assert layer._k_scale_float == k_scale
        assert layer._v_scale_float == v_scale
        # The CPU mirrors follow too (host-scale consumers).
        assert float(layer._k_scale_cpu) == k_scale
        assert float(layer._v_scale_cpu) == v_scale
    else:
        assert layer._k_scale_float == 1.0
        assert layer._v_scale_float == 1.0
        assert float(layer._k_scale_cpu) == 1.0


@pytest.mark.parametrize("device", DEVICES)
def test_unit_default_scales_warn_like_the_generic_path(device):
    """Sentinel check in the same spirit as the PLE scale guards in
    ngram_embedding.py: a checkpoint that carried no scales leaves the
    buffers at the 1.0 default, and that must be loud, not silent."""
    qsa_module = _qsa_module()
    layer = _make_layer("fp8_e4m3", device, 1.0, 1.0)
    warnings = []
    orig = qsa_module.logger.warning_once
    qsa_module.logger.warning_once = lambda msg, *a, **k: warnings.append(
        msg % a if a else msg
    )
    try:
        _attention_cls().process_weights_after_loading(layer, torch.bfloat16)
    finally:
        qsa_module.logger.warning_once = orig
    assert layer._k_scale_float == 1.0 and layer._v_scale_float == 1.0
    assert any("scaling factor 1.0" in w for w in warnings), warnings


@pytest.mark.parametrize("device", DEVICES)
def test_calibrated_scales_do_not_warn(device):
    qsa_module = _qsa_module()
    layer = _make_layer("fp8_e4m3", device, 0.375, 2.0)
    warnings = []
    orig = qsa_module.logger.warning_once
    qsa_module.logger.warning_once = lambda msg, *a, **k: warnings.append(msg)
    try:
        _attention_cls().process_weights_after_loading(layer, torch.bfloat16)
    finally:
        qsa_module.logger.warning_once = orig
    assert warnings == []


def test_reload_resyncs_after_layerwise_weight_update():
    """Layerwise reload refills the buffers; the deferred hook fires again
    and the floats must follow the NEW scales, not stay on the old ones."""
    device = "cuda" if HAS_CUDA else "cpu"
    layer = _make_layer("fp8", device, 0.375, 2.0)
    _attention_cls().process_weights_after_loading(layer, torch.bfloat16)
    assert (layer._k_scale_float, layer._v_scale_float) == (0.375, 2.0)
    # Second load with different calibration (e.g. a new expert copy).
    layer._k_scale.fill_(0.125)
    layer._v_scale.fill_(0.5)
    _attention_cls().process_weights_after_loading(layer, torch.bfloat16)
    assert (layer._k_scale_float, layer._v_scale_float) == (0.125, 0.5)
    assert float(layer._k_scale_cpu) == 0.125
    assert float(layer._v_scale_cpu) == 0.5


# ------------------------------------------------- end-to-end read-path fold
@pytest.mark.parametrize("device", DEVICES, ids=["cpu", "cuda"][: len(DEVICES)])
def test_synced_scales_reach_the_kernel_scale_folding(device):
    """The whole chain the bug broke: checkpoint -> buffer -> host float ->
    kernel softmax/output scales. A stale 1.0 float changes the fp8 byte
    path's softmax scale by the K factor, so this pins it numerically."""
    qsa_ops = pytest.importorskip("vllm.models.qwen4_exp.nvidia.ops.qsa")

    class _Recorder:
        calls = []

        def __call__(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return "dispatched"

    rec = _Recorder()
    rec.calls = []
    orig = qsa_ops._qsa_sparse_paged_splitk
    qsa_ops._qsa_sparse_paged_splitk = rec
    try:
        attn_cls = _attention_cls()
        layer = _make_layer("fp8_e4m3", device, 0.375, 2.0)
        attn_cls.process_weights_after_loading(layer, torch.bfloat16)

        head_dim, rows, q_heads, kv_heads, sel, page, blocks = 64, 2, 4, 1, 8, 8, 1
        q8 = torch.zeros(rows, q_heads, head_dim, dtype=torch.float8_e4m3fn)
        kc = torch.zeros(blocks, page, kv_heads, head_dim, dtype=torch.uint8)
        vc = torch.zeros_like(kc)
        idx = torch.zeros(rows, sel, dtype=torch.int32)
        # rc1 block-ID mode: the count comes from `pos` (compress_ratio=1 =>
        # each block ID is one token), not an inline column.
        pos = torch.full((rows,), sel - 1, dtype=torch.int64)
        table = torch.zeros(rows, 1, dtype=torch.int32)
        t2r = torch.zeros(rows, dtype=torch.int32)
        gate = torch.zeros(rows, q_heads, head_dim, dtype=torch.bfloat16)
        out = torch.empty(rows, q_heads, head_dim, dtype=torch.bfloat16)
        qsa_ops.qsa_sparse_paged_attention(
            q8, kc, vc, idx, table, t2r, False, out,
            k_scale=layer._k_scale_float,
            v_scale=layer._v_scale_float,
            output_gate=gate,
            positions=pos,
            compress_ratio=1,
        )
        assert len(rec.calls) == 1
        args = rec.calls[0][0]
        # Byte decode folds 2**16 into scores and 2**8 into the output on top
        # of the checkpoint scales.
        assert args[9] == pytest.approx(head_dim**-0.5 * 0.375 * 65536.0)
        assert args[10] == pytest.approx(2.0 * 256.0)
    finally:
        qsa_ops._qsa_sparse_paged_splitk = orig
