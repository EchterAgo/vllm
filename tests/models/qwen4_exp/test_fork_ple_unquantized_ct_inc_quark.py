# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the fork commit e0ae53ea4a9 ("PLE table unquantized
for CT/INC/Quark checkpoints").

CompressedTensors / INC (AutoRound) / Quark checkpoints quantize only Linear
and MoE weights and keep the PLE (n-gram) table in checkpoint dtype. The
selection happens in ``Qwen4ExpPLEEmbeddingMethod.from_quant_config``: each
family has a dedicated branch that must return
``Qwen4ExpPLEUnquantizedEmbeddingMethod`` silently -- *not* through the
generic "Falling back to unquantized PLE embedding" warning path, which is
what the pre-fix code did. Normal (linear) layers under the same configs must
still honor the quantization scheme.

Also guards the second half of the commit: fp8 PLE rows move as raw bytes
through the pinned-host lookup kernel (Triton cannot lower float8_e4m3fn
pointers on sm80, so a dtype-typed lookup silently loses bit patterns).
"""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs

import vllm.models.qwen4_exp.common.ngram_embedding as ngram_embedding_module
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.inc import INCConfig
from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
from vllm.models.qwen4_exp.nvidia.ngram_embedding import (
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEFp8EmbeddingMethod,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)

PLE_PREFIX = "model.layers.1.ple.ple_embedding.ngram_embedding"
LINEAR_PREFIX = "model.layers.1.mlp.linear_fc2"


@pytest.fixture()
def no_fallback_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """Route the module logger to caplog; fail if the generic fallback fired."""
    test_logger = logging.getLogger("test.ple_unquantized_ct_inc_quark")
    monkeypatch.setattr(ngram_embedding_module, "logger", test_logger)
    caplog.set_level(logging.WARNING, logger=test_logger.name)
    return caplog


def _assert_clean_unquantized(caplog: logging.Logger) -> None:
    assert caplog.records == [], (
        "the PLE table must be selected by a dedicated exclusion branch, "
        "not by the generic fallback warning: "
        + "\n".join(r.getMessage() for r in caplog.records)
    )


# --------------------------------------------------------------------------
# from_quant_config: dedicated silent branches per checkpoint family
# --------------------------------------------------------------------------


def test_compressed_tensors_without_scheme_for_ple_is_unquantized_silently(
    no_fallback_warning,
):
    quant_config = CompressedTensorsConfig(
        target_scheme_map={
            "re:.*linear_fc2": {
                "weights": QuantizationArgs(num_bits=8, type="int"),
            },
        },
        ignore=[],
        quant_format="int-quantized",
    )
    # The layer-config level fact the branch keys on: no scheme covers the PLE.
    assert quant_config.get_scheme_dict(None, layer_name=PLE_PREFIX) is None
    assert isinstance(
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(quant_config, PLE_PREFIX),
        Qwen4ExpPLEUnquantizedEmbeddingMethod,
    )
    _assert_clean_unquantized(no_fallback_warning)

    # Normal layers honor the same config: a scheme covers the linear prefix.
    assert quant_config.get_scheme_dict(None, layer_name=LINEAR_PREFIX) is not None


def test_compressed_tensors_scheme_covering_ple_is_not_the_exclusion_branch(
    no_fallback_warning,
):
    # If a scheme *does* match the PLE prefix, the CT exclusion branch must
    # not fire: the method then falls through to the generic warning path.
    quant_config = CompressedTensorsConfig(
        target_scheme_map={
            "re:.*ngram_embedding": {
                "weights": QuantizationArgs(num_bits=8, type="int"),
            },
        },
        ignore=[],
        quant_format="int-quantized",
    )
    assert quant_config.get_scheme_dict(None, layer_name=PLE_PREFIX) is not None
    assert isinstance(
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(quant_config, PLE_PREFIX),
        Qwen4ExpPLEUnquantizedEmbeddingMethod,
    )
    assert any("Falling back to unquantized PLE" in r.getMessage()
               for r in no_fallback_warning.records)


def test_inc_ple_table_is_unquantized_silently(no_fallback_warning):
    quant_config = INCConfig(
        weight_bits=4,
        group_size=128,
        block_name_to_quantize="model.layers",
        extra_config=None,
    )
    assert quant_config.get_name() == "inc"
    assert isinstance(
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(quant_config, PLE_PREFIX),
        Qwen4ExpPLEUnquantizedEmbeddingMethod,
    )
    _assert_clean_unquantized(no_fallback_warning)

    # INC's own resolution for a normal linear still quantizes it (bits=4):
    # the PLE exclusion must not flip the rest of the config to unquantized.
    method = quant_config.get_quant_method(
        MagicMock(spec=LinearBase), LINEAR_PREFIX
    )
    assert method is not None
    assert not isinstance(method, UnquantizedLinearMethod)


def test_quark_ple_table_is_unquantized_silently(no_fallback_warning):
    quant_config = QuarkConfig({"exclude": [], "global_quant_config": {}})
    assert quant_config.get_name() == "quark"
    assert isinstance(
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(quant_config, PLE_PREFIX),
        Qwen4ExpPLEUnquantizedEmbeddingMethod,
    )
    _assert_clean_unquantized(no_fallback_warning)


def test_quark_int8_global_still_quantizes_linears(no_fallback_warning):
    quant_config = QuarkConfig(
        {
            "exclude": [],
            "layer_type_quant_config": {},
            "global_quant_config": {
                "weight": {"dtype": "int8", "qscheme": "per_channel",
                           "symmetric": True},
                "input_tensors": {"dtype": "int8", "qscheme": "per_tensor",
                                  "is_dynamic": False},
            },
        }
    )
    # PLE stays BF16 (Quark quantizes Linear/MoE only), silently.
    assert isinstance(
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(quant_config, PLE_PREFIX),
        Qwen4ExpPLEUnquantizedEmbeddingMethod,
    )
    _assert_clean_unquantized(no_fallback_warning)
    # A normal linear under the same config resolves to a quantized method.
    _, _, method_cls = quant_config.get_quant_method_target(
        LINEAR_PREFIX, LinearBase
    )
    assert method_cls is not None
    assert method_cls is not UnquantizedLinearMethod


def test_explicit_ple_dtype_still_wins_over_the_exclusions():
    # The embedding_dtype override is checked before any quant-config branch.
    for config in (
        INCConfig(weight_bits=4, group_size=128,
                  block_name_to_quantize="model.layers", extra_config=None),
        QuarkConfig({"exclude": [], "global_quant_config": {}}),
    ):
        assert isinstance(
            Qwen4ExpPLEEmbeddingMethod.from_quant_config(
                config, PLE_PREFIX, "float8_e4m3fn"
            ),
            Qwen4ExpPLEFp8EmbeddingMethod,
        )


# --------------------------------------------------------------------------
# fp8 rows move as raw bytes through the pinned-host lookup (same commit)
# --------------------------------------------------------------------------


def _mock_etp_group(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.model_executor.layers.vocab_parallel_embedding as embedding_module
    import vllm.model_executor.parameter as parameter_module

    group = SimpleNamespace(
        rank_in_group=0, world_size=1, all_reduce=lambda tensor: tensor
    )
    monkeypatch.setattr(ngram_embedding_module, "get_etp_group", lambda: group)
    monkeypatch.setattr(
        ngram_embedding_module, "get_tp_group",
        lambda: SimpleNamespace(world_size=1),
    )
    monkeypatch.setattr(embedding_module, "get_tensor_model_parallel_rank",
                        lambda: 0)
    monkeypatch.setattr(embedding_module, "get_tensor_model_parallel_world_size",
                        lambda: 1)
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank",
                        lambda: 0)
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_world_size",
                        lambda: 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fp8_pinned_lookup_moves_rows_as_raw_bytes(
    monkeypatch: pytest.MonkeyPatch,
):
    """Every fp8 bit pattern survives the lookup unchanged.

    A dtype-typed lookup on sm80 would have to lower float8_e4m3fn pointers
    (unsupported) or normalize patterns like NaN (0x7F) and denormals; the
    committed kernel traffics in uint8 and must be bit-exact.
    """
    _mock_etp_group(monkeypatch)
    num_embeddings, embedding_dim = 8, 16
    with torch.device("cuda:0"):
        embedding = ngram_embedding_module.Qwen4ExpPLEPinnedHostEmbedding(
            num_embeddings,
            embedding_dim,
            params_dtype=torch.bfloat16,
            padding_size=1,
            prefix="test.ple_embedding",
            embedding_method=Qwen4ExpPLEFp8EmbeddingMethod(),
        )
    # Raw table bytes, incl. patterns the fp8 float round-trip would alter.
    gen = torch.Generator().manual_seed(0)
    table = torch.randint(
        0, 256, (num_embeddings, embedding_dim), dtype=torch.uint8,
        generator=gen,
    )
    table[0, 0] = 0x7F  # the fp8 E4M3FN NaN bit pattern
    embedding.weight.view(torch.uint8).copy_(table)

    ids = torch.tensor([0, 5, 2, 7], dtype=torch.int64, device="cuda:0")
    output = embedding._lookup(ids)
    assert output.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(
        output.view(torch.uint8).cpu(), table[ids.cpu()], rtol=0, atol=0
    )
