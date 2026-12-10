# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the fork commit c8910406db1 ("keep the PLE table
unquantized for AutoAWQ checkpoints").

AutoAWQ gemm exports (e.g. Qwen3.8-Flash-Next-AWQ-g32) quantize only the
routed-expert projections and leave the PLE shards in checkpoint dtype.
Before the fix, ``Qwen4ExpPLEEmbeddingMethod.from_quant_config`` fell through
for ``AutoAWQConfig`` (``get_name() == "auto_awq"``); now a dedicated branch
must return ``Qwen4ExpPLEUnquantizedEmbeddingMethod`` silently, matching the
CT/INC/Quark branches, while ordinary linear layers still get an AWQ-quantized
method from the very same config.
"""

import logging
from unittest.mock import MagicMock

import pytest

import vllm.models.qwen4_exp.common.ngram_embedding as ngram_embedding_module
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig
from vllm.models.qwen4_exp.nvidia.ngram_embedding import (
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEFp8EmbeddingMethod,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)

PLE_PREFIX = "model.layers.1.ple.ple_embedding.ngram_embedding"
LINEAR_PREFIX = "model.layers.1.mlp.experts.0.down_proj"


@pytest.fixture()
def cap_warn(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    test_logger = logging.getLogger("test.ple_unquantized_autoawq")
    monkeypatch.setattr(ngram_embedding_module, "logger", test_logger)
    caplog.set_level(logging.WARNING, logger=test_logger.name)
    return caplog


def _awq_config(**kwargs) -> AutoAWQConfig:
    params = dict(
        weight_bits=4,
        group_size=32,
        zero_point=True,
        lm_head_quantized=False,
    )
    params.update(kwargs)
    return AutoAWQConfig(**params)


def test_gate_keys_on_the_method_name():
    # The branch is `quant_config.get_name() == "auto_awq"`; keep the name it
    # is written against honest.
    assert _awq_config().get_name() == "auto_awq"


def test_awq_ple_table_is_unquantized_silently(cap_warn):
    quant_config = _awq_config()
    assert isinstance(
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(quant_config, PLE_PREFIX),
        Qwen4ExpPLEUnquantizedEmbeddingMethod,
    )
    assert cap_warn.records == [], (
        "auto_awq must hit the dedicated branch, not the generic fallback: "
        + "\n".join(r.getMessage() for r in cap_warn.records)
    )


def test_awq_embedding_dtype_override_still_wins(cap_warn):
    # An explicit ple_embedding_dtype is honored before the auto_awq branch.
    assert isinstance(
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(
            _awq_config(), PLE_PREFIX, "float8_e4m3fn"
        ),
        Qwen4ExpPLEFp8EmbeddingMethod,
    )


def _linear_mock():
    layer = MagicMock(spec=LinearBase)
    layer.input_size = 4096
    layer.output_size = 4096
    layer.input_size_per_partition = 4096
    layer.output_size_per_partition = 4096
    return layer


def test_awq_normal_layers_honor_the_quant_config():
    quant_config = _awq_config()
    method = quant_config.get_quant_method(_linear_mock(), LINEAR_PREFIX)
    assert method is not None
    assert not isinstance(method, UnquantizedLinearMethod)


def test_awq_modules_to_not_convert_still_skips_linears():
    quant_config = _awq_config(modules_to_not_convert=[LINEAR_PREFIX])
    method = quant_config.get_quant_method(_linear_mock(), LINEAR_PREFIX)
    assert isinstance(method, UnquantizedLinearMethod)
    # The other linears of the same checkpoint stay quantized.
    other = quant_config.get_quant_method(
        _linear_mock(), "model.layers.2.mlp.experts.0.down_proj"
    )
    assert other is not None and not isinstance(other, UnquantizedLinearMethod)


def test_gptq_name_is_not_mistaken_for_auto_awq(cap_warn):
    # The dedicated branch is name-scoped to auto_awq only; auto_gptq keeps
    # taking the generic (warning) fallback path.
    quant_config = AutoGPTQConfig(
        weight_bits=4,
        group_size=128,
        desc_act=False,
        is_sym=True,
        lm_head_quantized=False,
        dynamic={},
        full_config={},
    )
    assert quant_config.get_name() == "auto_gptq"
    assert isinstance(
        Qwen4ExpPLEEmbeddingMethod.from_quant_config(quant_config, PLE_PREFIX),
        Qwen4ExpPLEUnquantizedEmbeddingMethod,
    )
    assert any(
        "Falling back to unquantized PLE" in r.getMessage()
        for r in cap_warn.records
    )
