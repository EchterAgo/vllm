# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Registration-level tests for Qwen4Exp as a DFlash2 drafter target.

Covers fork commit cd7b1fdcc30 ("qwen4_exp: make Qwen4Exp a DFlash2 drafter
target (Eagle3 aux capture)"): the model classes must declare the
SupportsEagle3 interface (that is the gate the DFlash2 drafter uses to mount
aux-hidden-state capture on a target), the model-config spec-decode gate must
accept ``dflash``, and the aux-capture config path must be selectable. Pure
registry/config assertions — CPU-only, no model instantiation.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.config.speculative import DFlashModelTypes, EagleModelTypes
from vllm.model_executor.models.config import (
    Qwen3_5ForConditionalGenerationConfig,
    Qwen4ExpForConditionalGenerationConfig,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    SupportsEagle3,
    get_eagle_decoder,
    supports_eagle3,
)
from vllm.models.qwen4_exp.nvidia.model import (
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpModel,
)

# vLLM's +1 DFlash semantics on inco.ai's zero-based 5/15/25/35/45 training
# inputs; what the drafter was verified against.
DFLASH_CAPTURE_LAYERS = (6, 16, 26, 36, 46)


# ---------------------------------------------------------------------------
# Drafter-compatibility registry: the Eagle3 / DFlash2 interface declaration
# ---------------------------------------------------------------------------


def test_qwen4exp_model_is_eagle_mixin():
    # The decoder mounts aux capture through the Eagle model mixin.
    assert issubclass(Qwen4ExpModel, EagleModelMixin)


def test_qwen4exp_classes_declared_eagle3_targets():
    # SupportsEagle3 carries data members, so use the MRO directly
    # (runtime-checkable issubclass would raise TypeError).
    assert SupportsEagle3 in Qwen4ExpForCausalLM.__mro__
    assert SupportsEagle3 in Qwen4ExpForConditionalGeneration.__mro__
    # The ClassVar flag the engine checks via supports_eagle3().
    assert Qwen4ExpForCausalLM.supports_eagle3 is True
    assert Qwen4ExpForConditionalGeneration.supports_eagle3 is True
    assert supports_eagle3(Qwen4ExpForCausalLM)
    assert supports_eagle3(Qwen4ExpForConditionalGeneration)


def test_dflash_is_a_registered_eagle_method():
    assert "dflash" in DFlashModelTypes.__args__
    # DFlash rides the Eagle3 plumbing (the aux-capture protocol above).
    assert set(DFlashModelTypes.__args__) <= set(EagleModelTypes.__args__)


# ---------------------------------------------------------------------------
# Aux-capture config path: layers are selectable, off by default
# ---------------------------------------------------------------------------


def test_aux_capture_off_without_drafter():
    holder = object.__new__(Qwen4ExpModel)
    # No drafter mounted -> empty capture set -> the plain tensor return
    # path in forward() (the commit must not change no-spec behavior).
    assert holder.aux_hidden_state_layers == ()
    # The decoder itself is the Eagle holder: the engine resolves it this way
    # when wiring a drafter.
    assert get_eagle_decoder(holder) is holder


def test_aux_capture_layers_selectable():
    holder = object.__new__(Qwen4ExpModel)
    # Duplicates/unsorted input normalize, matching the DFlash request
    # 6/16/26/36/46.
    EagleModelMixin._set_aux_hidden_state_layers(
        holder, tuple(reversed(DFLASH_CAPTURE_LAYERS)) + (6,)
    )
    assert holder.aux_hidden_state_layers == DFLASH_CAPTURE_LAYERS


def test_aux_hidden_state_averages_hc_streams():
    # The captured vector is the completed multi-stream state entering the
    # layer, averaged over the hc_count hyper-connection streams.
    holder = object.__new__(Qwen4ExpModel)
    holder.config = SimpleNamespace(hc_count=4, hidden_size=8)
    hidden = torch.arange(3 * 32, dtype=torch.float32).reshape(3, 32)

    captured = holder._aux_hidden_state(hidden, None, None, None)
    assert captured.shape == (3, 8)
    assert torch.equal(captured, hidden.unflatten(-1, (4, 8)).mean(dim=-2))


def test_aux_hidden_state_materializes_pending_combine():
    # A pending combine from the previous layer is materialised with that
    # layer's mlp_hyper_connection before averaging; the pending tuple itself
    # must be left untouched for the next layer (main path unaffected).
    holder = object.__new__(Qwen4ExpModel)
    holder.config = SimpleNamespace(hc_count=2, hidden_size=4)
    hidden = torch.zeros(2, 8)
    block_output = torch.ones(2, 4)
    injection = torch.full((2, 2, 4), 0.5)
    seen = {}

    def combine(h, b, i):
        seen["args"] = (h, b, i)
        return torch.full((2, 8), 4.0)

    hc_layer = SimpleNamespace(
        mlp_hyper_connection=SimpleNamespace(combine=combine)
    )
    captured = holder._aux_hidden_state(hidden, block_output, injection, hc_layer)
    assert seen["args"] == (hidden, block_output, injection)
    assert torch.equal(captured, torch.full((2, 4), 4.0))


# ---------------------------------------------------------------------------
# Model-config spec-decode gate: dflash joined the allowed methods
# ---------------------------------------------------------------------------


def _gate_config(method: str | None):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                hc_count=2,
                ple_layer_ids=[1],
                indexer_n_heads=None,
            )
        ),
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=False,
            pipeline_parallel_size=1,
            enable_dbo=False,
            ubatch_size=1,
        ),
        cache_config=SimpleNamespace(),
        speculative_config=None if method is None else SimpleNamespace(method=method),
    )


def _run_gate(method: str | None):
    with (
        patch.object(
            Qwen3_5ForConditionalGenerationConfig,
            "verify_and_update_config",
            lambda cfg: None,
        ),
        patch(
            "vllm.platforms.current_platform.is_cuda_alike", return_value=False
        ),
    ):
        Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(
            _gate_config(method)
        )


@pytest.mark.parametrize("method", [None, "mtp", "ngram", "ngram_gpu", "dflash"])
def test_spec_gate_accepts_supported_methods(method):
    # "dflash" was the whole point of commit cd7b1fdcc30: before it the
    # gate raised NotImplementedError for dflash.
    _run_gate(method)


@pytest.mark.parametrize("method", ["eagle", "eagle3", "medusa", "draft_model"])
def test_spec_gate_rejects_unsupported_methods(method):
    with pytest.raises(NotImplementedError, match="MTP"):
        _run_gate(method)
