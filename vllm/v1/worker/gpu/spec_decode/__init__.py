# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by Morrowmake for CMP 170HX support; see repository history.
import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import torch

from vllm.utils.import_utils import resolve_obj_by_qualname

# Keep this light: vllm.config imports the speculator configs in this package.
if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
    from vllm.v1.worker.gpu.states import RequestState


def init_speculator(
    vllm_config: "VllmConfig",
    device: torch.device,
    req_states: "RequestState",
):
    """Build the speculator named by `speculative_config.speculator_config`.

    The speculator is constructed with `(vllm_config, device)`, plus
    `req_states` if its constructor accepts it.
    """
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
    # Lazy: ``vllm.config`` imports ``speculator_config`` from this package, so
    # eagerly importing the ampere speculator factory (which imports
    # ``vllm.config``) here would close the cycle on a partially initialized
    # ``vllm.config``.
    from vllm.v1.spec_decode.ampere.speculators import (
        create_speculator as sm80_speculator,
    )

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    if (speculator := sm80_speculator(vllm_config, device)) is not None:
        return speculator
    if speculative_config.ngram_lookup:
        from vllm.v1.worker.gpu.spec_decode.mtp.speculator import (
            NgramMTPSpeculator,
        )

        return NgramMTPSpeculator(vllm_config, device, req_states)
    speculator_config = speculative_config.speculator_config
    qualname = speculator_config.speculator_class
    if qualname is None:
        raise NotImplementedError(f"{speculative_config.method} is not supported yet.")
    speculator_cls = resolve_obj_by_qualname(qualname)
    if not (
        isinstance(speculator_cls, type) and issubclass(speculator_cls, BaseSpeculator)
    ):
        raise TypeError(
            f"speculator_class '{qualname}' of {type(speculator_config).__name__} "
            f"must be a subclass of {BaseSpeculator.__module__}."
            f"{BaseSpeculator.__qualname__}."
        )
    # BaseSpeculator doesn't define the constructor signature.
    factory = cast(Callable[..., "BaseSpeculator"], speculator_cls)
    if "req_states" in inspect.signature(factory).parameters:
        return factory(vllm_config, device, req_states=req_states)
    return factory(vllm_config, device)
