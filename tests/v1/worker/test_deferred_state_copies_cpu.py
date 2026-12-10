# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute deferred recurrent-state copies on CPU with the Triton interpreter.

Ported to the v0.35 API for the fork's align-mode carry work (e6d096f5c64,
"Carry and checkpoint the PLE short-conv state in align mode"). Pre-rebase
this drove ``Glm5NextModelState``/``Qwen4ExpModelState.initialize_kv_cache``
with a ``KVCacheGroupSpec``/``mamba_cache_mode="align"`` spec; after the
rebase both model states inherit the shared
``MambaHybridModelState.initialize_kv_cache``, which builds a
``MambaSpecDecodeGPUContext`` (``KVCacheGroup`` + ``MambaManager.layer_config``
carry the align mode as ``enable_prefix_caching``) and binds two per-group
block tables:

* ``block_table_ptrs``            -> the per-request-slot tables the fused
  precopy / postprocess kernels index by request slot;
* ``aligned_index_block_table_ptrs`` -> the batch-ordered input tables used
  only for aligned state indices.

The regression preserved here: under PP a later microbatch re-gathers the
input (batch-ordered) table in place -- same address, different rows -- so if
the deferred copies bound that table, every copy reads another batch row's
blocks and corrupts the request slot owner. All tensors are CPU.
"""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.cpu_test


def _exercise(model_name, operation, dim_first):
    from types import SimpleNamespace

    import torch

    from tests.v1.core.utils import new_kv_cache_group
    from tests.v1.worker.test_mamba_utils import _COPY_FUNCS
    from vllm.models.glm5next.ampere.model_state import Glm5NextModelState
    from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
    from vllm.v1.worker import mamba_utils
    from vllm.v1.worker.mamba_utils import _reinterpret_u64_as_i64

    state_cls = {"glm": Glm5NextModelState, "qwen": Qwen4ExpModelState}[model_name]
    state = object.__new__(state_cls)
    # Only what initialize_kv_cache (align mode) touches: the rest of the
    # runner-owned state is irrelevant for the deferred-copy binding.
    state.max_num_reqs = 8
    state.device = torch.device("cpu")
    state.prefix_caching = True
    state._use_replayssm_trackers = False
    state._mamba_state_copy_funcs = _COPY_FUNCS
    state.cache_config = SimpleNamespace(
        use_replayssm=False, enable_prefix_caching=True
    )

    conv_shape = (8, 4) if dim_first else (4, 8)
    # Post-rebase the align mode lives in the group's manager params, not on
    # the spec (``mamba_cache_mode`` was removed upstream, #63830).
    layer_config = MambaManager.layer_config(
        MambaSpec(
            block_size=32,
            shapes=(conv_shape, (8,)),
            dtypes=(torch.float16, torch.float32),
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        ),
        enable_prefix_caching=True,
    )
    config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["recurrent"], layer_config)],
    )
    conv = torch.arange(32 * 32, dtype=torch.float16).reshape(32, *conv_shape)
    temporal = torch.arange(32 * 8, dtype=torch.float32).reshape(32, 8)
    state.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context={
                "recurrent": SimpleNamespace(kv_cache=[conv, temporal])
            }
        )
    )
    request_rows = torch.arange(1, 25, dtype=torch.int32).reshape(8, 3)
    # A later microbatch overwrote the same-address gathered table.
    gathered_rows = request_rows.roll(1, dims=0)
    tables = SimpleNamespace(
        block_tables=[SimpleNamespace(gpu=request_rows)],
        input_block_tables=[gathered_rows],
    )

    from unittest.mock import patch

    with patch.object(mamba_utils, "is_conv_state_dim_first", lambda: dim_first):
        state.initialize_kv_cache(config, tables)
        ctx = state._mamba_ctx
        # The deferred copies bind the per-request-slot table; the re-gathered
        # batch-ordered table only feeds aligned state indices.
        assert ctx.block_table_ptrs.tolist() == [
            _reinterpret_u64_as_i64(request_rows.data_ptr())
        ]
        assert ctx.aligned_index_block_table_ptrs.tolist() == [
            _reinterpret_u64_as_i64(gathered_rows.data_ptr())
        ]
        mapping = torch.tensor([5, -1, 2], dtype=torch.int32)
        before = [conv.clone(), temporal.clone()]
        expected = [tensor.clone() for tensor in before]
        src, dst = (0, 1) if operation == "precopy" else (1, 0)
        for req_idx in (5, 2):
            for out, old in zip(expected, before):
                out[request_rows[req_idx, dst]].copy_(old[request_rows[req_idx, src]])

        def copy():
            if operation == "precopy":
                ctx.run_fused_precopy(
                    3,
                    torch.full((8,), dst, dtype=torch.int32),
                    torch.full((8,), src, dtype=torch.int32),
                    torch.zeros(8, dtype=torch.int32),
                    mapping,
                )
            else:
                ctx.run_fused_postprocess_align(
                    3,
                    torch.ones(8, dtype=torch.int32),
                    torch.full((8,), src, dtype=torch.int32),
                    torch.full((8,), 32, dtype=torch.int32),
                    mapping,
                )

        copy()
        for actual, want in zip((conv, temporal), expected):
            torch.testing.assert_close(actual, want, rtol=0, atol=0)
        # Positive control: the gathered-table binding must corrupt the
        # owner, even though its storage address stays constant across steps.
        for actual, old in zip((conv, temporal), before):
            actual.copy_(old)
        ctx.block_table_ptrs[0] = _reinterpret_u64_as_i64(gathered_rows.data_ptr())
        copy()
        assert any(not torch.equal(a, b) for a, b in zip((conv, temporal), expected))


@pytest.mark.parametrize("model_name", ["glm", "qwen"])
@pytest.mark.parametrize("operation", ["precopy", "postprocess"])
@pytest.mark.parametrize("dim_first", [False, True], ids=["SD", "DS"])
def test_deferred_copies_preserve_request_slot_owner(model_name, operation, dim_first):
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, "-m", __name__, model_name, operation, str(int(dim_first))],
        env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_both_model_states_share_the_align_binding():
    # Post-rebase there is one binding site: both model states inherit
    # MambaHybridModelState.initialize_kv_cache unchanged. If either overrides
    # it, this file's single harness no longer covers that model.
    from vllm.models.glm5next.ampere.model_state import Glm5NextModelState
    from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    assert Glm5NextModelState.initialize_kv_cache is (
        MambaHybridModelState.initialize_kv_cache
    )
    assert Qwen4ExpModelState.initialize_kv_cache is (
        MambaHybridModelState.initialize_kv_cache
    )


if __name__ == "__main__":
    _exercise(sys.argv[1], sys.argv[2], bool(int(sys.argv[3])))
