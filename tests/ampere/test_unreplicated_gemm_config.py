# Regression tests for fork commit 1b78780614a
# ("config: unreplicated attention GEMMs and parallel hooks").
#
# CPU-level coverage of the config surface the commit threads through the
# unreplicated-GEMM path: the DCP hooks on ParallelConfig (dcp_q_replicate /
# dcp_comm_backend + set_dcp_defaults), the feature gate read by the
# deepseek_v4 attention layer, and the tilelang_utils import the commit
# touched (optional flashinfer.comm import suppressed so CPU/no-tilelang
# environments never hard-fail).
import inspect

import pytest

import vllm.envs as envs
from vllm.config import ParallelConfig


def test_parallel_config_dcp_fields_default_unset():
    pc = ParallelConfig()
    assert pc.dcp_q_replicate is None
    assert pc.dcp_comm_backend is None


def test_set_dcp_defaults_fills_unset():
    pc = ParallelConfig()
    pc.set_dcp_defaults()
    assert pc.dcp_comm_backend == "ag_rs"
    assert pc.dcp_q_replicate is False


def test_set_dcp_defaults_model_override():
    pc = ParallelConfig()
    pc.set_dcp_defaults(comm_backend="a2a", q_replicate=True)
    assert pc.dcp_comm_backend == "a2a"
    assert pc.dcp_q_replicate is True


def test_set_dcp_defaults_does_not_override_explicit_user_setting():
    pc = ParallelConfig(dcp_comm_backend="ag_rs", dcp_q_replicate=True)
    pc.set_dcp_defaults(comm_backend="a2a", q_replicate=False)
    assert pc.dcp_comm_backend == "ag_rs"
    assert pc.dcp_q_replicate is True

    pc2 = ParallelConfig(dcp_q_replicate=False)
    pc2.set_dcp_defaults(comm_backend="a2a", q_replicate=True)
    assert pc2.dcp_q_replicate is False


def test_unreplicate_env_defaults_preserve_upstream_behavior(monkeypatch):
    # Feature ships OFF: with the env unset the attention layers must run the
    # upstream replicated-GEMM path (the gate in deepseek_v4 attention.py is
    # `VLLM_UNREPLICATE_ATTN_GEMMS and tp_size > 1`).
    monkeypatch.delenv("VLLM_UNREPLICATE_ATTN_GEMMS", raising=False)
    assert envs.VLLM_UNREPLICATE_ATTN_GEMMS is False
    for tp_size in (1, 2, 8):
        assert (envs.VLLM_UNREPLICATE_ATTN_GEMMS and tp_size > 1) is False
    # ON only takes effect with real TP sharding.
    monkeypatch.setenv("VLLM_UNREPLICATE_ATTN_GEMMS", "1")
    assert envs.VLLM_UNREPLICATE_ATTN_GEMMS is True
    assert (envs.VLLM_UNREPLICATE_ATTN_GEMMS and 1 > 1) is False
    assert (envs.VLLM_UNREPLICATE_ATTN_GEMMS and 8 > 1) is True


def test_unreplicate_gate_present_in_deepseek_v4_attention():
    # The commit threads the gate into the DSv4 attention layer; import the
    # module and pin the gate expression so a lost-in-rebase edit fails loudly.
    import inspect

    import vllm.models.deepseek_v4.attention as dsv4_attn

    src = inspect.getsource(dsv4_attn)
    assert "_unreplicate_gemms = envs.VLLM_UNREPLICATE_ATTN_GEMMS and tp_size > 1" in src
    assert "_unreplicate_all_layers = envs.VLLM_UNREPLICATE_ATTN_GEMMS_ALL_LAYERS" in src


def test_tilelang_utils_importable_on_cpu():
    # The commit made the optional flashinfer.comm import best-effort inside
    # tilelang_utils; importing the package must never hard-fail on CPU.
    import vllm.tilelang_utils as tu

    assert callable(tu._ensure_tilelang_imported)
    src = inspect.getsource(tu)
    assert "contextlib.suppress" in src, (
        "flashinfer.comm suppress guard from 1b78780614a was lost"
    )
    # On CPU the module resolves to the lazy stub branch; calling the
    # ensure-helper without tilelang installed raises a clear RuntimeError
    # (skipped where tilelang IS installed, e.g. the GPU serving image).
    pytest.importorskip("vllm.platforms")
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        try:
            import tilelang  # noqa: F401

            has_tilelang = True
        except ImportError:
            has_tilelang = False
        if not has_tilelang:
            with pytest.raises(RuntimeError, match="tilelang"):
                tu._ensure_tilelang_imported()
