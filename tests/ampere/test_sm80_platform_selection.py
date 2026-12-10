# Regression tests for fork commit f55d6963dcc
# ("platform: select the Ampere (sm_80) CUDA platform inline").
#
# cuda_platform_plugin() must return the fork's Sm80 CUDA platform subclass
# instead of upstream's vllm.platforms.cuda.CudaPlatform whenever CUDA is
# detected, and None otherwise. The capability-gated sparse-MLA candidate
# logic in vllm.platforms.ampere._Sm80CudaPlatformMixin.get_valid_backends is
# exercised with synthetic bases — no GPU, no NVML, no Triton kernels.
import sys
import types

import pytest

# On driver-less (CPU) runners, vllm.platforms.cuda hard-imports the built
# extension vllm._C_stable_libtorch, whose ELF deps include libcuda.so.1.
# Stub it when it cannot load: cuda.py only imports it for load ordering.
if "vllm._C_stable_libtorch" not in sys.modules:
    try:
        import vllm._C_stable_libtorch  # noqa: F401
    except ImportError:
        sys.modules["vllm._C_stable_libtorch"] = types.ModuleType(
            "vllm._C_stable_libtorch"
        )

import vllm.platforms.ampere as ampere
from vllm.platforms import cuda as cuda_platform
from vllm.platforms import cuda_platform_plugin
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.registry import AttentionBackendEnum

# The fork offers the sparse-MLA candidate on every capability EXCEPT the
# 10.x/12.x families (whose vendor kernels serve MLA natively), per the
# module docstring and the `major in (10, 12)` gate in get_valid_backends.
MLA_CANDIDATE_CAPS = [(8, 0), (8, 6), (8, 9), (9, 0)]
UPSTREAM_ONLY_CAPS = [(10, 0), (12, 0)]


# --------------------------------------------------------------------------
# Plugin selection (vllm/platforms/__init__.py)
# --------------------------------------------------------------------------

def test_sm80_platform_class_is_a_fork_subclass_of_upstream():
    assert ampere.Sm80CudaPlatform in ampere.PLATFORM_CLASSES
    assert ampere.Sm80CudaPlatform.__module__ == "vllm.platforms.ampere"
    assert issubclass(
        ampere.Sm80CudaPlatform, (ampere.NvmlCudaPlatform, ampere.NonNvmlCudaPlatform)
    )
    assert issubclass(ampere.Sm80NvmlCudaPlatform, ampere._Sm80CudaPlatformMixin)
    assert issubclass(ampere.Sm80NonNvmlCudaPlatform, ampere._Sm80CudaPlatformMixin)
    # Must not be the upstream class the fork replaced.
    assert ampere.Sm80CudaPlatform is not cuda_platform.CudaPlatform


def _fake_nvml(monkeypatch, device_count):
    """Patch the exact module object cuda_platform_plugin() uses.

    The plugin resolves NVML through vllm.utils.import_utils.import_pynvml(),
    whose (cached) module instance can differ from a plain ``import pynvml``,
    so patching that one would be a silent no-op.
    """
    import_pynvml = pytest.importorskip(
        "vllm.utils.import_utils"
    ).import_pynvml
    pynvml = import_pynvml()
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetCount", lambda: device_count)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)
    globals_ = cuda_platform_plugin.__globals__
    if "vllm_version_matches_substr" in globals_:
        monkeypatch.setitem(globals_, "vllm_version_matches_substr", lambda s: False)
    return pynvml


def test_cuda_plugin_returns_fork_platform_when_cuda_present(monkeypatch):
    _fake_nvml(monkeypatch, device_count=1)

    result = cuda_platform_plugin()
    assert result is not None
    assert result.startswith("vllm.platforms.ampere."), result
    assert result == (
        f"{ampere.Sm80CudaPlatform.__module__}."
        f"{ampere.Sm80CudaPlatform.__qualname__}"
    )
    assert result != "vllm.platforms.cuda.CudaPlatform"


def test_cuda_plugin_returns_none_without_cuda(monkeypatch):
    _fake_nvml(monkeypatch, device_count=0)
    globals_ = cuda_platform_plugin.__globals__
    if "vllm_version_matches_substr" in globals_:
        monkeypatch.setitem(globals_, "vllm_version_matches_substr", lambda s: False)
    assert cuda_platform_plugin() is None


# --------------------------------------------------------------------------
# get_valid_backends: sparse-MLA candidate on sm_8x only
# --------------------------------------------------------------------------

class _FakeUpstreamPlatform:
    @classmethod
    def get_valid_backends(cls, device_capability, attn_selector_config, num_heads=None):
        return [], {}


class _SelectorCfg:
    def __init__(self, use_mla):
        self.use_mla = use_mla

    def _asdict(self):
        return {}


def _make_platform():
    return type(
        "FakeSm80", (ampere._Sm80CudaPlatformMixin, _FakeUpstreamPlatform), {}
    )


def _ok_backend_class():
    class Backend:
        @staticmethod
        def validate_configuration(**kwargs):
            return []

    return Backend


def test_sparse_mla_candidate_added_on_supported_caps(monkeypatch):
    registered = []
    monkeypatch.setattr(
        "vllm.ampere_bootstrap.register_triton_mla_sparse_backend",
        lambda: registered.append(True),
    )
    monkeypatch.setattr(
        cuda_platform, "_get_attn_backend_class", lambda backend: _ok_backend_class()
    )
    plat = _make_platform()
    for major, minor in MLA_CANDIDATE_CAPS:
        valid, invalid = plat.get_valid_backends(
            device_capability=DeviceCapability(major, minor),
            attn_selector_config=_SelectorCfg(use_mla=True),
        )
        assert [c.backend for c in valid] == [AttentionBackendEnum.CUSTOM]
        assert valid[0].priority == 0
        assert invalid == {}
    assert registered == [True] * len(MLA_CANDIDATE_CAPS)


@pytest.mark.parametrize("major,minor", UPSTREAM_ONLY_CAPS)
def test_upstream_candidates_only_off_the_fork_targets(major, minor, monkeypatch):
    def boom():
        raise AssertionError("must not register the sparse-MLA backend here")

    monkeypatch.setattr("vllm.ampere_bootstrap.register_triton_mla_sparse_backend", boom)
    plat = _make_platform()
    valid, invalid = plat.get_valid_backends(
        device_capability=DeviceCapability(major, minor),
        attn_selector_config=_SelectorCfg(use_mla=True),
    )
    assert valid == [] and invalid == {}


def test_no_sparse_mla_candidate_without_mla(monkeypatch):
    def boom():
        raise AssertionError("must not register the sparse-MLA backend here")

    monkeypatch.setattr("vllm.ampere_bootstrap.register_triton_mla_sparse_backend", boom)
    plat = _make_platform()
    valid, invalid = plat.get_valid_backends(
        device_capability=DeviceCapability(8, 0),
        attn_selector_config=_SelectorCfg(use_mla=False),
    )
    assert valid == [] and invalid == {}


def test_invalid_sparse_mla_candidate_moves_to_invalid(monkeypatch):
    monkeypatch.setattr(
        "vllm.ampere_bootstrap.register_triton_mla_sparse_backend", lambda: None
    )

    class Backend:
        @staticmethod
        def validate_configuration(**kwargs):
            return ["not supported here"]

    monkeypatch.setattr(cuda_platform, "_get_attn_backend_class", lambda backend: Backend)
    plat = _make_platform()
    valid, invalid = plat.get_valid_backends(
        device_capability=DeviceCapability(8, 0),
        attn_selector_config=_SelectorCfg(use_mla=True),
    )
    assert valid == []
    assert AttentionBackendEnum.CUSTOM in invalid
    assert invalid[AttentionBackendEnum.CUSTOM][1] == ["not supported here"]


# --------------------------------------------------------------------------
# PCIe-P2P allreduce routing on the non-NVML platform
# --------------------------------------------------------------------------

def test_pcie_p2p_opt_in_short_circuits_fully_connected(monkeypatch):
    monkeypatch.setenv("VLLM_CUSTOM_ALLREDUCE_PCIE_P2P", "1")
    calls = []

    def fake(ids, use_nvml):
        calls.append((tuple(ids), use_nvml))
        return True

    monkeypatch.setattr(
        "vllm.distributed.device_communicators.ampere.pcie_p2p.pcie_p2p_fully_connected",
        fake,
    )
    assert ampere.Sm80NonNvmlCudaPlatform.is_fully_connected([0, 1]) is True
    assert calls == [((0, 1), False)]