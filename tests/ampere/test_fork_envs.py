# Regression tests for fork commit 04063993c67
# ("envs: add the fork's feature flags").
#
# Registry-style: every flag the fork commit introduced must stay declared in
# vllm/envs.py -- in the annotations block AND in the environment_variables
# dict -- with its documented type and default. If a future upstream merge
# drops one (the classic rebase-loss failure), these tests fail loudly.
import inspect
import re

import pytest

import vllm.envs as envs

# name -> (python type, default when the env var is unset)
FORK_FLAGS = {
    # bools, default OFF
    "VLLM_MHC_AR_INT8": (bool, False),
    "VLLM_UNREPLICATE_ATTN_GEMMS": (bool, False),
    "VLLM_MARLIN_FP8_DEQUANT_BF16": (bool, False),
    "VLLM_DSPARK_VOCAB_SHARD": (bool, False),
    "VLLM_DETERMINISTIC_MOE_ALIGN": (bool, False),
    "VLLM_DISABLE_MULTI_STREAM_PARALLEL": (bool, False),
    "VLLM_MHC_POST_FUSE_SQRSUM": (bool, False),
    "VLLM_MHC_PRENORM_SHARD": (bool, False),
    "VLLM_INDEXER_QUERY_SHARD": (bool, False),
    "VLLM_INDEXER_QUERY_SHARD_QPATH": (bool, False),
    "VLLM_SPARSE_PREFILL_EXACT_TILE": (bool, False),
    "VLLM_SPARSE_RAGGED_FAST_SCAN": (bool, False),
    # bools, default ON
    "VLLM_UNREPLICATE_ATTN_GEMMS_ALL_LAYERS": (bool, True),
    "VLLM_INDEXER_LOGITS_FACTOR_K_SCALE": (bool, True),
    "VLLM_INDEXER_PAGED_Q_BF16": (bool, True),
    "VLLM_TOKEN_BUCKET_PAD": (bool, True),
    "VLLM_DSPARK_FUSED_MARKOV": (bool, True),
    # ints
    "VLLM_INDEXER_DECODE_SHARD_MIN_REQS": (int, 4),
    "VLLM_INDEXER_LOGITS_MAXNREG": (int, 0),
    "VLLM_INDEXER_LOGITS_KV_GROUP_MIN_M": (int, 0),
    "VLLM_SPARSE_DECODE_MAXNREG": (int, 0),
    "VLLM_SPARSE_DENSE_QUERY_BLOCK": (int, -1),
    "VLLM_SPARSE_DENSE_QUERY_BLOCK_DECODE": (int, -1),
    "VLLM_DSV4_FIXED_DECODE_SPLITS": (int, 0),
    "VLLM_DSV4_LOGITS_ROW_CHUNK": (int, 128),
    "VLLM_MHC_FIXED_NUM_SPLIT": (int, 0),
    # other
    "VLLM_MAX_SIZE_MB_CUSTOM_ALL_REDUCE": (type(None), None),  # int | None
    "VLLM_HIER_ALL_REDUCE": (str, ""),
}

# Flags the commit also touched but that are shared with upstream: presence
# only (their lambdas live upstream, their defaults are not ours to pin).
SHARED_FLAGS = [
    "VLLM_HUMMING_ONLINE_QUANT_CONFIG",
    "VLLM_MARLIN_USE_ATOMIC_ADD",
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS",
    "VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB",
    "VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES",
]

_ENVS_SOURCE = inspect.getsource(envs)


def _clean(name, monkeypatch):
    monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("name", sorted(FORK_FLAGS) + sorted(SHARED_FLAGS))
def test_flag_declared_in_dict_and_annotations(name):
    # Declared in the lazy environment_variables dict ...
    assert name in envs.environment_variables, (
        f"{name} missing from vllm/envs.py environment_variables: a rebase "
        "dropped a fork feature flag"
    )
    assert callable(envs.environment_variables[name])
    # ... and in the module's TYPE_CHECKING annotations block (static typing).
    assert re.search(rf"^\s+{name}: \S", _ENVS_SOURCE, re.M), (
        f"{name} has no annotation in vllm/envs.py"
    )


@pytest.mark.parametrize("name,expected", sorted(FORK_FLAGS.items()))
def test_flag_default_and_type(name, expected, monkeypatch):
    _clean(name, monkeypatch)
    value = getattr(envs, name)
    kind, default = expected
    assert value == default, f"{name} default drifted: {value!r} != {default!r}"
    assert isinstance(value, kind), f"{name} type drifted: {type(value)}"


@pytest.mark.parametrize(
    "name", sorted(n for n, (k, _) in FORK_FLAGS.items() if k is bool)
)
def test_bool_flag_coercion(name, monkeypatch):
    # The fork bool flags use the strict `== "1"` env convention.
    monkeypatch.setenv(name, "1")
    assert getattr(envs, name) is True
    monkeypatch.setenv(name, "0")
    assert getattr(envs, name) is False
    _clean(name, monkeypatch)


@pytest.mark.parametrize(
    "name",
    sorted(
        n
        for n, (k, _) in FORK_FLAGS.items()
        if k is int and n != "VLLM_DSV4_LOGITS_ROW_CHUNK"
    ),
)
def test_int_flag_coercion(name, monkeypatch):
    monkeypatch.setenv(name, "7")
    assert getattr(envs, name) == 7
    monkeypatch.setenv(name, "-3")
    assert getattr(envs, name) == -3
    _clean(name, monkeypatch)


def test_dsv4_logits_row_chunk_alias(monkeypatch):
    # DSV4_LOGITS_ROW_CHUNK (unprefixed, original patch spelling) is honored
    # as a fallback when the VLLM_ name is unset.
    _clean("VLLM_DSV4_LOGITS_ROW_CHUNK", monkeypatch)
    monkeypatch.setenv("DSV4_LOGITS_ROW_CHUNK", "64")
    assert envs.VLLM_DSV4_LOGITS_ROW_CHUNK == 64
    # The VLLM_-prefixed spelling wins over the alias.
    monkeypatch.setenv("VLLM_DSV4_LOGITS_ROW_CHUNK", "32")
    assert envs.VLLM_DSV4_LOGITS_ROW_CHUNK == 32
    _clean("DSV4_LOGITS_ROW_CHUNK", monkeypatch)
    _clean("VLLM_DSV4_LOGITS_ROW_CHUNK", monkeypatch)
    assert envs.VLLM_DSV4_LOGITS_ROW_CHUNK == 128


def test_max_size_mb_custom_all_reduce_none_default(monkeypatch):
    _clean("VLLM_MAX_SIZE_MB_CUSTOM_ALL_REDUCE", monkeypatch)
    assert envs.VLLM_MAX_SIZE_MB_CUSTOM_ALL_REDUCE is None
    monkeypatch.setenv("VLLM_MAX_SIZE_MB_CUSTOM_ALL_REDUCE", "512")
    assert envs.VLLM_MAX_SIZE_MB_CUSTOM_ALL_REDUCE == 512


def test_hier_all_reduce_str_passthrough(monkeypatch):
    _clean("VLLM_HIER_ALL_REDUCE", monkeypatch)
    assert envs.VLLM_HIER_ALL_REDUCE == ""
    monkeypatch.setenv("VLLM_HIER_ALL_REDUCE", "auto")
    assert envs.VLLM_HIER_ALL_REDUCE == "auto"
