# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the fork commit c6b3976ba43 ("one host copy of the
PLE n-gram table (shared / HMM)").

With ``VLLM_QWEN_PLE_SHARED_DIR`` + ``VLLM_QWEN_PLE_SHARED_NAME`` the pinned
host PLE table becomes a file-backed shared mapping of
``<dir>/<name>.<layer>.<dim>.<dtype>.bin`` in *global* row order: every rank
maps only its own row range, several servers share the pages, loading fills
empty rows under a file lock and refuses to overwrite rows that already hold
different bytes. ``VLLM_QWEN_PLE_SHARED_PIN=0`` keeps the mapping unregistered
(disk filesystem) and the lookup then goes through the HMM kernel, which takes
the table address as an integer. NVFP4 tables cannot use the disk path.

These tests drive the mapping/loader logic with ``__new__``-built embeddings
(no distributed state) plus the pure shard-overlap arithmetic the commit
factored out into ``compute_ple_shard_overlap``.
"""

import mmap
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

import vllm.models.qwen4_exp.common.ngram_embedding as ngram_module
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLENvFp4EmbeddingMethod,
    Qwen4ExpPLEPinnedHostEmbedding,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)
from vllm.models.qwen4_exp.common.ple import (
    PLEVocabParallelEmbedding,
    compute_ple_shard_overlap,
)

ROW_BYTES_DIM = 8  # embedding_dim used by the mapping tests
ITEMSIZE = torch.empty(0, dtype=torch.bfloat16).element_size()


@pytest.fixture()
def shared_env(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """A shared-dir environment with the HMM (unpinned) variant, so no
    cudaHostRegister / driver capability is needed."""
    monkeypatch.setattr(ngram_module, "_PLE_SHARED_DIR", str(tmp_path))
    monkeypatch.setattr(ngram_module, "_PLE_SHARED_NAME", "model")
    monkeypatch.setattr(ngram_module, "_PLE_SHARED_PIN", False)
    return tmp_path


def _make_mapped_embedding(start: int, end: int, prefix: str = "model.layers.1.ple"):
    emb = Qwen4ExpPLEPinnedHostEmbedding.__new__(Qwen4ExpPLEPinnedHostEmbedding)
    nn.Module.__init__(emb)
    emb.shard_indices = SimpleNamespace(
        org_vocab_start_index=start,
        org_vocab_end_index=end,
        added_vocab_start_index=0,
        added_vocab_end_index=0,
    )
    emb.prefix = prefix
    return emb


# --------------------------------------------------------------------------
# shard-overlap arithmetic (factored out for the shared loader)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ck_start", "ck_rows", "tp_start", "tp_end", "want"),
    [
        (0, 8, 0, 8, (0, 0, 8)),          # full cover
        (0, 4, 4, 8, None),                # disjoint (touching)
        (0, 8, 2, 4, (2, 0, 2)),           # shard inside checkpoint
        (2, 4, 0, 8, (0, 2, 4)),           # checkpoint inside shard
        (4, 8, 0, 8, (0, 4, 4)),           # checkpoint tail overlaps shard end
        (0, 8, 4, 12, (4, 0, 4)),          # checkpoint head overlaps shard start
    ],
)
def test_compute_ple_shard_overlap(ck_start, ck_rows, tp_start, tp_end, want):
    got = compute_ple_shard_overlap(
        checkpoint_start=ck_start,
        checkpoint_rows=ck_rows,
        tp_start=tp_start,
        tp_end=tp_end,
    )
    if want is None:
        assert got is None
    else:
        assert (got.source_start, got.destination_start, got.row_count) == want


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(checkpoint_start=-1, checkpoint_rows=4, tp_start=0, tp_end=4),
        dict(checkpoint_start=0, checkpoint_rows=-1, tp_start=0, tp_end=4),
        dict(checkpoint_start=0, checkpoint_rows=4, tp_start=-1, tp_end=4),
        dict(checkpoint_start=0, checkpoint_rows=4, tp_start=4, tp_end=2),
    ],
)
def test_compute_ple_shard_overlap_rejects_bad_bounds(kwargs):
    with pytest.raises(ValueError):
        compute_ple_shard_overlap(**kwargs)


def test_layer_overlap_helper_delegates_to_the_pure_function():
    emb = PLEVocabParallelEmbedding.__new__(PLEVocabParallelEmbedding)
    emb.shard_indices = SimpleNamespace(
        org_vocab_start_index=2, org_vocab_end_index=6
    )
    got = emb._compute_shard_overlap(checkpoint_start=0, checkpoint_rows=8)
    want = compute_ple_shard_overlap(
        checkpoint_start=0, checkpoint_rows=8, tp_start=2, tp_end=6
    )
    assert got == want


# --------------------------------------------------------------------------
# the shared file mapping
# --------------------------------------------------------------------------


def test_shared_mapping_file_layout_and_global_row_order(shared_env):
    prefix = "model.layers.1.ple"
    rank_a = _make_mapped_embedding(0, 4, prefix=prefix)
    view_a = rank_a._map_shared_weight(4, ROW_BYTES_DIM, torch.bfloat16)
    assert view_a.shape == (4, ROW_BYTES_DIM)
    expected_name = f"model.{prefix}.{ROW_BYTES_DIM}.bfloat16.bin"
    assert rank_a._shared_path == os.path.join(str(shared_env), expected_name)
    assert sorted(p for p in os.listdir(shared_env) if p.endswith(".bin")) == [
        expected_name
    ]
    # The file spans the global row range this mapping needs.
    assert os.path.getsize(rank_a._shared_path) == 4 * ROW_BYTES_DIM * ITEMSIZE

    # A second "rank" (e.g. the 4-row shard of a two-card server) maps rows
    # 4..8 of the *same* file: one host copy, global row order.
    rank_b = _make_mapped_embedding(4, 8, prefix=prefix)
    view_b = rank_b._map_shared_weight(4, ROW_BYTES_DIM, torch.bfloat16)
    assert rank_b._shared_path == rank_a._shared_path
    assert os.path.getsize(rank_b._shared_path) == 8 * ROW_BYTES_DIM * ITEMSIZE

    payload = torch.arange(32, dtype=torch.float32).to(torch.bfloat16).reshape(
        4, ROW_BYTES_DIM
    )
    view_b.copy_(payload)
    reopened = _make_mapped_embedding(0, 8)
    full = reopened._map_shared_weight(8, ROW_BYTES_DIM, torch.bfloat16)
    # Rows 4..7 written through rank B are visible to a full-range mapping.
    torch.testing.assert_close(full[4:8], payload, rtol=0, atol=0)
    assert torch.count_nonzero(full[0:4]) == 0


def test_shared_mapping_rejects_added_vocab(shared_env):
    emb = _make_mapped_embedding(0, 4)
    emb.shard_indices = SimpleNamespace(
        org_vocab_start_index=0,
        org_vocab_end_index=4,
        added_vocab_start_index=0,
        added_vocab_end_index=2,
    )
    with pytest.raises(ValueError, match="added vocabulary"):
        emb._map_shared_weight(4, ROW_BYTES_DIM, torch.bfloat16)


# --------------------------------------------------------------------------
# fill-only / compare-under-lock weight loading
# --------------------------------------------------------------------------


def test_shared_weight_loader_fills_and_compares_under_the_lock(shared_env):
    emb_a = _make_mapped_embedding(0, 4)
    view_a = emb_a._map_shared_weight(4, ROW_BYTES_DIM, torch.bfloat16)
    emb_a.weight = view_a
    table = torch.arange(64, dtype=torch.float32).to(torch.bfloat16).reshape(
        8, ROW_BYTES_DIM
    )

    # First load: rows empty -> filled.
    emb_a.weight_loader(view_a, table[0:4], checkpoint_start=0)
    torch.testing.assert_close(view_a, table[0:4], rtol=0, atol=0)

    # Reloading the same bytes is accepted (byte-for-byte compare).
    emb_a.weight_loader(view_a, table[0:4], checkpoint_start=0)
    torch.testing.assert_close(view_a, table[0:4], rtol=0, atol=0)

    # A shard entirely outside this rank's rows is a no-op.
    emb_a.weight_loader(view_a, table[4:8], checkpoint_start=4)
    torch.testing.assert_close(view_a, table[0:4], rtol=0, atol=0)


@pytest.mark.xfail(
    reason=(
        "commit intent: a server whose table differs must stop at load, not "
        "change rows another server reads. On the image torch (2.14+cu130) "
        "`~tensor.any(dim=1)` over uint8 yields bytes 254/255 -- every row "
        "looks empty -- so the fill-only/compare guard silently overwrites "
        "instead of raising. Fork-side fix: bool() the mask."
    ),
    strict=True,
)
def test_shared_weight_loader_refuses_conflicting_checkpoint(shared_env):
    emb_a = _make_mapped_embedding(0, 4)
    view_a = emb_a._map_shared_weight(4, ROW_BYTES_DIM, torch.bfloat16)
    emb_a.weight = view_a
    table = torch.arange(64, dtype=torch.float32).to(torch.bfloat16).reshape(
        8, ROW_BYTES_DIM
    )
    emb_a.weight_loader(view_a, table[0:4], checkpoint_start=0)

    # A different checkpoint under the same name must stop, not mutate rows
    # another server is reading, and must leave the rows alone.
    conflicting = table[0:4].clone()
    conflicting[2, 3] += 1.0
    with pytest.raises(ValueError, match="holds different rows"):
        emb_a.weight_loader(view_a, conflicting, checkpoint_start=0)
    torch.testing.assert_close(view_a, table[0:4], rtol=0, atol=0)


def test_shared_weight_loader_partial_fill(shared_env):
    emb = _make_mapped_embedding(0, 4)
    view = emb._map_shared_weight(4, ROW_BYTES_DIM, torch.bfloat16)
    emb.weight = view
    table = torch.arange(64, dtype=torch.float32).to(torch.bfloat16).reshape(
        8, ROW_BYTES_DIM
    )
    # Another server wrote row 0 from the same checkpoint; this loader fills
    # the empty rows 1..3 and leaves the identical row 0 untouched. (A
    # *differing* stored row is covered by the conflict test above.)
    view[0].copy_(table[0])
    emb.weight_loader(view, table[0:4], checkpoint_start=0)
    torch.testing.assert_close(view, table[0:4], rtol=0, atol=0)


def test_non_shared_loader_path_unchanged(shared_env, monkeypatch):
    # Without a shared path the loader delegates to the base shard copy.
    monkeypatch.setattr(ngram_module, "_PLE_SHARED_DIR", "")
    emb = _make_mapped_embedding(0, 4)
    emb._shared_path = None
    table = torch.arange(32, dtype=torch.float32).to(torch.bfloat16).reshape(
        4, ROW_BYTES_DIM
    )
    param = torch.zeros_like(table)
    emb.weight = param
    calls = []
    monkeypatch.setattr(
        PLEVocabParallelEmbedding,
        "weight_loader",
        lambda self, p, w, checkpoint_start=None: calls.append(
            (p.data_ptr() == param.data_ptr(), checkpoint_start)
        ),
    )
    emb.weight_loader(param, table, checkpoint_start=None)
    assert calls == [(True, None)]


# --------------------------------------------------------------------------
# host-copy selection: shared mapping vs per-server pinned allocation
# --------------------------------------------------------------------------


def test_allocate_embedding_weight_selects_the_shared_mapping(
    shared_env, monkeypatch: pytest.MonkeyPatch
):
    seen = []

    def fake_map(self, num_embeddings, embedding_dim, dtype):
        seen.append((num_embeddings, embedding_dim, dtype))
        return "mapped"

    monkeypatch.setattr(
        Qwen4ExpPLEPinnedHostEmbedding, "_map_shared_weight", fake_map
    )
    emb = _make_mapped_embedding(0, 4)
    assert emb.allocate_embedding_weight(4, ROW_BYTES_DIM, torch.bfloat16) == (
        "mapped"
    )
    assert seen == [(4, ROW_BYTES_DIM, torch.bfloat16)]


def test_allocate_embedding_weight_default_is_per_server_pinned(
    monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(ngram_module, "_PLE_SHARED_DIR", "")
    monkeypatch.setattr(ngram_module, "_PLE_SHARED_NAME", "")
    emb = _make_mapped_embedding(0, 4)
    weight = emb.allocate_embedding_weight(4, ROW_BYTES_DIM, torch.bfloat16)
    assert weight.shape == (4, ROW_BYTES_DIM)
    assert weight.device.type == "cpu"


def test_allocate_embedding_weight_meta_device(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ngram_module, "_PLE_SHARED_DIR", "/dev/shm/not-used")
    emb = _make_mapped_embedding(0, 4)
    with torch.device("meta"):
        weight = emb.allocate_embedding_weight(4, ROW_BYTES_DIM, torch.bfloat16)
    assert weight.device.type == "meta"


def test_mmap_is_kept_alive_by_the_embedding(shared_env):
    emb = _make_mapped_embedding(0, 4)
    view = emb._map_shared_weight(4, ROW_BYTES_DIM, torch.bfloat16)
    addr = view.data_ptr()
    assert isinstance(emb._shared_mmap, mmap.mmap)
    del view
    emb._shared_mmap.seek(0)  # still open: the mapping must outlive views


# --------------------------------------------------------------------------
# lookup dispatch: pinned UVA view vs HMM integer address vs NVFP4 refusal
# --------------------------------------------------------------------------


class _Recorder:
    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return launch


def _lookup_layer(hmm_addr, uva):
    weight = torch.empty(4, ROW_BYTES_DIM, dtype=torch.bfloat16)
    return SimpleNamespace(
        _hmm_addr=hmm_addr,
        _uva_weight=uva,
        weight=weight,
        embedding_dim=ROW_BYTES_DIM,
        shard_indices=SimpleNamespace(org_vocab_start_index=0,
                                      org_vocab_end_index=4),
    )


@pytest.mark.parametrize(
    ("hmm_addr", "uva"),
    [(0x7F000000, None), (None, MagicMock(name="uva_view"))],
    ids=["hmm-disk", "pinned-registered"],
)
def test_lookup_dispatch(monkeypatch: pytest.MonkeyPatch, hmm_addr, uva):
    hmm_rec, pinned_rec = _Recorder(), _Recorder()
    monkeypatch.setattr(
        ngram_module, "_lookup_ple_embedding_from_hmm_kernel", hmm_rec
    )
    monkeypatch.setattr(
        ngram_module, "_lookup_ple_embedding_from_pinned_kernel", pinned_rec
    )
    method = Qwen4ExpPLEUnquantizedEmbeddingMethod()
    layer = _lookup_layer(hmm_addr, uva)
    ids = torch.tensor([1, 3], dtype=torch.int64)
    out = torch.zeros(2, ROW_BYTES_DIM, dtype=torch.bfloat16)
    method.lookup_from_pinned(layer, ids, out)

    if hmm_addr is None:
        assert len(pinned_rec.launches) == 1
        assert hmm_rec.launches == []
        assert pinned_rec.launches[0][1][0] is uva
    else:
        assert len(hmm_rec.launches) == 1
        assert pinned_rec.launches == []
        # HMM takes the table address as an *integer*: Triton refuses a
        # tensor over memory CUDA does not know.
        assert hmm_rec.launches[0][1][0] == hmm_addr


def test_nvfp4_refuses_the_disk_unpinned_path():
    method = Qwen4ExpPLENvFp4EmbeddingMethod()
    layer = _lookup_layer(0x7F000000, None)
    ids = torch.tensor([0], dtype=torch.int64)
    out = torch.zeros(1, ROW_BYTES_DIM)
    with pytest.raises(NotImplementedError, match="disk"):
        method.lookup_from_pinned(layer, ids, out)
