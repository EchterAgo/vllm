# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which rows the PP sampled-token broadcast must carry, when non-last ranks
post its receive, and the PPHandler sampled-token / draft-token relay under
spec decode."""

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.distributed.pp_transport import NcclBroadcast, PPBroadcast
from vllm.v1.worker.gpu import pp_utils
from vllm.v1.worker.gpu.pp_utils import PPHandler

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="PPHandler drives a side CUDA stream"
)


def _batch(
    num_computed,
    prefill_len,
    num_scheduled,
    is_prefilling=None,
    max_seq_len=None,
):
    return Mock(
        num_reqs=len(num_computed),
        num_computed_tokens_np=np.array(num_computed, dtype=np.int32),
        prefill_len_np=np.array(prefill_len, dtype=np.int32),
        num_scheduled_tokens=np.array(num_scheduled, dtype=np.int32),
        is_prefilling_np=(
            np.array(is_prefilling, dtype=np.bool_)
            if is_prefilling is not None
            else None
        ),
        max_seq_len_np=(
            np.array(max_seq_len, dtype=np.int32) if max_seq_len is not None else None
        ),
    )


def test_excludes_non_final_prefill_chunks():
    """Unchanged behaviour: a chunk that does not finish its prefill is skipped."""
    # Row 0 is a middle prefill chunk and produces no sample; row 1 finishes its
    # prefill this step and therefore does.
    batch = _batch(
        num_computed=[512, 1000],
        prefill_len=[4096, 1004],
        num_scheduled=[448, 4],
    )

    mask = pp_utils.compute_need_sampled_mask(batch)

    assert mask is not None
    assert mask.tolist() == [False, True]


def test_none_when_no_row_samples():
    """Unchanged behaviour: an all-prefill batch needs no broadcast at all."""
    batch = _batch(
        num_computed=[0, 512],
        prefill_len=[4096, 4096],
        num_scheduled=[448, 448],
    )

    assert pp_utils.compute_need_sampled_mask(batch) is None


def test_keeps_decoding_request_past_its_length_cap():
    """A decoding request must never be dropped from the broadcast.

    Speculative decoding advances `num_computed_tokens` several tokens per step,
    so it can overrun `prompt_len + max_tokens` while the scheduler is still
    running the request. Predicting "this one is finishing" and skipping its
    broadcast freezes the earlier pipeline stages' `last_sampled_tokens` and
    `draft_tokens` while the last rank keeps advancing its own, and the stages
    then diverge permanently.
    """
    batch = _batch(
        # 14176 computed tokens is already past this request's own
        # prompt_len + max_tokens; the scheduler is still running it.
        num_computed=[14176],
        prefill_len=[12175],
        num_scheduled=[8],
    )

    mask = pp_utils.compute_need_sampled_mask(batch)

    assert mask is not None
    assert mask.tolist() == [True]


def test_decode_row_ahead_of_a_prefill_chunk():
    """Row order does not matter: only whether the row finishes its prefill."""
    batch = _batch(
        num_computed=[10, 512],
        prefill_len=[8, 4096],
        num_scheduled=[1, 448],
    )

    mask = pp_utils.compute_need_sampled_mask(batch)

    assert mask is not None
    assert mask.tolist() == [True, False]


# ---------------------------------------------------------------------------
# PPHandler relay: sender and receiver must stay in lockstep on every step
# ---------------------------------------------------------------------------


def make_handler(
    monkeypatch,
    *,
    is_last_rank: bool,
    num_speculative_steps: int,
    world_size: int = 2,
) -> PPHandler:
    """Build a real PPHandler with the PP group stubbed out."""
    pp_group = SimpleNamespace(
        is_last_rank=is_last_rank,
        last_rank=world_size - 1,
        world_size=world_size,
        make_sibling_device_group=lambda group_desc: object(),
    )
    monkeypatch.setattr(pp_utils, "get_pp_group", lambda: pp_group)
    return PPHandler(
        max_num_reqs=8,
        num_speculative_steps=num_speculative_steps,
        device=torch.device("cuda"),
    )


def record_broadcasts(monkeypatch, fill_value: int | None = None) -> list:
    """Capture every tensor handed to the collective, in call order.

    With `fill_value`, also fill the tensor so a receiver observes "data" as if
    the last rank had sent it."""
    calls: list[torch.Tensor] = []

    def fake_broadcast(tensor, src, group):
        calls.append(tensor)
        if fill_value is not None:
            tensor.fill_(fill_value)

    monkeypatch.setattr(torch.distributed, "broadcast", fake_broadcast)
    return calls


def make_input_batch(
    num_reqs: int = 3, *, needs_sample: bool = True, num_draft_tokens: int = 0
):
    # compute_need_sampled_mask only reads these numpy fields. With
    # needs_sample=False every request is a non-final prefill chunk, so no
    # sample is produced this step. max_seq_len_np=None disables the
    # length-cap exclusion, which these cases do not exercise.
    # num_draft_tokens selects the sampled-token broadcast width in
    # _sample_len (0 -> 1, else max_sample_len).
    return SimpleNamespace(
        num_reqs=num_reqs,
        num_draft_tokens=num_draft_tokens,
        num_computed_tokens_np=np.zeros(num_reqs, dtype=np.int32),
        prefill_len_np=np.full(num_reqs, 4 if needs_sample else 4096, dtype=np.int32),
        num_scheduled_tokens=np.full(num_reqs, 4, dtype=np.int32),
        max_seq_len_np=None,
        is_prefilling_np=np.ones(num_reqs, dtype=bool),
        idx_mapping=torch.arange(num_reqs, dtype=torch.int64, device="cuda"),
        idx_mapping_np=np.arange(num_reqs, dtype=np.intp),
    )


def send_step(handler, input_batch, *, width: int, with_draft: bool):
    num_reqs = input_batch.num_reqs
    sampled = torch.zeros(num_reqs, width, dtype=torch.int64, device="cuda")
    counts = torch.zeros(num_reqs, dtype=torch.int32, device="cuda")
    handler.broadcast(sampled, counts, counts, input_batch)
    if with_draft:
        # The runner relays its persistent [max_num_reqs, num_spec] table.
        draft_tokens = torch.zeros(
            8, handler.num_speculative_steps, dtype=torch.int64, device="cuda"
        )
        handler.broadcast_drafts(draft_tokens)


@requires_cuda
@pytest.mark.parametrize("width,num_spec", [(1, 1), (1, 3), (4, 3)])
def test_broadcast_width_follows_num_draft_tokens(monkeypatch, width, num_spec):
    """The sender and every receiver must agree on the sampled-token width.

    The sampler emits width 1 on steps with no draft tokens (prefill, first
    decode) and num_spec+1 only after rejection sampling, while `_sample_len`
    derives the same width from `input_batch.num_draft_tokens`. A mismatch is
    a collective count mismatch, so the sender asserts on it.
    """
    handler = make_handler(
        monkeypatch, is_last_rank=True, num_speculative_steps=num_spec
    )
    calls = record_broadcasts(monkeypatch)
    # num_draft_tokens > 0 selects max_sample_len, 0 selects width 1.
    input_batch = make_input_batch(num_draft_tokens=0 if width == 1 else num_spec)
    assert handler._sample_len(input_batch) == width

    send_step(handler, input_batch, width=width, with_draft=False)

    sent_sampled = calls[0]
    assert sent_sampled.shape == (input_batch.num_reqs, width)
    assert (sent_sampled == 0).all()

    # A width that disagrees with the receiver's buffer must fail loudly
    # rather than silently truncate the broadcast.
    bad_width = 2 if width == 1 else 1
    with pytest.raises(AssertionError):
        send_step(
            handler,
            input_batch,
            width=bad_width,
            with_draft=False,
        )


@requires_cuda
def test_send_and_recv_op_counts_match_with_speculator(monkeypatch):
    """With a speculator the step is three broadcasts: sampled, combined, draft,
    matched strictly by order on the communicator."""
    # Draft tokens are in flight, so the sampled broadcast carries
    # max_sample_len columns on both sides.
    batch = make_input_batch(num_draft_tokens=3)
    sender = make_handler(monkeypatch, is_last_rank=True, num_speculative_steps=3)
    calls = record_broadcasts(monkeypatch)
    send_step(sender, batch, width=sender.max_sample_len, with_draft=True)
    assert len(calls) == 3
    assert calls[0].shape == (3, sender.max_sample_len)
    # broadcast_drafts relays the runner's persistent [max_num_reqs, num_spec]
    # table, not a per-step [num_reqs, num_spec] view.
    assert calls[2].shape == (8, sender.num_speculative_steps)

    receiver = make_handler(monkeypatch, is_last_rank=False, num_speculative_steps=3)
    calls.clear()
    assert receiver.receive(batch, recv_drafts=True)
    assert len(calls) == 3
    assert calls[0].shape == (3, sender.max_sample_len)
    assert calls[2].shape == (3, sender.num_speculative_steps)


@requires_cuda
def test_send_and_recv_op_counts_match_without_speculator(monkeypatch):
    """Without spec decode the step is two broadcasts on both sides."""
    sender = make_handler(monkeypatch, is_last_rank=True, num_speculative_steps=0)
    calls = record_broadcasts(monkeypatch)
    send_step(sender, make_input_batch(), width=1, with_draft=False)
    assert len(calls) == 2

    receiver = make_handler(monkeypatch, is_last_rank=False, num_speculative_steps=0)
    calls.clear()
    assert receiver.receive(make_input_batch(), recv_drafts=False)
    assert len(calls) == 2
    assert receiver.queue[-1].draft_tokens is None


@requires_cuda
def test_both_ranks_skip_when_no_request_needs_sampling(monkeypatch):
    """The skip gate must be symmetric, or the ranks desynchronize."""
    sender = make_handler(monkeypatch, is_last_rank=True, num_speculative_steps=3)
    calls = record_broadcasts(monkeypatch)
    send_step(sender, make_input_batch(needs_sample=False), width=1, with_draft=True)
    assert calls == []

    receiver = make_handler(monkeypatch, is_last_rank=False, num_speculative_steps=3)
    calls.clear()
    assert not receiver.receive(make_input_batch(needs_sample=False), recv_drafts=True)
    assert calls == []


@requires_cuda
def test_relayed_draft_tokens_are_returned_on_consume(monkeypatch):
    """Non-last ranks verify against req_states.draft_tokens, which only the
    last rank can compute. The relayed drafts must come back with the deferred
    entry when it is consumed pp_size steps later, or the earlier stages verify
    against a zero-initialised table (near-zero acceptance, corrupt output)."""
    receiver = make_handler(
        monkeypatch, is_last_rank=False, num_speculative_steps=3, world_size=2
    )
    record_broadcasts(monkeypatch, fill_value=7)
    input_batch = make_input_batch(num_reqs=2)
    assert receiver.receive(input_batch, recv_drafts=True)

    # The queue is pre-seeded with pp_size placeholders: the first consume is
    # a no-op, the second returns the entry pushed above.
    assert receiver.get_prev_sampled_outputs() is None
    outputs = receiver.get_prev_sampled_outputs()
    assert outputs is not None

    draft_tokens = outputs["draft_tokens"]
    assert draft_tokens is not None
    torch.cuda.synchronize()
    assert draft_tokens.shape == (2, receiver.num_speculative_steps)
    assert (draft_tokens == 7).all()
    assert (outputs["sampled_tokens"] == 7).all()


def test_excludes_final_prefill_chunk_reaching_its_length_cap():
    """A max_tokens=1 final chunk hands its token off and leaves the engine.

    Disaggregated prefill submits max_tokens=1, so the request finishes with
    the final chunk's single sample and no follow-up step on this engine
    reads the broadcast payload.
    """
    batch = _batch(
        num_computed=[1000],
        prefill_len=[1004],
        num_scheduled=[4],
        is_prefilling=[True],
        max_seq_len=[1005],
    )

    assert pp_utils.compute_need_sampled_mask(batch) is None


def test_keeps_final_prefill_chunk_with_generation_budget_left():
    """The same final chunk, but the request keeps decoding here."""
    batch = _batch(
        num_computed=[1000],
        prefill_len=[1004],
        num_scheduled=[4],
        is_prefilling=[True],
        max_seq_len=[1004 + 256],
    )

    mask = pp_utils.compute_need_sampled_mask(batch)

    assert mask is not None
    assert mask.tolist() == [True]


def test_length_cap_overrun_decode_row_is_kept():
    """Decoding rows are never excluded, even past their length cap.

    Speculative decoding can transiently overrun prompt_len + max_tokens
    while the scheduler still runs the request; dropping the row would
    desynchronize the PP stages.
    """
    batch = _batch(
        num_computed=[14176],
        prefill_len=[12175],
        num_scheduled=[8],
        is_prefilling=[False],
        max_seq_len=[12176],
    )

    mask = pp_utils.compute_need_sampled_mask(batch)

    assert mask is not None
    assert mask.tolist() == [True]


def test_finishing_prefill_row_does_not_drop_a_sibling_row():
    """Only finishing rows are excluded; a decoding sibling keeps its row."""
    batch = _batch(
        num_computed=[1000, 10],
        prefill_len=[1004, 8],
        num_scheduled=[4, 1],
        is_prefilling=[True, False],
        max_seq_len=[1005, 1024],
    )

    mask = pp_utils.compute_need_sampled_mask(batch)

    assert mask is not None
    assert mask.tolist() == [False, True]


def _decode_batch(num_reqs):
    batch = _batch(
        num_computed=[100] * num_reqs,
        prefill_len=[50] * num_reqs,
        num_scheduled=[1] * num_reqs,
    )
    batch.idx_mapping_np = np.arange(num_reqs, dtype=np.int32)
    return batch


def _handler(posted, pp_size=2):
    """A non-last rank's PPHandler whose `_post_recv` records the posts."""
    handler = Mock(
        is_last_rank=False,
        _broadcast_ready=True,
        broadcasts={"sampled": Mock(spec=NcclBroadcast)},
        queue=deque([None] * pp_size),
        req_idx_gen_np=np.zeros(16, dtype=np.int32),
    )
    handler._sample_len.return_value = 1

    def post(recv):
        posted.append(recv.num_reqs)
        return pp_utils.PendingRecv(
            Mock(),
            Mock(),
            Mock(),
            Mock(),
            recv.idx_mapping,
            recv.idx_mapping_np,
            recv.need_sampled_mask,
            recv.gen_at_receive_np,
        )

    handler._post_recv.side_effect = post
    handler._post_recvs.side_effect = lambda n: pp_utils.PPHandler._post_recvs(
        handler, n
    )
    return handler


def _step(handler, batch):
    outputs = pp_utils.PPHandler.get_prev_sampled_outputs(handler)
    pp_utils.PPHandler.receive(handler, batch, recv_drafts=False)
    return outputs


def test_first_receive_initializes_broadcast_immediately():
    """Only the first receive is posted before its outputs are consumed."""
    posted: list[int] = []
    handler = _handler(posted)
    handler._broadcast_ready = False

    _step(handler, _decode_batch(3))
    assert posted == [3]
    assert isinstance(handler.queue[-1], pp_utils.PendingRecv)

    _step(handler, _decode_batch(4))
    assert posted == [3]
    assert isinstance(handler.queue[-1], pp_utils.DeferredRecv)


def test_copy_engine_receive_is_posted_immediately():
    """A copy-engine receive is not deferred: the last rank's next send waits
    until the receiver has read the previous step."""
    posted: list[int] = []
    handler = _handler(posted)
    handler.broadcasts = {"sampled": Mock(spec=PPBroadcast)}

    _step(handler, _decode_batch(3))
    assert posted == [3]
    assert isinstance(handler.queue[-1], pp_utils.PendingRecv)


@pytest.mark.parametrize("pp_size", [2, 4])
def test_receive_is_posted_at_end_of_step_before_consume(pp_size):
    """Step T's receive is posted at the end of step T+pp_size-1, before step
    T+pp_size receives its activations."""
    posted: list[int] = []
    handler = _handler(posted, pp_size=pp_size)

    _step(handler, _decode_batch(3))
    assert isinstance(handler.queue[-1], pp_utils.DeferredRecv)
    for num_reqs in range(4, 4 + pp_size - 2):
        _step(handler, _decode_batch(num_reqs))
        assert posted == []

    _step(handler, _decode_batch(9))
    assert posted == [3]

    outputs = pp_utils.PPHandler.get_prev_sampled_outputs(handler)
    assert posted == [3]
    assert outputs is not None
    handler.main_stream.wait_event.assert_called_once()


def test_receives_are_posted_in_step_order():
    """Receives are posted in step order, also by steps that receive no sampled
    tokens or run no forward, so the collectives match the last rank's."""
    posted: list[int] = []
    handler = _handler(posted)
    all_prefill = _batch(
        num_computed=[0, 512],
        prefill_len=[4096, 4096],
        num_scheduled=[448, 448],
    )

    for batch in (_decode_batch(5), _decode_batch(3), all_prefill, _decode_batch(4)):
        _step(handler, batch)
    pp_utils.PPHandler.get_prev_sampled_outputs(handler, has_forward=False)

    assert posted == [5, 3, 4]


def test_receive_of_freed_requests_is_still_posted():
    """A step whose requests all finished still posts its receive."""
    posted: list[int] = []
    handler = _handler(posted)

    _step(handler, _decode_batch(2))
    handler.req_idx_gen_np[:2] += 1
    pp_utils.PPHandler.get_prev_sampled_outputs(handler, has_forward=False)
    outputs = pp_utils.PPHandler.get_prev_sampled_outputs(handler)

    assert posted == [2]
    assert outputs is None
