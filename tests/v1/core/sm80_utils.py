# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``create_scheduler`` for the fork scheduler: upstream's test helper
(tests/v1/core/utils.py) building ``Sm80Scheduler`` / ``Sm80AsyncScheduler``,
the classes the fork's CUDA platform selects, with the fair chunked prefill
knobs in ``additional_config["sm80"]`` where the served flags put them."""

from vllm.config.ampere import with_settings
from vllm.v1.core.sched.ampere.scheduler import Sm80AsyncScheduler, Sm80Scheduler

from .utils import create_requests  # noqa: F401
from .utils import create_scheduler as create_upstream_scheduler


def create_scheduler(
    *,
    async_scheduling: bool = False,
    scheduler_cls=None,
    prefill_chunk_with_decodes: int = 0,
    max_num_partial_prefills: int = 0,
    **kwargs,
):
    if scheduler_cls is None:
        scheduler_cls = Sm80AsyncScheduler if async_scheduling else Sm80Scheduler
    settings = {
        key: value
        for key, value in (
            ("prefill_chunk_with_decodes", prefill_chunk_with_decodes),
            ("max_num_partial_prefills", max_num_partial_prefills),
        )
        if value
    }

    # v0.35.0 dropped the runner-version kwarg from the upstream test
    # helper; the config now carries it as a plain field defaulting to True
    # (the V2 runner is the only runner). Pop and stamp it onto the config
    # so fork tests can still exercise both values.
    use_v2 = kwargs.pop("use_v2_model_runner", None)

    def build(*, vllm_config, **scheduler_kwargs):
        if use_v2 is not None:
            vllm_config.use_v2_model_runner = use_v2
        if settings:
            vllm_config.additional_config = with_settings(
                vllm_config.additional_config, settings
            )
        return scheduler_cls(vllm_config=vllm_config, **scheduler_kwargs)

    return create_upstream_scheduler(
        async_scheduling=async_scheduling, scheduler_cls=build, **kwargs
    )
