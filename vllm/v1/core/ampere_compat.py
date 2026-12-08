# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compat shims for upstream API removals that the CMP 170HX (sm_80) fork
code still reads.

``CacheConfig.mamba_cache_mode`` and ``MambaSpec.mamba_cache_mode`` were
removed upstream (#63830). The align-mode semantics now live per KV cache
group as ``MambaManager.Params.enable_prefix_caching`` (the layer builders
set it from ``CacheConfig.enable_prefix_caching``; ``MambaManager`` mirrors
it onto ``self.mamba_cache_mode``). Fork code that reads the config-level
mode routes through :func:`mamba_cache_mode_of` so the mapping stays in one
place. Kept import-free to stay cycle-safe for eagerly imported modules.
"""


def mamba_cache_mode_of(vllm_config) -> str:
    """The v0.34 `CacheConfig.mamba_cache_mode` value for this config:
    ``"align"`` when prefix caching is on, ``"none"`` otherwise."""
    return "align" if vllm_config.cache_config.enable_prefix_caching else "none"
