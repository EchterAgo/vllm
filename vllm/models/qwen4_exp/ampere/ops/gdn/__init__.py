# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""sm_80 GDN pieces called from shared engine code.

  ``recover``  RecoverSSM for Qwen's GatedDeltaNet layers: the enable check,
               the layer init hook, the per-token record verify (the fused
               CUDA spec-decode kernel, ``gdn_recover_verify.cu``, JIT-built on
               first use) and the commit that replays the accepted tokens.
               ``QwenGatedDeltaNetAttention``, the Qwen4Exp PLE layer and the
               Qwen4Exp model state call it. Same design as GLM-5 Next's KDA
               recover (vllm/models/glm5next/ampere/ops/kda/recover.py),
               opt-in with VLLM_GDN_RECOVER=1.
"""
