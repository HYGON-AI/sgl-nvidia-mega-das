<!--
Copyright (c) 2026 Hygon Information Technology Co., Ltd.
SPDX-License-Identifier: Apache-2.0
Modified by Hygon Information Technology Co., Ltd., 2026.
-->

# HCU port provenance

Every file the HCU port adds under `sgl_nvidia_mega/qwen3_5/gfx938` and
`sgl_nvidia_mega/deepseek_v41/gfx938` is a copy of the same repository's
`sm103` package as of commit `61d3a961c8d5cd291a217c2690cdd0b3f72ee243` (the
baseline the port started from), applied to upstream `main` at
`abd82a7a887f4e5ef20cdec14b0b28c3efe95222`. The table records the source path and
how much the port changed each file:

- **identical copy**: byte-identical to the `sm103` file; only the path differs.
- **rename only**: the only change is the package name `sm103` to `gfx938`.
- **ported**: the HCU port changed code, comments or launcher code (HIP-PORT
  markers, runtime guards, the re-implemented PTX instruction set).

Third-party code adapted inside these files keeps its original notice; the
components are registered in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Copied files

| gfx938 file | sm103 source | change | adapted from |
| --- | --- | --- | --- |
| `sgl_nvidia_mega/deepseek_v41/gfx938/__init__.py` | `sgl_nvidia_mega/deepseek_v41/sm103/__init__.py` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/all_reduce_mhc.py` | `sgl_nvidia_mega/deepseek_v41/sm103/all_reduce_mhc.py` | ported | Adapted from FlashInfer's low-latency MNNVL CuTe DSL all-reduce |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/__init__.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/__init__.py` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/core_lean.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/core_lean.py` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/kv_layout.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/kv_layout.py` | identical copy | Adapted from SGLang's python/sglang/kernels/ops/attention/dsv4/kv_layout.py (Apache-2.0). |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/paged_logits_q6.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/paged_logits_q6.py` | rename only |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/q_cluster.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/q_cluster.py` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/q_norm_gemm.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/q_norm_gemm.py` | rename only |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/q_norm_quant.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/q_norm_quant.py` | identical copy | Adapted from SGLang's python/sglang/kernels/ops/layernorm/rmsnorm_mxfp8.py and |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/reindex_select.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/reindex_select.py` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/src/core_lean.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/src/core_lean.cu` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/src/paged_logits_q6.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/src/paged_logits_q6.cu` | identical copy | Adapted from DeepGEMM (https://github.com/deepseek-ai/DeepGEMM), |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/src/q_cluster.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/src/q_cluster.cu` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/src/reindex_select.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/src/reindex_select.cu` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/src/wo_a_fused.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/src/wo_a_fused.cu` | ported | Adapted from SGLang's python/sglang/kernels/jit/csrc/deepseek_v4/wo_a_fused.cuh (Apache-2.0). |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/src/wo_b_split.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/src/wo_b_split.cu` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/swapab.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/swapab.py` | identical copy | Adapted from SGLang's python/sglang/kernels/ops/attention/dsv4/decode_attention_sm100.py (Apache-2.0). |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/swapab_gluon.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/swapab_gluon.py` | identical copy | Adapted from SGLang's python/sglang/kernels/ops/attention/dsv4/decode_attention_sm100_gluon.py (Apache-2.0). |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/wo_a.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/wo_a.py` | identical copy | Adapted from SGLang's python/sglang/kernels/ops/attention/dsv4/wo_a.py and the host side of |
| `sgl_nvidia_mega/deepseek_v41/gfx938/attention/wo_b_split.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/wo_b_split.py` | rename only |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/hc_coeff.py` | `sgl_nvidia_mega/deepseek_v41/sm103/hc_coeff.py` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/lm_head_mxfp8.py` | `sgl_nvidia_mega/deepseek_v41/sm103/lm_head_mxfp8.py` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/markov.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/markov.cu` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/markov.py` | `sgl_nvidia_mega/deepseek_v41/sm103/markov.py` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/__init__.py` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/__init__.py` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/routed_expert_gemm.py` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/routed_expert_gemm.py` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/router_mma.py` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/router_mma.py` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/gate_route.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/gate_route.cu` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/gate_route.cuh` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/gate_route.cuh` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/gate_route_draft.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/gate_route_draft.cu` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/gate_route_quant.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/gate_route_quant.cu` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/gate_route_quant_draft.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/gate_route_quant_draft.cu` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/gate_topk.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/gate_topk.cu` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/gate_topk.cuh` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/gate_topk.cuh` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/gate_topk_draft.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/gate_topk_draft.cu` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/gemm1.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/gemm1.cu` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/gemm2.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/gemm2.cu` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/gemm2_pipe.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/gemm2_pipe.cu` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/launch.json` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/launch.json` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/route.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/route.cu` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/route.cuh` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/route.cuh` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/route_quant.cuh` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/route_quant.cuh` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/route_wide.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/route_wide.cu` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/moe/src/router_mma.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/moe/src/router_mma.cu` | ported | Adapted from SGLang (https://github.com/sgl-project/sglang), |
| `sgl_nvidia_mega/deepseek_v41/gfx938/mxfp8_ll.py` | `sgl_nvidia_mega/deepseek_v41/sm103/mxfp8_ll.py` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/runner.py` | `sgl_nvidia_mega/deepseek_v41/sm103/runner.py` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/src/bench_stamp.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/src/bench_stamp.cu` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/src/hc_coeff.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/src/hc_coeff.cu` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/src/lm_head_mxfp8.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/src/lm_head_mxfp8.cu` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/src/two_shot_mhc.cu` | `sgl_nvidia_mega/deepseek_v41/sm103/src/two_shot_mhc.cu` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/step_inputs.py` | `sgl_nvidia_mega/deepseek_v41/sm103/step_inputs.py` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/swiglu_ll.py` | `sgl_nvidia_mega/deepseek_v41/sm103/swiglu_ll.py` | ported |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/two_shot_mhc.py` | `sgl_nvidia_mega/deepseek_v41/sm103/two_shot_mhc.py` | identical copy |  |
| `sgl_nvidia_mega/deepseek_v41/gfx938/wo_b_publish.py` | `sgl_nvidia_mega/deepseek_v41/sm103/wo_b_publish.py` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/__init__.py` | `sgl_nvidia_mega/qwen3_5/sm103/__init__.py` | identical copy |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/attention/__init__.py` | `sgl_nvidia_mega/qwen3_5/sm103/attention/__init__.py` | identical copy |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/attention/gate_quant.py` | `sgl_nvidia_mega/qwen3_5/sm103/attention/gate_quant.py` | ported | Adapted from SGLang (Apache-2.0, SGLang Team): |
| `sgl_nvidia_mega/qwen3_5/gfx938/attention/mka.py` | `sgl_nvidia_mega/qwen3_5/sm103/attention/mka.py` | rename only | Adapted from SGLang branch nvidia/qwen35-agentx-gb300: |
| `sgl_nvidia_mega/qwen3_5/gfx938/attention/q35_cp_fused.py` | `sgl_nvidia_mega/qwen3_5/sm103/attention/q35_cp_fused.py` | rename only | Adapted from TensorRT-LLM 4d09932ca7 + 7df45abe5c's plans above 32 requests (Apache-2.0): |
| `sgl_nvidia_mega/qwen3_5/gfx938/attention/q35_cp_lite.py` | `sgl_nvidia_mega/qwen3_5/sm103/attention/q35_cp_lite.py` | rename only |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/attention/q35_cp_partial_attn.py` | `sgl_nvidia_mega/qwen3_5/sm103/attention/q35_cp_partial_attn.py` | identical copy | Adapted from TensorRT-LLM 4d09932ca7 + 7df45abe5c's wide / quad / two-slot plans (Apache-2.0): |
| `sgl_nvidia_mega/qwen3_5/gfx938/attention/skv2.py` | `sgl_nvidia_mega/qwen3_5/sm103/attention/skv2.py` | identical copy |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/attention/src/mka.cu` | `sgl_nvidia_mega/qwen3_5/sm103/attention/src/mka.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/__init__.py` | `sgl_nvidia_mega/qwen3_5/sm103/draft/__init__.py` | identical copy |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/embed.py` | `sgl_nvidia_mega/qwen3_5/sm103/draft/embed.py` | rename only |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/front.py` | `sgl_nvidia_mega/qwen3_5/sm103/draft/front.py` | identical copy | Adapted from SGLang (Apache-2.0, SGLang Team): |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/hop.py` | `sgl_nvidia_mega/qwen3_5/sm103/draft/hop.py` | rename only | Adapted from SGLang (Apache-2.0): python/sglang/srt/layers/q35_hop.py |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/moe.py` | `sgl_nvidia_mega/qwen3_5/sm103/draft/moe.py` | ported | Adapted from SGLang (Apache-2.0): python/sglang/kernels/ops/speculative/draft_moe_gemv.py |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/q1.py` | `sgl_nvidia_mega/qwen3_5/sm103/draft/q1.py` | rename only | Adapted from SGLang's python/sglang/srt/layers/attention/trtllm_mha_backend.py (branch |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/q1_kernel.py` | `sgl_nvidia_mega/qwen3_5/sm103/draft/q1_kernel.py` | identical copy | Adapted from SGLang's python/sglang/kernels/ops/attention/skv2_q1.py (branch |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/src/draft_embed.cu` | `sgl_nvidia_mega/qwen3_5/sm103/draft/src/draft_embed.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/src/draft_fc.cu` | `sgl_nvidia_mega/qwen3_5/sm103/draft/src/draft_fc.cu` | ported | Adapted from SGLang (Apache-2.0): python/sglang/kernels/jit/csrc/speculative/draft_fc_partial.cuh |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/src/draft_fc_sum.cu` | `sgl_nvidia_mega/qwen3_5/sm103/draft/src/draft_fc_sum.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/src/draft_gemv.cu` | `sgl_nvidia_mega/qwen3_5/sm103/draft/src/draft_gemv.cu` | ported | Adapted from SGLang (Apache-2.0): python/sglang/kernels/jit/csrc/speculative/mkd_draft_gemv.cuh |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/src/draft_hop.cu` | `sgl_nvidia_mega/qwen3_5/sm103/draft/src/draft_hop.cu` | ported | Adapted from SGLang (Apache-2.0): python/sglang/kernels/jit/csrc/distributed/q35_hop_kernels.cu |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/src/draft_moe.cu` | `sgl_nvidia_mega/qwen3_5/sm103/draft/src/draft_moe.cu` | ported | Adapted from SGLang (Apache-2.0): python/sglang/kernels/jit/csrc/speculative/draft_moe_fused.cuh, |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/src/draft_top1.cu` | `sgl_nvidia_mega/qwen3_5/sm103/draft/src/draft_top1.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/src/mkd_common.cuh` | `sgl_nvidia_mega/qwen3_5/sm103/draft/src/mkd_common.cuh` | ported | Adapted from SGLang (Apache-2.0): python/sglang/kernels/jit/include/sgl_kernel/{utils,type,vec, |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/src/mkd_fc.cu` | `sgl_nvidia_mega/qwen3_5/sm103/draft/src/mkd_fc.cu` | ported | Adapted from SGLang (Apache-2.0): python/sglang/kernels/jit/csrc/speculative/mkd_draft_fc.cuh |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/src/mkd_head.cu` | `sgl_nvidia_mega/qwen3_5/sm103/draft/src/mkd_head.cu` | identical copy | Adapted from SGLang (Apache-2.0): python/sglang/kernels/jit/csrc/speculative/mkd_draft_head.cuh |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/src/mkd_xchg.cu` | `sgl_nvidia_mega/qwen3_5/sm103/draft/src/mkd_xchg.cu` | ported | Adapted from SGLang (Apache-2.0): python/sglang/kernels/jit/csrc/speculative/mkd_draft_xchg.cuh |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/top1.py` | `sgl_nvidia_mega/qwen3_5/sm103/draft/top1.py` | rename only |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/draft/xchg.py` | `sgl_nvidia_mega/qwen3_5/sm103/draft/xchg.py` | identical copy | Adapted from SGLang (Apache-2.0): python/sglang/kernels/ops/speculative/{mkd_draft_xchg, |
| `sgl_nvidia_mega/qwen3_5/gfx938/gdn/__init__.py` | `sgl_nvidia_mega/qwen3_5/sm103/gdn/__init__.py` | identical copy |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/gdn/core.py` | `sgl_nvidia_mega/qwen3_5/sm103/gdn/core.py` | identical copy |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/gdn/front.py` | `sgl_nvidia_mega/qwen3_5/sm103/gdn/front.py` | identical copy |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/gdn/src/core.cu` | `sgl_nvidia_mega/qwen3_5/sm103/gdn/src/core.cu` | ported | Adapted from TensorRT-LLM (Apache-2.0, NVIDIA): tensorrt_llm/_torch/modules/fla/q35_gdn_core.py |
| `sgl_nvidia_mega/qwen3_5/gfx938/gdn/src/front.cu` | `sgl_nvidia_mega/qwen3_5/sm103/gdn/src/front.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/gdn/trt_front.py` | `sgl_nvidia_mega/qwen3_5/sm103/gdn/trt_front.py` | rename only | Adapted from TensorRT-LLM r3 (tekit 7df45abe5c), tensorrt_llm/_torch/modules/mamba/gdn_mixer.py |
| `sgl_nvidia_mega/qwen3_5/gfx938/hop/__init__.py` | `sgl_nvidia_mega/qwen3_5/sm103/hop/__init__.py` | identical copy |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/hop/src/hop.cu` | `sgl_nvidia_mega/qwen3_5/sm103/hop/src/hop.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/hop/src/q35_hop.cuh` | `sgl_nvidia_mega/qwen3_5/sm103/hop/src/q35_hop.cuh` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/hop/src/rlin.cu` | `sgl_nvidia_mega/qwen3_5/sm103/hop/src/rlin.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/lowm/__init__.py` | `sgl_nvidia_mega/qwen3_5/sm103/lowm/__init__.py` | rename only |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/lowm/src/lowm.cu` | `sgl_nvidia_mega/qwen3_5/sm103/lowm/src/lowm.cu` | identical copy |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/__init__.py` | `sgl_nvidia_mega/qwen3_5/sm103/moe/__init__.py` | identical copy |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/mkm.py` | `sgl_nvidia_mega/qwen3_5/sm103/moe/mkm.py` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/router.py` | `sgl_nvidia_mega/qwen3_5/sm103/moe/router.py` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/shared_act_quant.py` | `sgl_nvidia_mega/qwen3_5/sm103/moe/shared_act_quant.py` | ported | Adapted from SGLang (Apache-2.0, SGLang Team): |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/src/mkm_moe.cu` | `sgl_nvidia_mega/qwen3_5/sm103/moe/src/mkm_moe.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/src/mkm_moe_m128.cu` | `sgl_nvidia_mega/qwen3_5/sm103/moe/src/mkm_moe_m128.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/src/mkm_moe_m16.cu` | `sgl_nvidia_mega/qwen3_5/sm103/moe/src/mkm_moe_m16.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/src/mkm_moe_m32.cu` | `sgl_nvidia_mega/qwen3_5/sm103/moe/src/mkm_moe_m32.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/src/mkm_moe_m64.cu` | `sgl_nvidia_mega/qwen3_5/sm103/moe/src/mkm_moe_m64.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/src/mkm_moe_tp4.cu` | `sgl_nvidia_mega/qwen3_5/sm103/moe/src/mkm_moe_tp4.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/src/mkm_moe_wide.cu` | `sgl_nvidia_mega/qwen3_5/sm103/moe/src/mkm_moe_wide.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/src/route_big.cu` | `sgl_nvidia_mega/qwen3_5/sm103/moe/src/route_big.cu` | ported | Adapted from TensorRT-LLM (Apache-2.0, NVIDIA): tensorrt_llm/_torch/cute_dsl_kernels/blackwell/q35_moe_front_b... |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/src/route_tables.cuh` | `sgl_nvidia_mega/qwen3_5/sm103/moe/src/route_tables.cuh` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/src/route_topk.cu` | `sgl_nvidia_mega/qwen3_5/sm103/moe/src/route_topk.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/moe/src/router_front.cu` | `sgl_nvidia_mega/qwen3_5/sm103/moe/src/router_front.cu` | ported |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/sharded_gumbel.py` | `sgl_nvidia_mega/qwen3_5/sm103/sharded_gumbel.py` | identical copy | Adapted from SGLang (Apache-2.0, SGLang Team): |
| `sgl_nvidia_mega/qwen3_5/gfx938/trt_lowm/__init__.py` | `sgl_nvidia_mega/qwen3_5/sm103/trt_lowm/__init__.py` | rename only |  |
| `sgl_nvidia_mega/qwen3_5/gfx938/trt_lowm/lowm_linear.py` | `sgl_nvidia_mega/qwen3_5/sm103/trt_lowm/lowm_linear.py` | identical copy | Adapted from TensorRT-LLM r3 (tekit 7df45abe5c), |
| `sgl_nvidia_mega/qwen3_5/gfx938/trt_lowm/lowm_mma_gemm.py` | `sgl_nvidia_mega/qwen3_5/sm103/trt_lowm/lowm_mma_gemm.py` | identical copy | Vendored from TensorRT-LLM r3 (tekit 7df45abe5c), tensorrt_llm/_torch/cute_dsl_kernels/blackwell/lowm_mma_gemm... |
| `sgl_nvidia_mega/qwen3_5/gfx938/trt_lowm/utils.py` | `sgl_nvidia_mega/qwen3_5/sm103/trt_lowm/utils.py` | identical copy | Vendored from TensorRT-LLM r3 (tekit 7df45abe5c), tensorrt_llm/_torch/cute_dsl_kernels/blackwell/utils.py |

## New files

The port also adds these files, which are HYGON originals (no upstream `sm103`
source):

- `sgl_nvidia_mega/common/hip_shim/compat.h`
- `sgl_nvidia_mega/common/hip_shim/cooperative_groups.h`
- `sgl_nvidia_mega/common/hip_shim/cooperative_groups/reduce.h`
- `sgl_nvidia_mega/common/hip_shim/cuda_bf16.h`
- `sgl_nvidia_mega/common/hip_shim/cuda_fp16.h`
- `sgl_nvidia_mega/common/hip_shim/cuda_fp8.h`
- `sgl_nvidia_mega/common/hip_shim/math_constants.h`
- `sgl_nvidia_mega/common/pdl.py`
- `docs/hcu-port-status.md`
- `docs/hcu-port-provenance.md` (this file)
