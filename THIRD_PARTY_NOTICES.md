# Third-party notices

This repository is a fork of
[sgl-project/sgl-nvidia-mega](https://github.com/sgl-project/sgl-nvidia-mega); the
upstream `NOTICE` carries the components the megakernels build on (SGLang,
TensorRT-LLM, FlashInfer, DeepGEMM, vLLM, CUTLASS, FlashAttention, fmt, spdlog).

The HCU port adds no new third-party code. It copies the following dual-licensed
files into the new `gfx938` packages, and each keeps its original notice and SPDX
license expression in place:

| Component | License | Source | Files |
| --- | --- | --- | --- |
| FlashInfer low-latency blockscaled GEMM | BSD-3-Clause | FlashInfer 0.7.2, `flashinfer/gemm/kernels/cute_dsl/low_latency_blockscaled_gemm.py` | `sgl_nvidia_mega/deepseek_v41/sm103/attention/q_norm_gemm.py`, `sgl_nvidia_mega/deepseek_v41/gfx938/attention/q_norm_gemm.py` |
| FlashInfer `LowLatencyBlockscaledGemmKernel.epilog_warp` | BSD-3-Clause | FlashInfer | `sgl_nvidia_mega/deepseek_v41/sm103/swiglu_ll.py`, `sgl_nvidia_mega/deepseek_v41/gfx938/swiglu_ll.py`, `sgl_nvidia_mega/deepseek_v41/sm103/wo_b_publish.py`, `sgl_nvidia_mega/deepseek_v41/gfx938/wo_b_publish.py` |
| flash-linear-attention gated RMSNorm (via SGLang) | MIT (Tri Dao) | SGLang `kernels/ops/attention/fla/layernorm_gated.py` | `sgl_nvidia_mega/qwen3_5/gdn/front_norm.py`, `sgl_nvidia_mega/qwen3_5/gdn/norm_fp8.py` |

The files above are unchanged from upstream (the `gfx938` copies differ only where
their headers say so). The licenses are compatible with Apache-2.0 for the purpose
of this distribution; the compliance checklist still asks legal to confirm the dual
licenses of `q_norm_gemm.py`, `swiglu_ll.py` and `wo_b_publish.py` before release.